//! External acceptance tests for row-group planning and decoding (issue #1260).

#[path = "../src/test_support/mod.rs"]
mod common;

#[cfg(feature = "writer")]
use common::block_on;
#[cfg(feature = "writer")]
use mini_parquet::{ByteRange, ParquetError, ReadError, Stage};
use mini_parquet::{
    DecodeOptions, DecodedColumn, ErrorKind, Levels, ParquetFile, TypedValues, Unbounded,
};

const REPEATED: &[u8] = include_bytes!("fixtures/repeated_projection.parquet");
const LIST: &[&str] = &["values", "list", "element"];

#[cfg(feature = "writer")]
fn parquet_fixture() -> Vec<u8> {
    use mini_parquet::writer::{
        Column, ColumnData, Values, WriterOptions, encode_wkb_point, write_parquet,
    };

    let cols = [
        Column::new(
            "elevation",
            ColumnData::Int32(Values::Optional(vec![Some(12), None, Some(19)])),
        ),
        Column::new(
            "geometry",
            ColumnData::Binary(Values::Required(vec![encode_wkb_point(1., 2.); 3])),
        ),
    ];
    write_parquet(&cols, &WriterOptions::default()).unwrap()
}

#[cfg(feature = "writer")]
#[test]
fn plan_nullable_columns_by_path_from_an_opened_file() {
    let bytes = parquet_fixture();
    let file = ParquetFile::from_slice(&bytes).unwrap();
    let geometry = file.leaf_index(&["geometry"]).unwrap();
    let elevation = file.leaf_index(&["elevation"]).unwrap();

    // Leaves are deduplicated and decoded in schema order.
    let plan = file.plan(0, &[geometry, elevation, geometry]).unwrap();
    assert_eq!(plan.leaves().collect::<Vec<_>>(), vec![elevation, geometry]);

    let mut rg = plan
        .admit(&Unbounded)
        .unwrap()
        .decode_file_bytes(&bytes, &DecodeOptions::default())
        .unwrap();
    assert_eq!(
        rg.take(elevation).unwrap().into_flat_i64().unwrap(),
        vec![Some(12), None, Some(19)]
    );

    assert!(matches!(
        file.leaf_index(&["typo"]),
        Err(ParquetError::UnknownColumn { .. })
    ));
}

#[test]
fn scalar_conversion_rejects_a_repeated_leaf() {
    let file = ParquetFile::from_slice(REPEATED).unwrap();
    let scalar = file.leaf_index(&["scalar"]).unwrap();
    let repeated = file.leaf_index(LIST).unwrap();
    let mut rg = common::decode_leaves(REPEATED, 0, &[scalar, repeated]).unwrap();
    assert_eq!(
        rg.take(scalar).unwrap().into_flat_i64().unwrap(),
        [Some(12), None, None, Some(19)]
    );
    let list_leaf = rg.take(repeated).unwrap();
    assert_eq!(list_leaf.levels().rep_levels(), Some(&[0, 1, 0, 0, 0][..]));
    let err = list_leaf.into_flat_i64().unwrap_err();
    assert_eq!(err.kind(), ErrorKind::InvalidInput, "{err}");
}

#[test]
fn nested_path_is_preserved_and_levels_distinguish_null_empty_and_populated_lists() {
    let file = ParquetFile::from_slice(REPEATED).unwrap();
    assert_eq!(file.file_len(), REPEATED.len() as u64);
    assert_eq!(file.num_rows(), 4);
    assert_eq!(file.num_row_groups(), 1);

    let meta = file.metadata();
    let list = meta.leaf_by_path(LIST).unwrap();
    assert_eq!(list.path(), LIST);
    assert!(list.is_repeated());
    assert_eq!(list.max_rep_level(), 1);
    assert_eq!(list.max_def_level(), 3);
    let scalar = meta.leaf_by_path(&["scalar"]).unwrap();
    assert!(!scalar.is_repeated());
    assert_eq!(scalar.max_rep_level(), 0);

    let plan = file
        .plan(0, &[list.leaf_index(), scalar.leaf_index()])
        .unwrap();
    assert_eq!(plan.row_group(), 0);
    assert_eq!(plan.num_rows(), 4);
    assert_eq!(plan.leaves().len(), 2);

    let mut rg = plan
        .admit(&Unbounded)
        .unwrap()
        .decode_file_bytes(REPEATED, &DecodeOptions::default())
        .unwrap();
    assert_eq!(
        rg.take(scalar.leaf_index())
            .unwrap()
            .into_flat_i64()
            .unwrap(),
        vec![Some(12), None, None, Some(19)]
    );

    let list_decoded = rg.take(list.leaf_index()).unwrap();
    assert!(list_decoded.is_repeated());
    // row 0: [12, 13] -> def 3, 3; row 1: null list -> def 0; row 2: [] -> def 1; row 3: [19] -> def 3
    let Levels::Repeated {
        max_def,
        max_rep,
        def,
        rep,
    } = list_decoded.levels()
    else {
        panic!("list leaf decodes with repetition levels");
    };
    assert_eq!((*max_def, *max_rep), (3, 1));
    assert_eq!(rep, &[0, 1, 0, 0, 0]);
    assert_eq!(def, &[3, 3, 0, 1, 3]);
    assert_eq!(list_decoded.values(), &TypedValues::Int32(vec![12, 13, 19]));
    assert!(list_decoded.into_flat_i64().is_err());
}

#[test]
fn scalar_conversions_reject_repeated_schema_even_when_all_observed_rep_levels_are_zero() {
    // Schema max_rep_level = 1, but every observed rep_level is 0 (single-element / empty / null lists).
    let levels = Levels::Repeated {
        max_def: 3,
        max_rep: 1,
        def: vec![3, 0, 1, 3],
        rep: vec![0, 0, 0, 0],
    };
    let col = |values| DecodedColumn::new(values, levels.clone()).unwrap();

    let int_col = col(TypedValues::Int32(vec![12, 19]));
    assert!(int_col.is_repeated());
    assert!(int_col.into_flat_i64().is_err());
    assert!(
        col(TypedValues::Double(vec![1.5, 2.5]))
            .into_flat_f64()
            .is_err()
    );
    assert!(
        col(TypedValues::Boolean(vec![true, false]))
            .into_flat_bool()
            .is_err()
    );
    let str_col = col(TypedValues::ByteArray(vec![b"a".to_vec(), b"b".to_vec()]));
    assert!(str_col.clone().into_flat_strings().is_err());
    assert!(str_col.into_flat_bytes().is_err());
}

#[cfg(feature = "writer")]
#[test]
fn ranged_footer_open_binds_authoritative_file_len_and_plans_ranges() {
    let bytes = parquet_fixture();
    let file_len = bytes.len() as u64;

    // A tiny 16-byte tail forces a ranged footer fetch.
    let tail = &bytes[bytes.len() - 16..];
    let mut fetched_range: Option<ByteRange> = None;
    let file = block_on(ParquetFile::open_with(tail, file_len, |range| {
        fetched_range = Some(range);
        std::future::ready(range.slice(&bytes).ok_or("range out of bounds"))
    }))
    .unwrap();

    let fetched = fetched_range.unwrap();
    assert_eq!(fetched.end(), file_len - 8);
    assert_eq!(file.file_len(), file_len);

    let elevation = file.leaf_index(&["elevation"]).unwrap();
    let admitted = file
        .plan(0, &[elevation])
        .unwrap()
        .admit(&Unbounded)
        .unwrap();
    let chunks: Vec<&[u8]> = admitted
        .ranges()
        .map(|r| {
            assert!(r.end() <= file_len);
            r.slice(&bytes).unwrap()
        })
        .collect();
    let mut rg = admitted.decode(&chunks, &DecodeOptions::default()).unwrap();
    assert_eq!(
        rg.take(elevation).unwrap().into_flat_i64().unwrap(),
        vec![Some(12), None, Some(19)]
    );

    // Fetch failures surface as `ReadError::Fetch`, untouched.
    let err = block_on(ParquetFile::open_with(tail, file_len, |_| {
        std::future::ready(Err::<Vec<u8>, _>("offline"))
    }))
    .unwrap_err();
    assert!(matches!(err, ReadError::Fetch("offline")));
}

#[cfg(feature = "writer")]
#[test]
fn parquet_file_error_cases() {
    for bad in [&b"short"[..], b"NOPE00000000PAR1"] {
        let err = ParquetFile::from_slice(bad).unwrap_err();
        assert_eq!(err.stage(), Some(Stage::Footer), "{err}");
        assert_eq!(err.kind(), ErrorKind::Corrupt);
    }

    let bytes = parquet_fixture();
    let file = ParquetFile::from_slice(&bytes).unwrap();
    let elevation = file.leaf_index(&["elevation"]).unwrap();
    assert_eq!(
        file.plan(1, &[elevation]).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert!(matches!(
        file.leaf_index(&["missing", "leaf"]),
        Err(ParquetError::UnknownColumn { path }) if path == vec!["missing", "leaf"]
    ));
}

/// Swap the first (schema) occurrence of two equal-length names, leaving the row-group chunks'
/// `path_in_schema` untouched: the chunk list is now reversed relative to the schema leaves.
#[cfg(feature = "writer")]
#[test]
fn open_rejects_chunks_whose_path_disagrees_with_the_schema_leaf() {
    use mini_parquet::writer::{Column, ColumnData, Values, WriterOptions, write_parquet};

    let cols = [
        Column::new(
            "colaaaa",
            ColumnData::Int32(Values::Required(vec![1, 2, 3])),
        ),
        Column::new(
            "colbbbb",
            ColumnData::Int32(Values::Required(vec![10, 20, 30])),
        ),
    ];
    let mut bytes = write_parquet(&cols, &WriterOptions::default()).unwrap();
    assert!(ParquetFile::from_slice(&bytes).is_ok());

    let find = |bytes: &[u8], needle: &[u8]| {
        bytes
            .windows(needle.len())
            .position(|w| w == needle)
            .unwrap()
    };
    let footer_start = bytes.len() - 8 - {
        let n = bytes.len();
        u32::from_le_bytes(bytes[n - 8..n - 4].try_into().unwrap()) as usize
    };
    let a = footer_start + find(&bytes[footer_start..], b"colaaaa");
    let b = footer_start + find(&bytes[footer_start..], b"colbbbb");
    bytes[a..a + 7].copy_from_slice(b"colbbbb");
    bytes[b..b + 7].copy_from_slice(b"colaaaa");

    let err = ParquetFile::from_slice(&bytes).unwrap_err();
    assert!(
        err.to_string().contains("does not match schema leaf"),
        "{err}"
    );
}

fn mixed_fixture(
    pt: mini_parquet::PhysicalType,
    codec: mini_parquet::CompressionCodec,
    encoding: mini_parquet::Encoding,
) -> common::fixture::ParquetFixtureBuilder {
    use common::fixture::{FixtureChunk, FixtureSchema, ParquetFixtureBuilder};
    use mini_parquet::{CompressionCodec, Encoding, PhysicalType, Repetition::Required};
    let mut builder = ParquetFixtureBuilder::new();
    builder.set_schema(vec![
        FixtureSchema::group("schema", Required, 2),
        FixtureSchema::leaf("id", PhysicalType::Int32, Required),
        FixtureSchema::leaf("sibling", pt, Required),
    ]);
    let mut chunks = Vec::new();
    for (name, pt, codec, encoding) in [
        (
            "id",
            PhysicalType::Int32,
            CompressionCodec::Uncompressed,
            Encoding::Plain,
        ),
        ("sibling", pt, codec, encoding),
    ] {
        let payload = [7, 0, 0, 0, 8, 0, 0, 0];
        let (page, _, comp) = common::pages::wrap_data_page_v1(8, &payload, 2, encoding);
        let offset = builder.write_page_bytes(&page);
        chunks.push(FixtureChunk {
            pt,
            path: vec![name.into()],
            codec,
            encoding,
            offset,
            uncomp: comp,
            comp,
            num_values: 2,
            min_value: None,
            max_value: None,
            null_count: None,
        });
    }
    builder.push_row_group(4, 2, chunks.iter().map(|c| c.uncomp as i64).sum(), chunks);
    builder.with_last_rg_encodings(vec![
        vec![Encoding::Plain, Encoding::Unknown(9)],
        vec![encoding],
    ]);
    builder
}

#[test]
fn unsupported_wire_ids_are_local_to_the_selected_leaf_or_page() {
    use mini_parquet::{
        CompressionCodec as C, Encoding as E, ParquetError, PhysicalType as P, Unsupported as U,
    };
    for (pt, codec, enc, expected) in [
        (
            P::Int32,
            C::Uncompressed,
            E::Unknown(9),
            U::Encoding("BYTE_STREAM_SPLIT (id 9)".into()),
        ),
        (
            P::Int32,
            C::Uncompressed,
            E::Unknown(99),
            U::Encoding("unknown (id 99)".into()),
        ),
        (
            P::Int32,
            C::Unknown(99),
            E::Plain,
            U::Codec("unknown (id 99)".into()),
        ),
        (
            P::Int32,
            C::Unknown(3),
            E::Plain,
            U::Codec("lzo (id 3)".into()),
        ),
        (
            P::Unknown(99),
            C::Uncompressed,
            E::Plain,
            U::Type("physical type id 99".into()),
        ),
    ] {
        let (bytes, _) = mixed_fixture(pt, codec, enc).finish();
        let file = ParquetFile::from_slice(&bytes).unwrap();
        let cm = file.metadata().row_groups()[0].column(1).unwrap();
        assert_eq!(
            (cm.physical_type(), cm.codec(), cm.encodings()),
            (pt, codec, &[enc][..])
        );
        assert_eq!(
            common::decode_path(&bytes, 0, &["id"])
                .unwrap()
                .into_flat_i64()
                .unwrap(),
            [Some(7), Some(8)]
        );
        let err = common::decode_path(&bytes, 0, &["sibling"]).unwrap_err();
        assert!(
            matches!(err, ParquetError::Unsupported(ref reason) if reason == &expected),
            "{err}"
        );
    }
}

#[test]
fn opaque_footer_metadata_preserves_bytes_and_integer_projection() {
    use mini_parquet::{CompressionCodec, Encoding, PhysicalType};
    let mut builder = mixed_fixture(
        PhysicalType::Int32,
        CompressionCodec::Uncompressed,
        Encoding::Plain,
    );
    builder.add_kv(b"user", [0xff, 0x80]);
    builder.add_kv([0x80], b"value");
    builder.add_kv("text", "hello");
    builder.add_raw_kv(b"missing", None);
    builder.add_kv(b"geo", [0xff]);
    let (bytes, _) = builder.finish();
    let file = ParquetFile::from_slice(&bytes).unwrap();
    let meta = file.metadata();
    assert_eq!(meta.key_value_bytes(b"user"), Some(&[0xff, 0x80][..]));
    assert_eq!(meta.key_value_bytes(&[0x80]), Some(&b"value"[..]));
    assert_eq!(
        meta.key_value_metadata_bytes()[3],
        (b"missing".to_vec(), None)
    );
    assert_eq!(meta.key_value_metadata().len(), 1);
    assert_eq!(meta.key_value_metadata()["text"], "hello");
    assert_eq!(
        common::decode_path(&bytes, 0, &["id"])
            .unwrap()
            .into_flat_i64()
            .unwrap(),
        [Some(7), Some(8)]
    );
    #[cfg(feature = "geoparquet")]
    {
        let err = mini_parquet::geoparquet::parse_geo_metadata(meta).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::Corrupt);
        assert_eq!(err.stage(), Some(mini_parquet::Stage::GeoMetadata));
        assert!(err.to_string().contains("UTF-8"), "{err}");
    }
}
