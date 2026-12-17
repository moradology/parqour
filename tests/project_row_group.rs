//! External acceptance tests for row-group planning and decoding.

#[path = "../src/test_support/mod.rs"]
mod common;

use common::block_on;
use parqour::{ByteRange, ParquetError, ReadError, Stage};
use parqour::{
    DecodeOptions, DecodedColumn, ErrorKind, Levels, ParquetFile, TypedValues, Unbounded,
};

const REPEATED: &[u8] = include_bytes!("fixtures/repeated_projection.parquet");
const LIST: &[&str] = &["values", "list", "element"];

fn parquet_fixture() -> Vec<u8> {
    use common::writer::{Column, ColumnData, Values, WriterOptions, write_parquet};

    let cols = [
        Column::new(
            "elevation",
            ColumnData::Int32(Values::Optional(vec![Some(12), None, Some(19)])),
        ),
        Column::new(
            "payload",
            ColumnData::Binary(Values::Required(vec![vec![1, 2, 3]; 3])),
        ),
    ];
    write_parquet(&cols, &WriterOptions::default()).unwrap()
}

#[test]
fn plan_nullable_columns_by_path_from_an_opened_file() {
    let bytes = parquet_fixture();
    let file = ParquetFile::from_slice(&bytes).unwrap();
    let payload = file.leaf_index(&["payload"]).unwrap();
    let elevation = file.leaf_index(&["elevation"]).unwrap();

    // Leaves are deduplicated and decoded in schema order.
    let plan = file.plan(0, &[payload, elevation, payload]).unwrap();
    assert_eq!(plan.leaves().collect::<Vec<_>>(), vec![elevation, payload]);

    let mut rg = plan
        .admit(&Unbounded)
        .unwrap()
        .decode_slice(&bytes, &DecodeOptions::default())
        .unwrap();
    assert_eq!(
        rg.read::<Vec<Option<i64>>>(elevation).unwrap(),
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
        rg.read::<Vec<Option<i64>>>(scalar).unwrap(),
        [Some(12), None, None, Some(19)]
    );
    let list_leaf = rg.take(repeated).unwrap();
    assert_eq!(list_leaf.levels().rep_levels(), Some(&[0, 1, 0, 0, 0][..]));
    let err = list_leaf.read::<Vec<Option<i64>>>().unwrap_err();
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
        .decode_slice(REPEATED, &DecodeOptions::default())
        .unwrap();
    assert_eq!(
        rg.take(scalar.leaf_index())
            .unwrap()
            .read::<Vec<Option<i64>>>()
            .unwrap(),
        vec![Some(12), None, None, Some(19)]
    );

    let list_decoded = rg.take(list.leaf_index()).unwrap();
    assert!(list_decoded.is_repeated());
    // row 0: [12, 13] -> def 3, 3; row 1: null list -> def 0; row 2: [] -> def 1; row 3: [19] -> def 3
    let Levels::Repeated {
        repeated_def_level,
        max_def,
        max_rep,
        def,
        rep,
    } = list_decoded.levels()
    else {
        panic!("list leaf decodes with repetition levels");
    };
    assert_eq!(*repeated_def_level, Some(2));
    assert_eq!((*max_def, *max_rep), (3, 1));
    assert_eq!(rep, &[0, 1, 0, 0, 0]);
    assert_eq!(def, &[3, 3, 0, 1, 3]);
    assert_eq!(list_decoded.values(), &TypedValues::Int32(vec![12, 13, 19]));
    assert!(list_decoded.read::<Vec<Option<i64>>>().is_err());
}

#[test]
fn scalar_conversions_reject_repeated_schema_even_when_all_observed_rep_levels_are_zero() {
    // Schema max_rep_level = 1, but every observed rep_level is 0 (single-element / empty / null lists).
    let levels = Levels::Repeated {
        repeated_def_level: None,
        max_def: 3,
        max_rep: 1,
        def: vec![3, 0, 1, 3],
        rep: vec![0, 0, 0, 0],
    };
    let col = |values| DecodedColumn::new(values, levels.clone()).unwrap();

    let int_col = col(TypedValues::Int32(vec![12, 19]));
    assert!(int_col.is_repeated());
    assert!(int_col.read::<Vec<Option<i64>>>().is_err());
    assert!(
        col(TypedValues::Double(vec![1.5, 2.5]))
            .read::<Vec<Option<f64>>>()
            .is_err()
    );
    assert!(
        col(TypedValues::Boolean(vec![true, false]))
            .read::<Vec<Option<bool>>>()
            .is_err()
    );
    let str_col = col(TypedValues::ByteArray(
        parqour::ByteArrayBuffer::from_slices([b"a", b"b"]).unwrap(),
    ));
    assert!(str_col.clone().read::<Vec<Option<String>>>().is_err());
    assert!(str_col.read::<Vec<Option<Vec<u8>>>>().is_err());
}

#[test]
fn ranged_footer_open_binds_authoritative_file_len_and_plans_ranges() {
    let bytes = parquet_fixture();
    let file_len = bytes.len() as u64;

    // A tiny 16-byte tail forces a ranged footer fetch.
    let tail = &bytes[bytes.len() - 16..];
    let mut fetched_range: Option<ByteRange> = None;
    let file = block_on(ParquetFile::open_with(tail, file_len, |ranges| {
        let range = ByteRange::try_from(ranges[0].clone()).unwrap();
        fetched_range = Some(range);
        std::future::ready(
            range
                .slice(&bytes)
                .map(|b| vec![b])
                .ok_or("range out of bounds"),
        )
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
        rg.read::<Vec<Option<i64>>>(elevation).unwrap(),
        vec![Some(12), None, Some(19)]
    );

    // Fetch failures surface as `ReadError::Fetch`, untouched.
    let err = block_on(ParquetFile::open_with(tail, file_len, |_| {
        std::future::ready(Err::<Vec<Vec<u8>>, _>("offline"))
    }))
    .unwrap_err();
    assert!(matches!(err, ReadError::Fetch("offline")));
}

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
#[test]
fn open_rejects_chunks_whose_path_disagrees_with_the_schema_leaf() {
    use common::writer::{Column, ColumnData, Values, WriterOptions, write_parquet};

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
    pt: parqour::PhysicalType,
    codec: parqour::CompressionCodec,
    encoding: parqour::Encoding,
) -> common::fixture::ParquetFixtureBuilder {
    use common::fixture::{FixtureChunk, FixtureSchema, ParquetFixtureBuilder};
    use parqour::{CompressionCodec, Encoding, PhysicalType, Repetition::Required};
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
        // A single literal run containing two little-endian INT32 values, then EOF.
        let framed_lzo = [
            0, 0, 0, 8, 0, 0, 0, 12, 25, 7, 0, 0, 0, 8, 0, 0, 0, 17, 0, 0,
        ];
        let compressed = if codec == CompressionCodec::Lzo {
            &framed_lzo[..]
        } else {
            &payload
        };
        let (page, _, comp) = common::pages::wrap_data_page_v1(8, compressed, 2, encoding);
        let offset = builder.write_page_bytes(&page);
        chunks.push(FixtureChunk {
            pt,
            path: vec![name.into()],
            codec,
            encoding,
            offset,
            uncomp: comp - compressed.len() + payload.len(),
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
    use parqour::{
        CompressionCodec as C, Encoding as E, ParquetError, PhysicalType as P, Unsupported as U,
    };
    for (pt, codec, enc, expected) in [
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
        #[cfg(not(feature = "lzo"))]
        (P::Int32, C::Lzo, E::Plain, U::FeatureDisabled("lzo")),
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
                .read::<Vec<Option<i64>>>()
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

#[cfg(feature = "lzo")]
#[test]
fn projects_hadoop_lzo_page() {
    use parqour::{CompressionCodec, Encoding, PhysicalType};
    let (bytes, _) =
        mixed_fixture(PhysicalType::Int32, CompressionCodec::Lzo, Encoding::Plain).finish();
    let file = ParquetFile::from_slice(&bytes).unwrap();
    assert_eq!(
        file.metadata().row_groups()[0].column(1).unwrap().codec(),
        CompressionCodec::Lzo
    );
    assert_eq!(
        common::decode_path(&bytes, 0, &["sibling"])
            .unwrap()
            .read::<Vec<Option<i64>>>()
            .unwrap(),
        [Some(7), Some(8)]
    );
}

#[test]
fn opaque_footer_metadata_preserves_bytes_and_integer_projection() {
    use parqour::{CompressionCodec, Encoding, PhysicalType};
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
            .read::<Vec<Option<i64>>>()
            .unwrap(),
        [Some(7), Some(8)]
    );
    #[cfg(feature = "geoparquet")]
    {
        let err = parqour::geoparquet::parse_geo_metadata(meta).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::Corrupt);
        assert_eq!(err.stage(), Some(parqour::Stage::GeoMetadata));
        assert!(err.to_string().contains("UTF-8"), "{err}");
    }
}

mod repeated_strings {
    use super::*;
    use Repetition::{Optional, Repeated, Required};
    use common::fixture::{FixtureChunk, FixtureSchema, ParquetFixtureBuilder};
    use common::pages::wrap_data_page_v1;
    use parqour::{CompressionCodec, Encoding, PhysicalType, Repetition};

    fn container(name: &str, rep: Repetition, converted_type: i32) -> FixtureSchema {
        FixtureSchema::Group {
            name: name.into(),
            rep,
            num_children: 1,
            converted_type: Some(converted_type),
        }
    }

    fn leaf(name: &str, rep: Repetition) -> FixtureSchema {
        FixtureSchema::leaf(name, PhysicalType::ByteArray, rep)
    }

    // Each physical string is "a". Emit one RLE run per rep/def slot.
    fn chunk(
        b: &mut ParquetFixtureBuilder,
        path: &[&str],
        rep: &[u16],
        def: &[u16],
        max_def: u16,
    ) -> FixtureChunk {
        let mut payload = Vec::new();
        for levels in [rep, def] {
            payload.extend_from_slice(&(levels.len() as u32 * 2).to_le_bytes());
            for &level in levels {
                payload.extend_from_slice(&[2, level as u8]);
            }
        }
        for _ in def.iter().filter(|&&d| d == max_def) {
            payload.extend_from_slice(b"\x01\0\0\0a");
        }
        let (page, uncomp, comp) =
            wrap_data_page_v1(payload.len(), &payload, def.len(), Encoding::Plain);
        FixtureChunk {
            pt: PhysicalType::ByteArray,
            path: path.iter().map(|s| s.to_string()).collect(),
            codec: CompressionCodec::Uncompressed,
            encoding: Encoding::Plain,
            offset: b.write_page_bytes(&page),
            uncomp,
            comp,
            num_values: def.len(),
            min_value: None,
            max_value: None,
            null_count: None,
        }
    }

    fn read(
        mut schema: Vec<FixtureSchema>,
        columns: &[(&[&str], &[u16], u16)],
        rep: &[u16],
        entry: u16,
    ) -> DecodedColumn {
        let mut b = ParquetFixtureBuilder::new();
        schema.insert(0, FixtureSchema::group("schema", Required, 1));
        b.set_schema(schema);
        let start = b.len();
        let chunks = columns
            .iter()
            .map(|(path, def, max)| chunk(&mut b, path, rep, def, *max))
            .collect();
        b.push_row_group(
            start,
            rep.iter().filter(|&&r| r == 0).count() as i64,
            (b.len() - start) as i64,
            chunks,
        );
        let bytes = b.finish().0;
        let file = ParquetFile::from_slice(&bytes).unwrap();
        let (path, def, _) = columns.last().unwrap();
        let leaf = file.leaf_index(path).unwrap();
        assert_eq!(
            file.metadata().leaves()[leaf].repeated_def_level(),
            Some(entry)
        );
        let column = common::decode_path(&bytes, 0, path).unwrap();
        assert_eq!(column.levels().rep_levels(), Some(rep));
        assert_eq!(column.levels().def_levels(), Some(*def));
        column
    }

    #[test]
    fn list_nullability_matrix() {
        for outer in [Required, Optional] {
            for element in [Required, Optional] {
                let entry = 1 + u16::from(outer == Optional);
                let max = entry + u16::from(element == Optional);
                let mut def = vec![entry - 1]; // empty list
                let mut rep = vec![0];
                let mut expected = vec![vec![]];
                if outer == Optional {
                    def.push(0);
                    rep.push(0);
                    expected.push(vec![]);
                }
                def.push(max);
                rep.push(0);
                let mut populated = vec![Some("a".to_owned())];
                if element == Optional {
                    def.push(entry);
                    rep.push(1);
                    populated.push(None);
                }
                expected.push(populated);
                let col = read(
                    vec![
                        container("values", outer, 3),
                        FixtureSchema::group("list", Repeated, 1),
                        leaf("element", element),
                    ],
                    &[(LIST, &def, max)],
                    &rep,
                    entry,
                );
                let (values, levels) = col.clone().into_parts();
                let rebuilt = DecodedColumn::new(values, levels).unwrap();
                assert_eq!(rebuilt, col);
                for column in [col, rebuilt] {
                    assert_eq!(
                        column.into_row_grouped_strings(expected.len()).unwrap(),
                        expected
                    );
                }
            }
        }
    }

    #[test]
    fn two_level_list_and_map_values() {
        let col = read(
            vec![container("list", Optional, 3), leaf("item", Repeated)],
            &[(&["list", "item"], &[1, 0, 2], 2)],
            &[0, 0, 0],
            2,
        );
        assert_eq!(
            col.into_row_grouped_strings(3).unwrap(),
            [vec![], vec![], vec![Some("a".into())]]
        );

        let col = read(
            vec![
                container("map", Optional, 1),
                FixtureSchema::group("key_value", Repeated, 2),
                leaf("key", Required),
                leaf("value", Optional),
            ],
            &[
                (&["map", "key_value", "key"], &[1, 2, 2], 2),
                (&["map", "key_value", "value"], &[1, 2, 3], 3),
            ],
            &[0, 0, 1],
            2,
        );
        assert_eq!(
            col.into_row_grouped_strings(2).unwrap(),
            [vec![], vec![None, Some("a".into())]]
        );
    }

    #[test]
    fn manually_assembled_column_needs_a_threshold_only_for_ambiguous_slots() {
        let manual = |def| {
            DecodedColumn::new(
                TypedValues::ByteArray(parqour::ByteArrayBuffer::from_slices([b"a"]).unwrap()),
                Levels::Repeated {
                    repeated_def_level: None,
                    max_def: 2,
                    max_rep: 1,
                    rep: vec![0, 0],
                    def,
                },
            )
            .unwrap()
        };
        assert_eq!(
            manual(vec![0, 2]).into_row_grouped_strings(2).unwrap(),
            [vec![], vec![Some("a".into())]]
        );
        assert_eq!(
            manual(vec![1, 2])
                .into_row_grouped_strings(2)
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidInput
        );
        assert_eq!(
            manual(vec![1, 2])
                .into_row_grouped_strings_at(2, 2)
                .unwrap(),
            [vec![], vec![Some("a".into())]]
        );
    }

    #[test]
    fn nested_repetition_rejects_both_grouping_methods() {
        let col = read(
            vec![
                FixtureSchema::group("outer", Repeated, 1),
                leaf("inner", Repeated),
            ],
            &[(&["outer", "inner"], &[2, 2], 2)],
            &[0, 2],
            2,
        );
        for result in [
            col.clone().into_row_grouped_strings(1),
            col.into_row_grouped_strings_at(1, 2),
        ] {
            assert_eq!(result.unwrap_err().kind(), ErrorKind::InvalidInput);
        }
    }
}
