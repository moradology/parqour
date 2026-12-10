use super::*;
use crate::compact::{CompactType, CompactWriter};
use crate::metadata::{StoredBounds, parse_file_metadata};
#[cfg(all(feature = "snappy", feature = "zstd"))]
use crate::test_support::{codecs::compress, pages::wrap_data_page_v1};

#[cfg(all(feature = "snappy", feature = "zstd"))]
fn write_plain_bytes_page(strings: &[&[u8]], codec: CompressionCodec) -> (Vec<u8>, usize, usize) {
    let mut raw = Vec::new();
    for s in strings {
        raw.extend_from_slice(&(s.len() as u32).to_le_bytes());
        raw.extend_from_slice(s);
    }
    wrap_data_page_v1(
        raw.len(),
        &compress(&raw, codec),
        strings.len(),
        Encoding::Plain,
    )
}

#[cfg(all(feature = "snappy", feature = "zstd"))]
#[test]
fn parses_footer_and_decodes_snappy_zstd_dict_and_nullable_columns() {
    // Construct a valid minimal Parquet file with:
    // col0: "path" (REQUIRED BYTE_ARRAY, SNAPPY, PLAIN)
    // col1: "offset" (OPTIONAL INT64, ZSTD, RLE_DICTIONARY)
    let mut file = Vec::from(*crate::metadata::PARQUET_MAGIC);

    let path_off = file.len() as i64;
    let (path_page, p_uncomp, p_comp) = write_plain_bytes_page(
        &[b"https://cdn/granule.nc", b"https://cdn/granule.nc"],
        CompressionCodec::Snappy,
    );
    file.extend_from_slice(&path_page);

    // col1 dictionary page: [100i64, 500i64]
    let dict_off = file.len() as i64;
    let mut dict_raw = Vec::new();
    dict_raw.extend_from_slice(&100i64.to_le_bytes());
    dict_raw.extend_from_slice(&500i64.to_le_bytes());
    let dict_comp = compress(&dict_raw, CompressionCodec::Zstd);
    let mut d_hdr = CompactWriter::new();
    let mut l = 0;
    d_hdr.write_i32_field(&mut l, 1, 2); // DICTIONARY_PAGE
    d_hdr.write_i32_field(&mut l, 2, dict_raw.len() as i32);
    d_hdr.write_i32_field(&mut l, 3, dict_comp.len() as i32);
    d_hdr.write_field_hdr(&mut l, 7, CompactType::Struct);
    let mut dl = 0;
    d_hdr.write_i32_field(&mut dl, 1, 2);
    d_hdr.write_i32_field(&mut dl, 2, i32::from(Encoding::Plain));
    d_hdr.write_stop();
    d_hdr.write_stop();
    file.extend_from_slice(&d_hdr.buf);
    file.extend_from_slice(&dict_comp);

    // col1 data page: row 0 present (def=1, dict[0]=100), row 1 null (def=0)
    let data_off = file.len() as i64;
    let mut dp_raw = Vec::new();
    // def_levels (bit_width=1, 2 values [1, 0] -> bit-packed 1 group = 8 values = byte 0x01; len=3: varint(3), 0x01)
    let def_rle = [0x03u8, 0x01u8];
    dp_raw.extend_from_slice(&(def_rle.len() as u32).to_le_bytes());
    dp_raw.extend_from_slice(&def_rle);
    // RLE_DICTIONARY: bit_width = 1, 1 value (index 0) -> RLE repeat (count 1 -> hdr=2, byte 0x00)
    dp_raw.push(1);
    dp_raw.extend_from_slice(&[0x02, 0x00]);
    let dp_comp = compress(&dp_raw, CompressionCodec::Zstd);

    let mut dp_hdr = CompactWriter::new();
    let mut l = 0;
    dp_hdr.write_i32_field(&mut l, 1, 0); // DATA_PAGE
    dp_hdr.write_i32_field(&mut l, 2, dp_raw.len() as i32);
    dp_hdr.write_i32_field(&mut l, 3, dp_comp.len() as i32);
    dp_hdr.write_field_hdr(&mut l, 5, CompactType::Struct);
    let mut dh = 0;
    dp_hdr.write_i32_field(&mut dh, 1, 2);
    dp_hdr.write_i32_field(&mut dh, 2, i32::from(Encoding::RleDictionary));
    dp_hdr.write_i32_field(&mut dh, 3, i32::from(Encoding::Rle));
    dp_hdr.write_i32_field(&mut dh, 4, i32::from(Encoding::Rle));
    dp_hdr.write_stop();
    dp_hdr.write_stop();
    file.extend_from_slice(&dp_hdr.buf);
    file.extend_from_slice(&dp_comp);
    let col1_total_comp = file.len() as i64 - dict_off;

    use crate::test_support::fixture::{FixtureChunk, FixtureSchema, ParquetFixtureBuilder};
    let mut builder = ParquetFixtureBuilder::from_prefix(file);
    builder.set_schema(vec![
        FixtureSchema::group("schema", Repetition::Required, 2),
        FixtureSchema::leaf("path", PhysicalType::ByteArray, Repetition::Required),
        FixtureSchema::leaf("offset", PhysicalType::Int64, Repetition::Optional),
    ]);
    builder.push_row_group(
        0,
        2,
        64,
        vec![
            FixtureChunk {
                pt: PhysicalType::ByteArray,
                path: vec!["path".into()],
                codec: CompressionCodec::Snappy,
                encoding: Encoding::Plain,
                offset: path_off,
                uncomp: p_uncomp,
                comp: p_comp,
                num_values: 2,
                min_value: None,
                max_value: None,
                null_count: None,
            },
            FixtureChunk {
                pt: PhysicalType::Int64,
                path: vec!["offset".into()],
                codec: CompressionCodec::Zstd,
                encoding: Encoding::RleDictionary,
                offset: data_off,
                uncomp: dict_raw.len() + dp_raw.len(),
                comp: col1_total_comp as usize,
                num_values: 2,
                min_value: None,
                max_value: None,
                null_count: None,
            },
        ],
    );
    builder.with_last_rg_dict_offsets(vec![None, Some(dict_off)]);
    builder.add_kv("geo", r#"{"primary_column":"geometry"}"#);
    let file = builder.finish().0;

    let parsed = ParquetFile::from_slice(&file).unwrap();
    assert_eq!(parsed.num_rows(), 2);
    assert_eq!(
        parsed.metadata().key_value_metadata().get("geo").unwrap(),
        r#"{"primary_column":"geometry"}"#
    );

    assert_eq!(
        crate::test_support::decode_path(&file, 0, &["path"])
            .unwrap()
            .into_flat_strings()
            .unwrap(),
        vec![
            Some("https://cdn/granule.nc".to_string()),
            Some("https://cdn/granule.nc".to_string()),
        ]
    );
    assert_eq!(
        crate::test_support::decode_path(&file, 0, &["offset"])
            .unwrap()
            .into_flat_i64()
            .unwrap(),
        vec![Some(100), None]
    );
}

#[test]
fn parses_logical_types_column_orders_and_typed_stats_safety() {
    let mut fmd = CompactWriter::new();
    let mut fl = 0i16;
    fmd.write_i32_field(&mut fl, 1, 2); // version
    // schema: root + 5 leaves: ts_ns (TIMESTAMP NANOS), dt (DATE), label (STRING), cloud (DOUBLE), flag (BOOLEAN)
    fmd.write_field_hdr(&mut fl, 2, CompactType::List);
    fmd.write_list_header(CompactType::Struct, 6);
    // root
    let mut sl = 0;
    fmd.write_str_field(&mut sl, 4, "schema");
    fmd.write_i32_field(&mut sl, 5, 5);
    fmd.write_stop();

    // 0: ts_ns (INT64, TIMESTAMP(isAdjustedToUTC=true, NANOS))
    let mut sl = 0;
    fmd.write_i32_field(&mut sl, 1, i32::from(PhysicalType::Int64));
    fmd.write_i32_field(&mut sl, 3, Repetition::Optional as i32);
    fmd.write_str_field(&mut sl, 4, "ts_ns");
    fmd.write_field_hdr(&mut sl, 10, CompactType::Struct);
    let mut lt = 0;
    fmd.write_field_hdr(&mut lt, 8, CompactType::Struct); // TIMESTAMP
    let mut ts = 0;
    fmd.write_field_hdr(&mut ts, 1, CompactType::BoolTrue);
    fmd.write_field_hdr(&mut ts, 2, CompactType::Struct);
    let mut unit = 0;
    fmd.write_field_hdr(&mut unit, 3, CompactType::Struct); // NANOS
    fmd.write_stop(); // NanoSeconds {}
    fmd.write_stop(); // TimeUnit
    fmd.write_stop(); // TimestampType
    fmd.write_stop(); // LogicalType
    fmd.write_stop(); // SchemaElement

    // 1: dt (INT32, DATE)
    let mut sl = 0;
    fmd.write_i32_field(&mut sl, 1, i32::from(PhysicalType::Int32));
    fmd.write_i32_field(&mut sl, 3, Repetition::Optional as i32);
    fmd.write_str_field(&mut sl, 4, "dt");
    fmd.write_field_hdr(&mut sl, 10, CompactType::Struct);
    let mut lt = 0;
    fmd.write_field_hdr(&mut lt, 6, CompactType::Struct); // DATE
    fmd.write_stop();
    fmd.write_stop();
    fmd.write_stop();

    // 2: label (BYTE_ARRAY, STRING)
    let mut sl = 0;
    fmd.write_i32_field(&mut sl, 1, i32::from(PhysicalType::ByteArray));
    fmd.write_i32_field(&mut sl, 3, Repetition::Optional as i32);
    fmd.write_str_field(&mut sl, 4, "label");
    fmd.write_field_hdr(&mut sl, 10, CompactType::Struct);
    let mut lt = 0;
    fmd.write_field_hdr(&mut lt, 1, CompactType::Struct); // STRING
    fmd.write_stop();
    fmd.write_stop();
    fmd.write_stop();

    // 3: cloud (DOUBLE)
    let mut sl = 0;
    fmd.write_i32_field(&mut sl, 1, i32::from(PhysicalType::Double));
    fmd.write_i32_field(&mut sl, 3, Repetition::Optional as i32);
    fmd.write_str_field(&mut sl, 4, "cloud");
    fmd.write_stop();

    // 4: flag (BOOLEAN)
    let mut sl = 0;
    fmd.write_i32_field(&mut sl, 1, i32::from(PhysicalType::Boolean));
    fmd.write_i32_field(&mut sl, 3, Repetition::Required as i32);
    fmd.write_str_field(&mut sl, 4, "flag");
    fmd.write_stop();

    fmd.write_i64_field(&mut fl, 3, 2); // num_rows

    // column_orders (field 7): [TypeDefinedOrder, TypeDefinedOrder, TypeDefinedOrder, TypeDefinedOrder, Undefined]
    fmd.write_field_hdr(&mut fl, 7, CompactType::List);
    fmd.write_list_header(CompactType::Struct, 5);
    for i in 0..5 {
        if i < 4 {
            let mut col_ord = 0;
            fmd.write_field_hdr(&mut col_ord, 1, CompactType::Struct); // TypeDefinedOrder
            fmd.write_stop();
            fmd.write_stop();
        } else {
            // Empty ColumnOrder struct -> Undefined
            fmd.write_stop();
        }
    }
    fmd.write_stop();

    let meta = parse_file_metadata(&fmd.buf).unwrap();
    assert_eq!(meta.leaves().len(), 5);
    assert_eq!(
        meta.leaves[0].logical_type,
        Some(LogicalType::Timestamp {
            is_adjusted_to_utc: true,
            unit: TimeUnit::Nanos,
        })
    );
    assert_eq!(
        meta.leaves[0].timestamp_unit(),
        Some((TimeUnit::Nanos, true))
    );
    assert_eq!(meta.leaves[1].logical_type, Some(LogicalType::Date));
    assert!(meta.leaves[1].is_date());
    assert_eq!(meta.leaves[2].logical_type, Some(LogicalType::String));
    assert!(meta.leaves[2].is_string());
    assert_eq!(meta.column_order(0), ColumnOrder::TypeDefinedOrder);
    assert_eq!(meta.column_order(2), ColumnOrder::TypeDefinedOrder);
    assert_eq!(meta.column_order(4), ColumnOrder::Undefined);

    // Negative pre-1970 INT64 bounds decode cleanly with signed i64::from_le_bytes
    let st_ts = ColumnStats {
        bounds: StoredBounds::Exact(
            (-86_400_000_000_000i64).to_le_bytes().to_vec(),
            1_000_000_000i64.to_le_bytes().to_vec(),
        ),
        null_count: Some(0),
        nan_count: None,
    };
    assert_eq!(
        st_ts.min_max_i64(&meta.leaves[0], meta.column_order(0)),
        Some((-86_400_000_000_000, 1_000_000_000))
    );

    // Legacy min/max (fields 1/2) must conservatively return None
    let st_legacy = ColumnStats {
        bounds: match st_ts.bounds() {
            Bounds::Exact { min, max } => StoredBounds::Legacy(min.to_vec(), max.to_vec()),
            other => panic!("{other:?}"),
        },
        ..st_ts.clone()
    };
    assert_eq!(
        st_legacy.min_max_i64(&meta.leaves[0], meta.column_order(0)),
        None
    );

    // BYTE_ARRAY string stats require TypeDefinedOrder and valid UTF-8
    let st_str = ColumnStats {
        bounds: StoredBounds::Exact(b"sentinel-2a".to_vec(), b"sentinel-2b".to_vec()),
        null_count: Some(0),
        nan_count: None,
    };
    assert_eq!(
        st_str.min_max_str(&meta.leaves[2], ColumnOrder::TypeDefinedOrder),
        Some(("sentinel-2a", "sentinel-2b"))
    );
    assert_eq!(
        st_str.min_max_str(&meta.leaves[2], ColumnOrder::Undefined),
        None
    );

    // NaN float/double bounds must return None
    let st_nan = ColumnStats {
        bounds: StoredBounds::Exact(
            f64::NAN.to_le_bytes().to_vec(),
            15.0f64.to_le_bytes().to_vec(),
        ),
        null_count: Some(0),
        nan_count: Some(1),
    };
    assert_eq!(
        st_nan.min_max_f64(&meta.leaves[3], meta.column_order(3)),
        None
    );

    // ColumnOrder::Undefined rejects bool stats
    let st_bool = ColumnStats {
        bounds: StoredBounds::Exact(vec![0], vec![1]),
        null_count: Some(0),
        nan_count: None,
    };
    assert_eq!(
        st_bool.min_max_bool(&meta.leaves[4], meta.column_order(4)),
        None
    );
    assert_eq!(
        st_bool.min_max_bool(&meta.leaves[4], ColumnOrder::TypeDefinedOrder),
        Some((false, true))
    );
}

#[cfg(feature = "writer")]
#[test]
fn leaf_index_and_plan_ranges_are_checked_and_sorted() {
    use crate::writer::{Column, ColumnData, Values, WriterOptions, write_parquet};

    let cols = [
        Column::new("id", ColumnData::Int64(Values::Required(vec![10, 20, 30]))),
        Column::new(
            "name",
            ColumnData::Utf8(Values::Optional(vec![
                Some("alpha".into()),
                None,
                Some("gamma".into()),
            ])),
        ),
    ];
    let opts = WriterOptions::default().with_compression(CompressionCodec::Uncompressed);
    let bytes = write_parquet(&cols, &opts).unwrap();
    let file = ParquetFile::from_slice(&bytes).unwrap();

    let id = file.leaf_index(&["id"]).unwrap();
    let name = file.leaf_index(&["name"]).unwrap();
    // Requested order and duplicates do not matter: plans are sorted and deduplicated.
    let plan = file.plan(0, &[name, id, name]).unwrap();
    assert_eq!(plan.leaves().collect::<Vec<_>>(), [id, name]);
    let ranges: Vec<ByteRange> = plan.ranges().collect();
    assert!(ranges[0].end() <= ranges[1].start());
    assert!(ranges[1].end() <= file.file_len());
    assert_eq!(plan.num_rows(), 3);

    let decoded = crate::test_support::decode_leaves(&bytes, 0, &[id]).unwrap();
    assert!(
        matches!(decoded.column(id).unwrap().values(), TypedValues::Int64(v) if v == &[10, 20, 30])
    );
    assert!(decoded.column(name).is_none());

    assert_eq!(
        file.leaf_index(&["missing"]).unwrap_err().kind(),
        ErrorKind::NotFound
    );
    assert_eq!(
        file.plan(1, &[id]).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        file.plan(0, &[7]).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
}

#[test]
fn parquet_error_kind_classifies_every_variant() {
    let cases: &[(ParquetError, ErrorKind)] = &[
        (
            ParquetError::footer("bad PAR1 magic".into()),
            ErrorKind::Corrupt,
        ),
        (
            ParquetError::page_header("truncated varint".into()),
            ErrorKind::Corrupt,
        ),
        (
            ParquetError::codec("snappy decode failed".into()),
            ErrorKind::Corrupt,
        ),
        (
            Unsupported::Codec("LZ4_RAW".into()).into(),
            ErrorKind::Unsupported,
        ),
        (
            Unsupported::FeatureDisabled("zstd").into(),
            ErrorKind::Unsupported,
        ),
        (
            ParquetError::UnknownColumn {
                path: vec!["bbox".into(), "missing".into()],
            },
            ErrorKind::NotFound,
        ),
        (
            ParquetError::InvalidInput("row group 9".into()),
            ErrorKind::InvalidInput,
        ),
        (
            MemoryError::too_large(10, 5).into(),
            ErrorKind::LimitExceeded,
        ),
        (MemoryError::busy(10, 50).into(), ErrorKind::Busy),
        (ParquetError::Cancelled, ErrorKind::Cancelled),
    ];

    for (err, expected) in cases {
        assert_eq!(err.kind(), *expected, "unexpected kind for {err:?}");
    }
    assert_eq!(
        ParquetError::page_header("x".into()).stage(),
        Some(Stage::PageHeader)
    );
    assert_eq!(ParquetError::Cancelled.stage(), None);
}
