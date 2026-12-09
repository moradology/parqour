use mini_parquet::{ByteRange, DecodedColumn, ParquetError, ParquetFile, TypedValues};

#[test]
fn project_nullable_columns_by_path_from_an_opened_file() {
    use mini_parquet::{ParquetError, ParquetFile};

    let bytes = parquet_fixture(None);
    let file = ParquetFile::from_slice(&bytes).unwrap();
    let plan = file
        .project_row_group(0, &[&["geometry"], &["elevation"]])
        .unwrap();
    assert_eq!(plan.columns()[0].path(), &["geometry"]);
    let column = &plan.columns()[1];
    assert_eq!(column.path(), &["elevation"]);
    let range = column.range();
    let values = column
        .decode(range.slice(&bytes).unwrap())
        .unwrap()
        .into_flat_i64()
        .unwrap();
    assert_eq!(values, vec![Some(12), None, Some(19)]);

    assert!(matches!(
        file.project_row_group(0, &[&["typo"]]),
        Err(ParquetError::UnknownColumn { .. })
    ));
}

fn parquet_fixture(crs_json: Option<&str>) -> Vec<u8> {
    use mini_parquet::writer::{
        GeoParquetV11Spec, ParquetWriterOptions, WriteColumn, WriteColumnData, encode_wkb_point,
        write_geoparquet,
    };

    let cols = [
        WriteColumn::optional(
            "elevation",
            WriteColumnData::Int32(vec![Some(12), None, Some(19)]),
        ),
        WriteColumn::required(
            "geometry",
            WriteColumnData::Binary(vec![Some(encode_wkb_point(1., 2.)); 3]),
        ),
    ];
    let geo = GeoParquetV11Spec {
        geometry_types: vec!["Point".into()],
        bbox_column: None,
        crs: crs_json.map(|json| json.parse().unwrap()),
        ..GeoParquetV11Spec::default()
    };
    write_geoparquet(&cols, &geo, ParquetWriterOptions::default()).unwrap()
}

#[test]
fn scalar_decode_rejects_a_repeated_leaf() {
    use mini_parquet::{FooterParse, decode_row_group_leaves_from_slice, parse_footer_from_tail};

    let bytes = include_bytes!("fixtures/repeated_projection.parquet");
    let FooterParse::Complete(meta) = parse_footer_from_tail(bytes, bytes.len() as u64).unwrap()
    else {
        panic!("fixture contains a complete footer");
    };
    let scalar = meta.leaf_by_path(&["scalar"]).unwrap().leaf_index;
    let repeated = meta
        .leaf_by_path(&["values", "list", "element"])
        .unwrap()
        .leaf_index;
    let mut columns =
        decode_row_group_leaves_from_slice(&meta, 0, bytes, &[scalar, repeated]).unwrap();
    assert_eq!(
        columns.remove(&scalar).unwrap().into_flat_i64().unwrap(),
        [Some(12), None, None, Some(19)]
    );
    let list_leaf = columns.remove(&repeated).unwrap();
    assert_eq!(list_leaf.rep_levels, [0, 1, 0, 0, 0]);
    assert!(
        list_leaf.into_flat_i64().is_err(),
        "a scalar result must have one entry per row"
    );
}

#[test]
fn named_column_projection_preserves_nested_path_and_rejects_repeated_scalar_decode() {
    let bytes = include_bytes!("fixtures/repeated_projection.parquet");
    let file = ParquetFile::from_slice(bytes).unwrap();
    assert_eq!(file.file_len(), bytes.len() as u64);
    assert_eq!(file.num_rows(), 4);
    assert_eq!(file.num_row_groups(), 1);

    let plan = file
        .project_row_group(0, &[&["values", "list", "element"], &["scalar"]])
        .unwrap();
    assert_eq!(plan.row_group(), 0);
    assert_eq!(plan.num_rows(), 4);
    assert_eq!(plan.columns().len(), 2);

    // Caller order preserved: repeated nested leaf first, scalar second
    let list_col = &plan.columns()[0];
    assert_eq!(list_col.path(), &["values", "list", "element"]);
    assert!(list_col.is_repeated());
    assert_eq!(list_col.max_rep_level(), 1);
    assert_eq!(list_col.max_def_level(), 3);

    let scalar_col = &plan.columns()[1];
    assert_eq!(scalar_col.path(), &["scalar"]);
    assert!(!scalar_col.is_repeated());
    assert_eq!(scalar_col.max_rep_level(), 0);

    // Scalar control returns exactly one slot per row
    let scalar_vals = scalar_col
        .decode(scalar_col.range().slice(bytes).unwrap())
        .unwrap()
        .into_flat_i64()
        .unwrap();
    assert_eq!(scalar_vals, vec![Some(12), None, None, Some(19)]);

    // Nested decode preserves def/rep levels to distinguish null list, empty list, populated list
    let list_decoded = list_col
        .decode(list_col.range().slice(bytes).unwrap())
        .unwrap();
    assert!(list_decoded.is_repeated());
    assert_eq!(list_decoded.max_rep_level, 1);
    assert_eq!(list_decoded.max_def_level, 3);
    assert_eq!(list_decoded.rep_levels, [0, 1, 0, 0, 0]);
    // row 0: [12, 13] -> def 3, 3; row 1: null list -> def 0; row 2: [] -> def 1; row 3: [19] -> def 3
    assert_eq!(list_decoded.def_levels, [3, 3, 0, 1, 3]);
    assert!(matches!(
        list_decoded.values,
        TypedValues::Int32(ref v) if v == &[12, 13, 19]
    ));
    assert!(list_decoded.into_flat_i64().is_err());
}

#[test]
fn scalar_conversions_reject_repeated_schema_even_when_all_observed_rep_levels_are_zero() {
    // Schema max_rep_level = 1, but every observed rep_level is 0 (e.g. single-element / empty / null lists).
    let rep_levels = vec![0, 0, 0, 0];
    let def_levels = vec![3, 0, 1, 3];

    let int_col = DecodedColumn {
        max_def_level: 3,
        max_rep_level: 1,
        def_levels: def_levels.clone(),
        rep_levels: rep_levels.clone(),
        values: TypedValues::Int32(vec![12, 19]),
    };
    assert!(int_col.is_repeated());
    assert!(int_col.into_flat_i64().is_err());

    let float_col = DecodedColumn {
        max_def_level: 3,
        max_rep_level: 1,
        def_levels: def_levels.clone(),
        rep_levels: rep_levels.clone(),
        values: TypedValues::Double(vec![1.5, 2.5]),
    };
    assert!(float_col.into_flat_f64().is_err());

    let bool_col = DecodedColumn {
        max_def_level: 3,
        max_rep_level: 1,
        def_levels: def_levels.clone(),
        rep_levels: rep_levels.clone(),
        values: TypedValues::Boolean(vec![true, false]),
    };
    assert!(bool_col.into_flat_bool().is_err());

    let str_col = DecodedColumn {
        max_def_level: 3,
        max_rep_level: 1,
        def_levels: def_levels.clone(),
        rep_levels: rep_levels.clone(),
        values: TypedValues::ByteArray(vec![b"a".to_vec(), b"b".to_vec()]),
    };
    assert!(str_col.clone().into_flat_strings().is_err());
    assert!(str_col.take_flat_bytes().is_err());
}

#[test]
fn ranged_footer_open_binds_authoritative_file_len_and_projects_ranges() {
    let bytes = parquet_fixture(None);
    let bytes_ref = bytes.as_slice();
    let file_len = bytes.len() as u64;

    // Tiny 16-byte tail forces NeedBytes -> ranged fetch via checked ByteRange
    let tail = &bytes[bytes.len() - 16..];
    let mut fetched_range: Option<ByteRange> = None;
    let file = block_on(ParquetFile::open_with_fetch(
        tail,
        file_len,
        |range| {
            fetched_range = Some(range);
            async move {
                let slice = range
                    .slice(bytes_ref)
                    .ok_or_else(|| ParquetError::Format("range out of bounds".into()))?;
                Ok::<Vec<u8>, ParquetError>(slice.to_vec())
            }
        },
        |e| e,
    ))
    .unwrap();

    assert!(fetched_range.is_some());
    assert_eq!(file.file_len(), file_len);

    let plan = file.project_row_group(0, &[&["elevation"]]).unwrap();
    let col = plan.column(&["elevation"]).unwrap();
    let values = col
        .decode(col.range().slice(&bytes).unwrap())
        .unwrap()
        .into_flat_i64()
        .unwrap();
    assert_eq!(values, vec![Some(12), None, Some(19)]);

    // If a file is bound to a smaller authoritative file_len than a chunk's end offset,
    // project_row_group must reject the out-of-bounds range rather than clamping it.
    let truncated_file = ParquetFile::from_metadata(file.into_metadata(), 16).unwrap();
    assert!(matches!(
        truncated_file.project_row_group(0, &[&["elevation"]]),
        Err(ParquetError::Format(_))
    ));
}

#[test]
fn parquet_file_error_cases() {
    assert!(matches!(
        ParquetFile::from_slice(b"short"),
        Err(ParquetError::Format(_))
    ));
    assert!(matches!(
        ParquetFile::from_slice(b"NOPE00000000PAR1"),
        Err(ParquetError::Format(_))
    ));

    let bytes = parquet_fixture(None);
    let file = ParquetFile::from_slice(&bytes).unwrap();
    assert!(matches!(
        file.project_row_group(1, &[&["elevation"]]),
        Err(ParquetError::Format(_))
    ));
    assert!(matches!(
        file.project_row_group(0, &[&["elevation"], &["missing", "leaf"]]),
        Err(ParquetError::UnknownColumn { path }) if path == vec!["missing", "leaf"]
    ));
}

fn block_on<F: std::future::Future>(fut: F) -> F::Output {
    use std::pin::pin;
    use std::task::{Context, Poll, Waker};

    let waker = Waker::noop();
    let mut cx = Context::from_waker(waker);
    let mut fut = pin!(fut);
    match fut.as_mut().poll(&mut cx) {
        Poll::Ready(out) => out,
        Poll::Pending => panic!("in-memory future unexpectedly yielded Pending"),
    }
}
