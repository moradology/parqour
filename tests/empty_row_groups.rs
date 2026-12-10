//! Regression tests for PyArrow-generated empty row groups and zero-row-group files.

use mini_parquet::{
    ByteRange, DecodeOptions, ErrorKind, Open, ParquetError, ParquetFile, Unbounded, Unsupported,
};

// PyArrow 26.0.1, empty INT32 table, Snappy, data_page_version="2.0".
// Closing the writer without writing a table produces the zero-row-group control.
#[test]
fn pyarrow_empty_row_groups_from_slice_and_ranged_open() {
    let cases = &[
        (
            include_bytes!("fixtures/empty_dictionary.parquet").as_slice(),
            1,
            Some(4),
            15,
            14,
        ),
        (
            include_bytes!("fixtures/empty_plain.parquet").as_slice(),
            1,
            None,
            0,
            0,
        ),
        (
            include_bytes!("fixtures/zero_row_groups.parquet").as_slice(),
            0,
            None,
            0,
            0,
        ),
    ];
    for &(bytes, groups, dict, compressed, uncompressed) in cases {
        let Open::NeedFooter(req) =
            ParquetFile::open(&bytes[bytes.len() - 8..], bytes.len() as u64).unwrap()
        else {
            panic!("expected footer request")
        };
        let footer = req.range().slice(bytes).unwrap();
        for file in [
            ParquetFile::from_slice(bytes).unwrap(),
            req.finish(footer).unwrap(),
        ] {
            assert_eq!(file.num_rows(), 0);
            assert_eq!(file.num_row_groups(), groups);
            let id = file.leaf_index(&["id"]).unwrap();
            if groups == 0 {
                assert_eq!(
                    file.plan(0, &[id]).unwrap_err().kind(),
                    ErrorKind::InvalidInput
                );
                continue;
            }
            let cm = file.metadata().row_groups()[0].column(id).unwrap();
            assert_eq!(cm.num_values(), 0);
            assert_eq!(cm.data_page_offset(), 0);
            assert_eq!(cm.dictionary_page_offset(), dict);
            assert_eq!(cm.total_compressed_size(), compressed);
            assert_eq!(cm.total_uncompressed_size(), uncompressed);
            let admitted = file.plan(0, &[id]).unwrap().admit(&Unbounded).unwrap();
            let range = admitted.ranges().next().unwrap();
            assert_eq!(
                range,
                ByteRange::from_offset_len(dict.unwrap_or(0), compressed).unwrap()
            );
            let decoded =
                admitted.decode(&[range.slice(bytes).unwrap()], &DecodeOptions::default());
            if dict.is_some() && !cfg!(feature = "snappy") {
                assert!(matches!(
                    decoded,
                    Err(ParquetError::Unsupported(Unsupported::FeatureDisabled(
                        "snappy"
                    )))
                ));
                continue;
            }
            let mut rg = decoded.unwrap();
            assert_eq!(rg.num_rows(), 0);
            assert!(rg.take(id).unwrap().into_flat_i64().unwrap().is_empty());
        }
    }
}
