//! Bidirectional differential fuzzer between Apache `parquet-rs` (`parquet` crate) and
//! `mini-parquet`:
//!
//! - Direction A (`parquet-rs` writer -> `mini-parquet` reader): writes multi-column,
//!   multi-page Parquet files using Apache `parquet::file::writer::SerializedFileWriter` across
//!   `PARQUET_1_0` and `PARQUET_2_0` (`DataPageV2`), all 6 codecs, dictionary encoding +
//!   forced dict-to-plain fallback, `PLAIN`, `DELTA_BINARY_PACKED`, `DELTA_LENGTH_BYTE_ARRAY`,
//!   `DELTA_BYTE_ARRAY`, `BYTE_STREAM_SPLIT`, optional nulls, and nested `LIST` (`repeated`),
//!   then reads with `mini-parquet` and asserts 100% bit-exact agreement.
//! - Direction B (`mini-parquet` writer -> `parquet-rs` reader): writes multi-column,
//!   multi-row-group Parquet files with `mini_parquet::writer::write_parquet`, then reads them
//!   with Apache `parquet::file::reader::SerializedFileReader` and asserts 100% bit-exact
//!   agreement.
#![no_main]

use std::sync::Arc;

use arbitrary::Arbitrary;
use bytes::Bytes;
use libfuzzer_sys::fuzz_target;
use mini_parquet::writer::{Column, WriterOptions, write_parquet};
use mini_parquet::{CompressionCodec, DecodeOptions, ParquetFile, TypedValues};
use mini_parquet_fuzz::assert_decoded_invariants;
use parquet::basic::{Compression, Encoding as PqEncoding};
use parquet::column::writer::ColumnWriter;
use parquet::data_type::ByteArray as PqByteArray;
use parquet::file::properties::{WriterProperties, WriterVersion};
use parquet::file::reader::{FileReader, SerializedFileReader};
use parquet::file::writer::SerializedFileWriter;
use parquet::record::Field;
use parquet::schema::parser::parse_message_type;

#[derive(Arbitrary, Debug, Clone, Copy)]
enum CodecChoice {
    Uncompressed,
    Snappy,
    Gzip,
    Zstd,
    Brotli,
    Lz4Raw,
}

impl CodecChoice {
    fn to_pq(self) -> Compression {
        match self {
            Self::Uncompressed => Compression::UNCOMPRESSED,
            Self::Snappy => Compression::SNAPPY,
            Self::Gzip => Compression::GZIP(Default::default()),
            Self::Zstd => Compression::ZSTD(Default::default()),
            Self::Brotli => Compression::BROTLI(Default::default()),
            Self::Lz4Raw => Compression::LZ4_RAW,
        }
    }

    fn to_mini(self) -> CompressionCodec {
        match self {
            Self::Uncompressed => CompressionCodec::Uncompressed,
            Self::Snappy => CompressionCodec::Snappy,
            Self::Gzip => CompressionCodec::Gzip,
            Self::Zstd => CompressionCodec::Zstd,
            Self::Brotli => CompressionCodec::Brotli,
            Self::Lz4Raw => CompressionCodec::Lz4Raw,
        }
    }
}

#[derive(Arbitrary, Debug)]
struct DiffInput {
    direction_b: bool,
    codec: CodecChoice,
    v2: bool,
    dict_enabled: bool,
    small_pages: bool,
    enc_sel: u8,
    rg_size: u8,
    i32s: Vec<i32>,
    opt_i64s: Vec<Option<i64>>,
    opt_f64s: Vec<Option<f64>>,
    opt_bools: Vec<Option<bool>>,
    opt_strs: Vec<Option<Vec<u8>>>,
    lists: Vec<Option<Vec<Option<i32>>>>,
}

fn run_direction_a(inp: &DiffInput) {
    let n = inp.i32s.len().clamp(1, 128);
    let schema_str = "
        message root {
            REQUIRED INT32 req_i32;
            OPTIONAL INT64 opt_i64;
            OPTIONAL DOUBLE opt_f64;
            OPTIONAL BOOLEAN opt_bool;
            OPTIONAL BYTE_ARRAY opt_bin;
            OPTIONAL GROUP list_i32 (LIST) {
                REPEATED GROUP list {
                    OPTIONAL INT32 element;
                }
            }
        }
    ";
    let schema = Arc::new(parse_message_type(schema_str).unwrap());

    let mut props = WriterProperties::builder()
        .set_writer_version(if inp.v2 {
            WriterVersion::PARQUET_2_0
        } else {
            WriterVersion::PARQUET_1_0
        })
        .set_compression(inp.codec.to_pq())
        .set_dictionary_enabled(inp.dict_enabled);

    if inp.small_pages {
        props = props
            .set_data_page_size_limit(64)
            .set_dictionary_page_size_limit(64)
            .set_write_batch_size(16);
    }

    if !inp.dict_enabled {
        match inp.enc_sel % 5 {
            0 => {} // PLAIN
            1 => {
                props = props
                    .set_column_encoding("req_i32".into(), PqEncoding::DELTA_BINARY_PACKED)
                    .set_column_encoding("opt_i64".into(), PqEncoding::DELTA_BINARY_PACKED);
            }
            2 => {
                props = props
                    .set_column_encoding("opt_bin".into(), PqEncoding::DELTA_LENGTH_BYTE_ARRAY);
            }
            3 => {
                props = props.set_column_encoding("opt_bin".into(), PqEncoding::DELTA_BYTE_ARRAY);
            }
            _ => {
                props = props
                    .set_column_encoding("req_i32".into(), PqEncoding::BYTE_STREAM_SPLIT)
                    .set_column_encoding("opt_i64".into(), PqEncoding::BYTE_STREAM_SPLIT)
                    .set_column_encoding("opt_f64".into(), PqEncoding::BYTE_STREAM_SPLIT);
            }
        }
    }

    let props = Arc::new(props.build());
    let mut buf = Vec::new();
    let mut writer = SerializedFileWriter::new(&mut buf, schema, props).unwrap();

    // Prepare exact ground-truth columns of length `n`.
    let req_i32: Vec<i32> = (0..n).map(|i| inp.i32s[i % inp.i32s.len()]).collect();
    let opt_i64: Vec<Option<i64>> = (0..n)
        .map(|i| inp.opt_i64s.get(i).copied().flatten())
        .collect();
    let opt_f64: Vec<Option<f64>> = (0..n)
        .map(|i| {
            inp.opt_f64s
                .get(i)
                .copied()
                .flatten()
                .map(|v| if v.is_nan() { 0.0 } else { v })
        })
        .collect();
    let opt_bool: Vec<Option<bool>> = (0..n)
        .map(|i| inp.opt_bools.get(i).copied().flatten())
        .collect();
    let opt_bin: Vec<Option<Vec<u8>>> = (0..n)
        .map(|i| {
            inp.opt_strs
                .get(i)
                .and_then(|o| o.as_ref())
                .map(|v| v[..v.len().min(32)].to_vec())
        })
        .collect();
    let lists: Vec<Option<Vec<Option<i32>>>> = (0..n)
        .map(|i| {
            inp.lists
                .get(i)
                .and_then(|o| o.as_ref())
                .map(|v| v[..v.len().min(8)].to_vec())
        })
        .collect();

    {
        let mut rg = writer.next_row_group().unwrap();

        // 0: req_i32
        {
            let mut cw = rg.next_column().unwrap().unwrap();
            if let ColumnWriter::Int32ColumnWriter(w) = cw.untyped() {
                w.write_batch(&req_i32, None, None).unwrap();
            }
            cw.close().unwrap();
        }
        // 1: opt_i64
        {
            let mut cw = rg.next_column().unwrap().unwrap();
            if let ColumnWriter::Int64ColumnWriter(w) = cw.untyped() {
                let defs: Vec<i16> = opt_i64.iter().map(|o| i16::from(o.is_some())).collect();
                let vals: Vec<i64> = opt_i64.iter().flatten().copied().collect();
                w.write_batch(&vals, Some(&defs), None).unwrap();
            }
            cw.close().unwrap();
        }
        // 2: opt_f64
        {
            let mut cw = rg.next_column().unwrap().unwrap();
            if let ColumnWriter::DoubleColumnWriter(w) = cw.untyped() {
                let defs: Vec<i16> = opt_f64.iter().map(|o| i16::from(o.is_some())).collect();
                let vals: Vec<f64> = opt_f64.iter().flatten().copied().collect();
                w.write_batch(&vals, Some(&defs), None).unwrap();
            }
            cw.close().unwrap();
        }
        // 3: opt_bool
        {
            let mut cw = rg.next_column().unwrap().unwrap();
            if let ColumnWriter::BoolColumnWriter(w) = cw.untyped() {
                let defs: Vec<i16> = opt_bool.iter().map(|o| i16::from(o.is_some())).collect();
                let vals: Vec<bool> = opt_bool.iter().flatten().copied().collect();
                w.write_batch(&vals, Some(&defs), None).unwrap();
            }
            cw.close().unwrap();
        }
        // 4: opt_bin
        {
            let mut cw = rg.next_column().unwrap().unwrap();
            if let ColumnWriter::ByteArrayColumnWriter(w) = cw.untyped() {
                let defs: Vec<i16> = opt_bin.iter().map(|o| i16::from(o.is_some())).collect();
                let vals: Vec<PqByteArray> = opt_bin
                    .iter()
                    .flatten()
                    .map(|v| PqByteArray::from(v.clone()))
                    .collect();
                w.write_batch(&vals, Some(&defs), None).unwrap();
            }
            cw.close().unwrap();
        }
        // 5: list_i32 (max_def = 3, max_rep = 1)
        {
            let mut cw = rg.next_column().unwrap().unwrap();
            if let ColumnWriter::Int32ColumnWriter(w) = cw.untyped() {
                let mut defs = Vec::new();
                let mut reps = Vec::new();
                let mut vals = Vec::new();
                for row in &lists {
                    match row {
                        None => {
                            reps.push(0);
                            defs.push(0);
                        }
                        Some(items) if items.is_empty() => {
                            reps.push(0);
                            defs.push(1);
                        }
                        Some(items) => {
                            for (j, item) in items.iter().enumerate() {
                                reps.push(if j == 0 { 0 } else { 1 });
                                match item {
                                    None => defs.push(2),
                                    Some(v) => {
                                        defs.push(3);
                                        vals.push(*v);
                                    }
                                }
                            }
                        }
                    }
                }
                w.write_batch(&vals, Some(&defs), Some(&reps)).unwrap();
            }
            cw.close().unwrap();
        }
        rg.close().unwrap();
    }
    writer.close().unwrap();

    // Decode with mini-parquet and verify bit-exact match on every single column!
    let pf = ParquetFile::from_slice(&buf).expect("mini-parquet must open parquet-rs file");
    assert_eq!(pf.num_rows(), n as u64);
    let mut rg = pf
        .decode_slice(0, &[0, 1, 2, 3, 4, 5], &buf, &DecodeOptions::default())
        .expect("mini-parquet must decode parquet-rs file");

    for leaf_idx in 0..6 {
        let col = rg.take_required(leaf_idx).unwrap();
        assert_decoded_invariants(&pf.metadata().leaves()[leaf_idx], &col, n as u64);
        match leaf_idx {
            0 => assert_eq!(
                col.into_flat_i32().unwrap(),
                req_i32.iter().copied().map(Some).collect::<Vec<_>>()
            ),
            1 => assert_eq!(col.into_flat_i64().unwrap(), opt_i64),
            2 => {
                let got = col.into_flat_f64().unwrap();
                assert_eq!(got.len(), opt_f64.len());
                for (a, b) in got.iter().zip(&opt_f64) {
                    assert_eq!(a.map(f64::to_bits), b.map(f64::to_bits));
                }
            }
            3 => assert_eq!(col.into_flat_bool().unwrap(), opt_bool),
            4 => {
                let got: Vec<Option<Vec<u8>>> = col
                    .iter_flat_bytes()
                    .unwrap()
                    .map(|o| o.map(|s| s.to_vec()))
                    .collect();
                assert_eq!(got, opt_bin);
            }
            5 => {
                // Reconstruct nested lists from mini-parquet's rep/def/values and compare!
                let reps = col.levels().rep_levels().unwrap();
                let defs = col.levels().def_levels().unwrap();
                let TypedValues::Int32(vals) = col.values() else {
                    panic!("expected Int32");
                };
                let mut got_lists: Vec<Option<Vec<Option<i32>>>> = Vec::new();
                let mut vi = 0usize;
                for (&r, &d) in reps.iter().zip(defs.iter()) {
                    if r == 0 {
                        match d {
                            0 => got_lists.push(None),
                            1 => got_lists.push(Some(Vec::new())),
                            2 => got_lists.push(Some(vec![None])),
                            3 => {
                                got_lists.push(Some(vec![Some(vals[vi])]));
                                vi += 1;
                            }
                            _ => panic!("bad def {d}"),
                        }
                    } else {
                        let cur = got_lists.last_mut().unwrap().as_mut().unwrap();
                        if d == 2 {
                            cur.push(None);
                        } else {
                            cur.push(Some(vals[vi]));
                            vi += 1;
                        }
                    }
                }
                assert_eq!(vi, vals.len());
                assert_eq!(got_lists, lists);
            }
            _ => unreachable!(),
        }
    }
}

fn run_direction_b(inp: &DiffInput) {
    let n = inp.i32s.len().clamp(1, 128);
    let req_i32: Vec<i32> = (0..n).map(|i| inp.i32s[i % inp.i32s.len()]).collect();
    let opt_i64: Vec<Option<i64>> = (0..n)
        .map(|i| inp.opt_i64s.get(i).copied().flatten())
        .collect();
    let opt_f64: Vec<Option<f64>> = (0..n)
        .map(|i| {
            inp.opt_f64s
                .get(i)
                .copied()
                .flatten()
                .map(|v| if v.is_nan() { 0.0 } else { v })
        })
        .collect();
    let opt_bool: Vec<Option<bool>> = (0..n)
        .map(|i| inp.opt_bools.get(i).copied().flatten())
        .collect();
    let opt_bin: Vec<Option<Vec<u8>>> = (0..n)
        .map(|i| {
            inp.opt_strs
                .get(i)
                .and_then(|o| o.as_ref())
                .map(|v| v[..v.len().min(32)].to_vec())
        })
        .collect();

    let cols = [
        Column::int32("req_i32", req_i32.clone()),
        Column::opt_int64("opt_i64", opt_i64.clone()),
        Column::opt_double("opt_f64", opt_f64.clone()),
        Column::opt_bool("opt_bool", opt_bool.clone()),
        Column::opt_binary("opt_bin", opt_bin.clone()),
    ];
    let opts = WriterOptions::default()
        .with_compression(inp.codec.to_mini())
        .with_row_group_size(usize::from(inp.rg_size % 16) + 1);
    let bytes = write_parquet(&cols, &opts).expect("mini-parquet write_parquet must succeed");

    // Read back with Apache parquet-rs and verify every single cell!
    let reader = SerializedFileReader::new(Bytes::from(bytes))
        .expect("Apache parquet-rs must open mini-parquet file");
    let rows: Vec<_> = reader
        .get_row_iter(None)
        .unwrap()
        .map(|r| r.expect("Apache parquet-rs must decode mini-parquet row"))
        .collect();
    assert_eq!(rows.len(), n);
    for (i, row) in rows.iter().enumerate() {
        let fields: Vec<&Field> = row.get_column_iter().map(|(_, f)| f).collect();
        assert_eq!(fields[0], &Field::Int(req_i32[i]));
        match opt_i64[i] {
            None => assert_eq!(fields[1], &Field::Null),
            Some(v) => assert_eq!(fields[1], &Field::Long(v)),
        }
        match opt_f64[i] {
            None => assert_eq!(fields[2], &Field::Null),
            Some(v) => match fields[2] {
                Field::Double(got) => assert_eq!(got.to_bits(), v.to_bits()),
                other => panic!("expected Double, got {other:?}"),
            },
        }
        match opt_bool[i] {
            None => assert_eq!(fields[3], &Field::Null),
            Some(v) => assert_eq!(fields[3], &Field::Bool(v)),
        }
        match &opt_bin[i] {
            None => assert_eq!(fields[4], &Field::Null),
            Some(v) => match fields[4] {
                Field::Bytes(b) => assert_eq!(b.data(), v.as_slice()),
                other => panic!("expected Bytes, got {other:?}"),
            },
        }
    }
}

fuzz_target!(|inp: DiffInput| {
    if inp.i32s.is_empty() {
        return;
    }
    if inp.direction_b {
        run_direction_b(&inp);
    } else {
        run_direction_a(&inp);
    }
});
