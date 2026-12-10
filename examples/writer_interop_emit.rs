//! Emit Parquet/GeoParquet files written by mini-parquet plus a `manifest.json` of the exact
//! expected contents, for `tests/oracle/writer_interop_oracle.py` (PyArrow and DuckDB read
//! every file back independently). Usage: `writer_interop_emit <output-dir>`.

use std::env;
use std::fs;
use std::num::NonZeroUsize;
use std::path::Path;

use mini_parquet::CompressionCodec;
use mini_parquet::writer::{
    Column, ColumnData, GeoParquetV11Spec, GeoParquetWriteMode, Values, WriterOptions,
    encode_wkb_bbox_polygon, write_geoparquet, write_parquet,
};
use serde_json::{Value, json};

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn opt<T, F: Fn(&T) -> Value>(v: &[Option<T>], f: F) -> Value {
    Value::Array(
        v.iter()
            .map(|x| x.as_ref().map_or(Value::Null, &f))
            .collect(),
    )
}

/// Expected values per column; floats are stored as raw bits so signed zeros and NaN are exact.
fn expected(col: &Column) -> Value {
    fn values<T: Clone>(v: &Values<T>) -> Vec<Option<T>> {
        match v {
            Values::Required(r) => r.iter().cloned().map(Some).collect(),
            Values::Optional(o) => o.clone(),
        }
    }
    let (kind, data) = match col.data() {
        ColumnData::Bool(v) => ("bool", opt(&values(v), |x| json!(x))),
        ColumnData::Int32(v) => ("int32", opt(&values(v), |x| json!(x))),
        ColumnData::Int64(v) => ("int64", opt(&values(v), |x| json!(x))),
        ColumnData::Float(v) => ("float", opt(&values(v), |x| json!(x.to_bits()))),
        ColumnData::Double(v) => ("double", opt(&values(v), |x| json!(x.to_bits()))),
        ColumnData::Utf8(v) => ("utf8", opt(&values(v), |x| json!(x))),
        ColumnData::Binary(v) => ("binary", opt(&values(v), |x| json!(hex(x)))),
        ColumnData::Bbox(v) => (
            "bbox",
            Value::Array(
                v.iter()
                    .map(|b| json!(b.iter().map(|x| x.to_bits()).collect::<Vec<_>>()))
                    .collect(),
            ),
        ),
        _ => unreachable!("unsupported column"),
    };
    json!({ "name": col.name(), "kind": kind, "values": data })
}

fn typed_columns() -> Vec<Column> {
    let boxes = vec![
        [0.0, 0.0, 1.0, 1.0],
        [-0.0, -2.5, 3.25, 4.0],
        [-180.0, -90.0, 180.0, 90.0],
        [1e-300, -1e300, 1e300, 2e-300],
        [5.0, 5.0, 5.0, 5.0],
        [-1.0, -1.0, 0.0, 0.0],
        [7.5, 8.5, 9.5, 10.5],
    ];
    vec![
        Column::new(
            "id",
            ColumnData::Int32(Values::Required(vec![i32::MIN, -1, 0, 1, i32::MAX, 42, 7])),
        ),
        Column::new(
            "flag",
            ColumnData::Bool(Values::Optional(vec![
                Some(true),
                None,
                Some(false),
                Some(true),
                None,
                Some(false),
                Some(true),
            ])),
        ),
        Column::new(
            "flag_req",
            ColumnData::Bool(Values::Required(vec![
                true, false, true, true, false, false, true,
            ])),
        ),
        Column::new(
            "big",
            ColumnData::Int64(Values::Optional(vec![
                Some(i64::MIN),
                None,
                Some(-1),
                Some(0),
                Some(i64::MAX),
                None,
                Some(1 << 40),
            ])),
        ),
        Column::new(
            "f32",
            ColumnData::Float(Values::Optional(vec![
                Some(-0.0),
                Some(0.0),
                None,
                Some(1.5),
                Some(f32::MIN_POSITIVE),
                Some(f32::NAN),
                Some(f32::NEG_INFINITY),
            ])),
        ),
        Column::new(
            "f64",
            ColumnData::Double(Values::Optional(vec![
                Some(0.0),
                Some(-0.0),
                Some(f64::MAX),
                None,
                Some(-1e-310),
                Some(f64::INFINITY),
                Some(f64::NAN),
            ])),
        ),
        Column::new(
            "f64_req",
            ColumnData::Double(Values::Required(vec![
                -0.0, 0.0, 1.0, -1.0, 0.1, 1e100, -1e-100,
            ])),
        ),
        Column::new(
            "text",
            ColumnData::Utf8(Values::Optional(vec![
                Some("alpha".into()),
                Some(String::new()),
                None,
                Some("δelta ✓".into()),
                Some("a\u{0}b".into()),
                None,
                Some("x".repeat(300)),
            ])),
        ),
        Column::new(
            "blob",
            ColumnData::Binary(Values::Optional(vec![
                Some(vec![]),
                Some(vec![0, 255, 1]),
                None,
                Some((0..=255).collect()),
                None,
                Some(vec![0; 5]),
                Some(vec![9]),
            ])),
        ),
        Column::new("bbox", ColumnData::Bbox(boxes)),
    ]
}

fn geo_columns() -> (Vec<Column>, Vec<[f64; 4]>) {
    let boxes = vec![
        [-122.5, 37.7, -122.4, 37.8],
        [-122.4, 37.7, -122.3, 37.8],
        [10.0, 20.0, 11.0, 21.0],
        [-0.5, -0.5, 0.5, 0.5],
        [100.0, -45.0, 101.5, -44.0],
    ];
    let wkbs: Vec<Vec<u8>> = boxes.iter().map(|&b| encode_wkb_bbox_polygon(b)).collect();
    (
        vec![
            Column::new(
                "id",
                ColumnData::Int64(Values::Required(vec![1, 2, 3, 4, 5])),
            ),
            Column::new("geometry", ColumnData::Binary(Values::Required(wkbs))),
        ],
        boxes,
    )
}

fn write(dir: &Path, name: &str, bytes: &[u8]) {
    fs::write(dir.join(name), bytes).expect("write parquet file");
}

fn main() {
    let dir = env::args()
        .nth(1)
        .expect("usage: writer_interop_emit <output-dir>");
    let dir = Path::new(&dir);
    fs::create_dir_all(dir).expect("create output dir");
    let mut files = Vec::new();

    let codecs = [
        (
            "uncompressed",
            CompressionCodec::Uncompressed,
            "UNCOMPRESSED",
        ),
        ("snappy", CompressionCodec::Snappy, "SNAPPY"),
        ("gzip", CompressionCodec::Gzip, "GZIP"),
        ("zstd", CompressionCodec::Zstd, "ZSTD"),
        ("brotli", CompressionCodec::Brotli, "BROTLI"),
        ("lz4_raw", CompressionCodec::Lz4Raw, "LZ4_RAW"),
    ];
    let typed = typed_columns();
    for (tag, codec, parquet_name) in codecs {
        // Row group size 3 over 7 rows: three row groups (3, 3, 1).
        let opts = WriterOptions::default()
            .with_compression(codec)
            .with_row_group_size(NonZeroUsize::new(3).unwrap());
        let name = format!("types_{tag}.parquet");
        write(
            dir,
            &name,
            &write_parquet(&typed, &opts).expect("write typed"),
        );
        files.push(json!({
            "file": name, "kind": "plain", "rows": 7, "row_groups": 3,
            "codec": parquet_name, "columns": typed.iter().map(expected).collect::<Vec<_>>(),
        }));
    }

    // Single row group: signed-zero statistics.
    let zeros = [
        Column::new("pos_f32", ColumnData::Float(Values::Required(vec![0.0]))),
        Column::new("neg_f32", ColumnData::Float(Values::Required(vec![-0.0]))),
        Column::new(
            "neg_to_one_f32",
            ColumnData::Float(Values::Required(vec![-0.0, 1.0])),
        ),
        Column::new(
            "minus_one_to_neg_f32",
            ColumnData::Float(Values::Required(vec![-1.0, -0.0])),
        ),
        Column::new("pos_f64", ColumnData::Double(Values::Required(vec![0.0]))),
        Column::new("neg_f64", ColumnData::Double(Values::Required(vec![-0.0]))),
        Column::new(
            "neg_to_one_f64",
            ColumnData::Double(Values::Required(vec![-0.0, 1.0])),
        ),
        Column::new(
            "minus_one_to_neg_f64",
            ColumnData::Double(Values::Required(vec![-1.0, -0.0])),
        ),
    ];
    // Statistics are per column chunk, so every column has its own length-compatible rows.
    let rows = 2;
    let pad = |c: &Column| match c.data() {
        ColumnData::Float(Values::Required(v)) if v.len() < rows => Column::new(
            c.name(),
            ColumnData::Float(Values::Required(vec![v[0]; rows])),
        ),
        ColumnData::Double(Values::Required(v)) if v.len() < rows => Column::new(
            c.name(),
            ColumnData::Double(Values::Required(vec![v[0]; rows])),
        ),
        _ => c.clone(),
    };
    let zeros: Vec<Column> = zeros.iter().map(pad).collect();
    let opts = WriterOptions::default().with_compression(CompressionCodec::Uncompressed);
    write(
        dir,
        "signed_zero.parquet",
        &write_parquet(&zeros, &opts).expect("write zeros"),
    );
    files.push(json!({
        "file": "signed_zero.parquet", "kind": "plain", "rows": rows, "row_groups": 1,
        "codec": "UNCOMPRESSED", "columns": zeros.iter().map(expected).collect::<Vec<_>>(),
    }));

    let modes = [
        ("v1_1", GeoParquetWriteMode::V1_1),
        ("native2_0", GeoParquetWriteMode::Native2_0),
        ("dual", GeoParquetWriteMode::Dual1_1And2_0),
    ];
    for (tag, mode) in modes {
        let (cols, boxes) = geo_columns();
        let geo = GeoParquetV11Spec {
            mode,
            ..Default::default()
        };
        let opts = WriterOptions::default()
            .with_compression(CompressionCodec::Zstd)
            .with_row_group_size(NonZeroUsize::new(2).unwrap());
        let name = format!("geo_{tag}.parquet");
        write(
            dir,
            &name,
            &write_geoparquet(&cols, &geo, opts).expect("write geo"),
        );
        let mut expected_cols: Vec<Value> = cols.iter().map(expected).collect();
        expected_cols.push(expected(&Column::new(
            "bbox",
            ColumnData::Bbox(boxes.clone()),
        )));
        let all = boxes
            .iter()
            .fold([f64::MAX, f64::MAX, f64::MIN, f64::MIN], |a, b| {
                [
                    a[0].min(b[0]),
                    a[1].min(b[1]),
                    a[2].max(b[2]),
                    a[3].max(b[3]),
                ]
            });
        files.push(json!({
            "file": name, "kind": "geo", "mode": tag, "rows": 5, "row_groups": 3,
            "codec": "ZSTD", "columns": expected_cols, "bounds": all,
            "geo_json": tag != "native2_0",
            "native": tag != "v1_1",
        }));
    }

    let manifest = json!({ "files": files });
    fs::write(dir.join("manifest.json"), manifest.to_string()).expect("write manifest");
}
