# `mini-parquet`

**A small, pure-Rust, sans-IO ranged Apache Parquet reader (and minimal writer) with no `arrow`, `parquet`, or `thrift` dependency tree.** Extracted from [cogzilla](https://github.com/moradology/cogzilla).

Not yet published to crates.io; API may change before a first release.

## Why it exists

In STAC-GeoParquet catalogs, Kerchunk reference stores, and browser/WASM viewers, you rarely want to materialize Arrow `RecordBatch`es—you want a 1-RTT tail read, row-group bbox pruning, and 3–4 small columns decoded straight into Rust values without pulling in 150+ crates or a multi-megabyte `.wasm` bundle.

The crate does no I/O: you pass byte slices or a fetch closure and it tells you which byte ranges to read. `#![forbid(unsafe_code)]`, builds for `wasm32-unknown-unknown` with and without default features.

## Example

```rust
use mini_parquet::writer::{ParquetWriterOptions, WriteColumn, WriteColumnData, write_parquet};
use mini_parquet::{ParquetFile, TypedValues};

let cols = [WriteColumn::required(
    "id",
    WriteColumnData::Int64(vec![Some(1), Some(2)]),
)];
let bytes = write_parquet(&cols, &ParquetWriterOptions::default())?;

let file = ParquetFile::from_slice(&bytes)?;
let proj = file.project_row_group(0, &[&["id"]])?;
let id_col = proj.column(&["id"]).expect("projected id column");
let range = id_col.range();
let decoded = id_col.decode(range.slice(&bytes).unwrap())?;
assert!(matches!(decoded.values, TypedValues::Int64(ref v) if v == &[1, 2]));
# Ok::<(), mini_parquet::ParquetError>(())
```

## What this is not

**Not a replacement for `arrow-rs` / `parquet`.** If you need Arrow `RecordBatch`es, DataFusion/Polars/GeoArrow zero-copy interop, or guaranteed coverage of every Parquet file emitted by Spark/DuckDB/PyArrow, use the `parquet` crate.

| Area | Supported | Not supported |
| :--- | :--- | :--- |
| Page types | Data page v1, v2, dictionary page | Index pages, bloom filters, page indexes |
| Encodings | `PLAIN`, `PLAIN_DICTIONARY` / `RLE_DICTIONARY`, `RLE`, `DELTA_*` | `BYTE_STREAM_SPLIT`, other unlisted encodings |
| Physical types | `BOOLEAN`, `INT32`, `INT64`, `FLOAT`, `DOUBLE`, `BYTE_ARRAY`, `FIXED_LEN_BYTE_ARRAY` | `INT96` |
| Compression | `UNCOMPRESSED`, `SNAPPY`, `GZIP`, `ZSTD`, `BROTLI` (`brotli` feature, default) | `LZO`, `LZ4` |
| Nesting | Optional/required leaves, `STRUCT`, `MAP`, repeated leaves | Full Dremel record assembly into row objects |
| Encryption | — | Parquet modular encryption |

**Caveats:**
- The writer is minimal (meant for manifests and test fixtures). Its pure-Rust `ruzstd` encoder only writes `Uncompressed` or `Fastest` (~level 1) regardless of `zstd_level`; decompression handles all standard zstd frames.
- Cross-writer conformance testing against DuckDB, PyArrow, Polars, and GeoPandas is tracked in [#1](https://github.com/moradology/mini-parquet/issues/1).

## License

[MIT](LICENSE)
