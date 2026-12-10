# `mini-parquet`

**A small, pure-Rust, sans-IO ranged Apache Parquet reader (and minimal writer) with no `arrow`, `parquet`, or `thrift` dependency tree.** Extracted from [cogzilla](https://github.com/moradology/cogzilla).

Not yet published to crates.io; API may change before a first release.

## Why it exists

In STAC-GeoParquet catalogs, Kerchunk reference stores, and browser/WASM viewers, you rarely want to materialize Arrow `RecordBatch`es—you want a 1-RTT tail read, row-group bbox pruning, and 3–4 small columns decoded straight into Rust values without pulling in 150+ crates or a multi-megabyte `.wasm` bundle.

The crate does no I/O: you pass byte slices or a fetch closure and it tells you which byte ranges to read. `#![forbid(unsafe_code)]`, builds for `wasm32-unknown-unknown` with and without default features.

## Example

Reading is one typestate chain: open the footer, **plan** a row group's leaf columns into checked byte ranges, **admit** the plan against a memory pool, then **decode** the fetched chunks.

```rust
use mini_parquet::writer::{Column, ColumnData, Values, WriterOptions, write_parquet};
use mini_parquet::{BoundedPool, DecodeOptions, Open, ParquetFile};

let cols = [Column::new("id", ColumnData::Int64(Values::Required(vec![1, 2])))];
let bytes = write_parquet(&cols, &WriterOptions::default())?;
let file_len = bytes.len() as u64;

// 1. Open from a suffix of the file; fetch the footer if the suffix was too short.
let tail = ParquetFile::tail_range(file_len, ParquetFile::TAIL_HINT);
let file = match ParquetFile::open(tail.slice(&bytes).unwrap(), file_len)? {
    Open::Ready(file) => file,
    Open::NeedFooter(req) => req.finish(req.range().slice(&bytes).unwrap())?,
};

// 2. Plan, 3. admit under a 64 MiB pool, 4. fetch the ranges and decode.
let id = file.leaf_index(&["id"])?;
let pool = BoundedPool::new(64 << 20);
let admitted = file.plan(0, &[id])?.admit(&pool)?;
let chunks: Vec<&[u8]> = admitted.ranges().map(|r| r.slice(&bytes).unwrap()).collect();
let mut row_group = admitted.decode(&chunks, &DecodeOptions::default())?;
assert_eq!(row_group.take(id).unwrap().into_flat_i64()?, [Some(1), Some(2)]);
# Ok::<(), mini_parquet::ParquetError>(())
```

Errors are a structured, `#[non_exhaustive]` `ParquetError`; match on `err.kind()` (`Corrupt`, `Unsupported`, `NotFound`, `InvalidInput`, `LimitExceeded`, `Busy`, `Cancelled`) rather than on messages.

## Features

LZO is opt-in. The other features are enabled by default and can be disabled with `default-features = false`.

| Feature | Enables |
| :--- | :--- |
| `snappy`, `gzip`, `zstd`, `brotli`, `lz4` | That page codec (`lz4` covers `LZ4_RAW`, writable, and read-only legacy Hadoop-framed `LZ4`; pure-Rust `lz4_flex`). Without it, such pages fail with `Unsupported::FeatureDisabled`. |
| `lzo` | Read-only Hadoop-framed LZO1X (wire ID 3), implemented in safe Rust without additional dependencies. |
| `geoparquet` | The `geoparquet` module (GeoParquet 1.1 JSON, Parquet 2.11 native geometry/geography, CRS states, and row-group bbox pruning); pulls in `serde_json`. |
| `writer` | The minimal `writer` module. |

## What this is not

**Not a replacement for `arrow-rs` / `parquet`.** If you need Arrow `RecordBatch`es, DataFusion/Polars/GeoArrow zero-copy interop, or guaranteed coverage of every Parquet file emitted by Spark/DuckDB/PyArrow, use the `parquet` crate.

| Area | Supported | Not supported |
| :--- | :--- | :--- |
| Page types | Data page v1, v2, dictionary page | Index pages, bloom filters, page indexes |
| Encodings | `PLAIN`, `PLAIN_DICTIONARY` / `RLE_DICTIONARY`, `RLE`, `DELTA_*`, `BYTE_STREAM_SPLIT` | Other unlisted encodings |
| Physical types | `BOOLEAN`, `INT32`, `INT64`, `FLOAT`, `DOUBLE`, `BYTE_ARRAY`, `FIXED_LEN_BYTE_ARRAY`, `INT96` (raw 12-byte values) | — |
| Compression | `UNCOMPRESSED`, `SNAPPY`, `GZIP`, `ZSTD`, `BROTLI`, `LZ4_RAW`, legacy `LZ4` (read-only), opt-in Hadoop `LZO` (read-only) | — |
| Nesting | Optional/required leaves, `STRUCT`, `MAP`, repeated leaves | Full Dremel record assembly into row objects |
| Encryption | — | Parquet modular encryption |

The reader exposes legacy `INT96` values in wire order. Use `DecodedColumn::into_flat_int96` to preserve null positions and `int96_to_unix_nanos` for checked timestamp conversion.

**Caveats:**
- The writer is minimal (meant for manifests and test fixtures). Its pure-Rust `ruzstd` encoder always writes at the `Fastest` (~level 1) setting; decompression handles all standard zstd frames.
- A differential oracle (`tests/oracle/pyarrow_oracle.py`, run in CI by `oracle.yml`) compares decoded values and nulls against PyArrow 26.0.1 across codecs, data page v1/v2, dictionary/plain/`DELTA_*`/`RLE`/`BYTE_STREAM_SPLIT` encodings and nested structs. Run locally: `cargo build --example parquet_oracle_dump && uv run --no-project --with pyarrow==26.0.1 python tests/oracle/pyarrow_oracle.py`.
- Fixtures from DuckDB, Polars, and GeoPandas writers are not yet covered by the oracle.

## License

[MIT](LICENSE)
