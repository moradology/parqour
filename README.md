# `parqour`

**A small, pure-Rust, sans-IO ranged Apache Parquet reader with no `arrow`, `parquet`, or `thrift` dependency tree.** Extracted from [cogzilla](https://github.com/moradology/cogzilla).

Not yet published to crates.io; API may change before a first release.

## Why it exists

In STAC-GeoParquet catalogs, Kerchunk reference stores, and browser/WASM viewers, you rarely want to materialize Arrow `RecordBatch`es—you want a 1-RTT tail read, row-group bbox pruning, and 3–4 small columns decoded straight into Rust values without pulling in 150+ crates or a multi-megabyte `.wasm` bundle.

The crate does no I/O: you pass byte slices or a fetch closure and it tells you which byte ranges to read. `#![forbid(unsafe_code)]`, builds for `wasm32-unknown-unknown` with and without default features.

## Example

Reading is one typestate chain: open the footer, **plan** a row group's leaf columns into checked byte ranges, **admit** the plan against a memory pool, then **decode** the fetched chunks (or use `ParquetFile::decode_slice` for in-memory files):

```rust,no_run
use parqour::{BoundedPool, DecodeOptions, Open, ParquetFile};

let bytes = std::fs::read("example.parquet").unwrap();
let file_len = bytes.len() as u64;

// 1. Open from a suffix of the file; fetch the footer if the suffix was too short.
let tail = ParquetFile::tail_range(file_len, ParquetFile::TAIL_HINT);
let file = match ParquetFile::open(tail.slice(&bytes).unwrap(), file_len)? {
    Open::Ready(file) => file,
    Open::NeedFooter(req) => req.finish(req.range().slice(&bytes).unwrap())?,
};

// 2. One-call sync decode for in-memory files (unbounded admission):
let id = file.leaf_index(&["id"])?;
let mut row_group = file.decode_slice(0, &[id], &bytes, &DecodeOptions::default())?;
let ids = row_group.take_required(id)?.into_flat_i64()?;
println!("read {} rows", ids.len());

// Or explicit ranged plan -> admit under a 64 MiB pool -> decode fetched ranges:
let pool = BoundedPool::new(64 << 20);
let admitted = file.plan(0, &[id])?.admit(&pool)?;
let chunks: Vec<&[u8]> = admitted.ranges().map(|r| r.slice(&bytes).unwrap()).collect();
let mut row_group = admitted.decode(&chunks, &DecodeOptions::default())?;
let _ids = row_group.take_required(id)?.into_flat_i64()?;
# Ok::<(), parqour::ParquetError>(())
```

Errors are a structured, `#[non_exhaustive]` `ParquetError`; match on `err.kind()` (`Corrupt`, `Unsupported`, `NotFound`, `InvalidInput`, `LimitExceeded`, `Busy`, `Cancelled`) rather than on messages.

## Features

LZO is opt-in. The other features are enabled by default and can be disabled with `default-features = false`.

| Feature | Enables |
| :--- | :--- |
| `snappy`, `gzip`, `zstd`, `brotli`, `lz4` | That page codec (`gzip`, `zstd`, and `lz4`—both `LZ4_RAW` and legacy Hadoop-framed `LZ4`—are decoded by pure-Rust `blosc-decode`). Without it, such pages fail with `Unsupported::FeatureDisabled`. |
| `lzo` | Read-only Hadoop-framed LZO1X (wire ID 3), implemented in safe Rust without additional dependencies. |
| `geoparquet` | The `geoparquet` module (GeoParquet 1.1 JSON, Parquet 2.11 native geometry/geography, CRS states, and row-group bbox pruning; pulls in `serde_json`) and the `wkb` module. |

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

**Verification:**
- Differential oracles (run in CI by `oracle.yml`) compare decoded values, nulls, metadata, WKB geometries, and spatial pruning against PyArrow 26.0.1, DuckDB, Polars, GeoPandas/GDAL, DataFusion, FastParquet, Shapely, and the pinned Apache `parquet-testing` corpus. Run locally, e.g.: `cargo build --all-features --example parquet_oracle_dump && uv run --no-project --with 'numpy>=2' --with pyarrow==26.0.1 python tests/oracle/pyarrow_oracle.py`.

## License

[MIT](LICENSE)

## Release verification

Run the [oracle workflow](https://github.com/moradology/parqour/actions/workflows/oracle.yml)
manually on the candidate revision before tagging. Require a successful
**Verify release candidate** job on that same commit and its `v*` tag before
publishing. The job requires the independent comparison to pass and runs
`cargo publish --dry-run`. It does not publish.

Keep reference versions pinned and inputs reproducible. When updating a
reference, review fixture differences and document any tolerance or intentional
deviation alongside the comparison.
