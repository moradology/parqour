# `parqour`

**Zero Arrow. Typed `Vec`s. Memory admitted before decode. CRS-aware GeoParquet pruning.**

`parqour` is a small, pure-Rust, sans-IO Parquet reader. It does not depend on `arrow`, `parquet`, or `thrift`: columns decode straight into plain `Vec<i64>`, `Vec<f64>`, `Vec<Option<_>>`, and friends. Every read follows `plan → admit → decode`, so memory is reserved against a pool *before* any bytes are fetched or allocated, and GeoParquet row groups are pruned by bbox with the file's CRS taken into account.

### In memory

```rust,no_run
use parqour::{DecodeOptions, ParquetFile};

let bytes = std::fs::read("example.parquet")?;
let file = ParquetFile::from_slice(&bytes)?;
let id = file.leaf_index(&["id"])?;
let mut rows = file.decode_slice(0, &[id], &bytes, &DecodeOptions::default())?;
let ids: Vec<i64> = rows.read::<Vec<i64>>(id)?;
# Ok::<(), Box<dyn std::error::Error>>(())
```

### Ranged GeoParquet, bbox-pruned

Bring any transport: `fetch` takes the byte ranges parqour needs and returns the bytes (this shape matches `object_store`'s `get_ranges`). Only row groups that can intersect the bbox are planned, admitted, and fetched.

```rust,no_run
use parqour::geoparquet::GeoParquetSpatialIndex;
use parqour::{BoundedPool, DecodeOptions, ParquetFile};
use std::ops::Range;

async fn fetch(ranges: Vec<Range<u64>>) -> Result<Vec<Vec<u8>>, std::io::Error> {
    // Issue HTTP range requests / object-store `get_ranges` here.
    # let _ = ranges; Ok(Vec::new())
}

# async fn run(tail: Vec<u8>, len: u64) -> Result<(), Box<dyn std::error::Error>> {
// `tail` holds the last `ParquetFile::TAIL_HINT` bytes; a short tail triggers one footer fetch.
let file = ParquetFile::open_with(&tail, len, fetch).await?;
let spatial = GeoParquetSpatialIndex::from_meta(file.metadata())?;
let id = file.leaf_index(&["id"])?;
let pool = BoundedPool::new(64 << 20);

for rg in spatial.intersecting_row_groups([-10.0, 40.0, 10.0, 60.0]) {
    let admitted = file.plan(rg, &[id])?.admit(&pool)?; // fails before any fetch if over budget
    let mut rows = admitted.decode_with(fetch, &DecodeOptions::default()).await?;
    let ids = rows.read::<Vec<i64>>(id)?;
    # let _ = ids;
}
# Ok(()) }
```

### Bounded multi-group fetches

For wide queries, replace the loop above with one fetch per wave. The iterator
accepts any sequence of row group indices and preserves its order. Process and
drop each wave before advancing to keep only one wave in flight.

```rust,no_run
# use parqour::{BoundedPool, DecodeOptions, ParquetFile, geoparquet::GeoParquetSpatialIndex};
# async fn fetch(_: Vec<std::ops::Range<u64>>) -> std::io::Result<Vec<Vec<u8>>> { todo!() }
# async fn run(file: ParquetFile, spatial: GeoParquetSpatialIndex, id: usize, pool: BoundedPool) -> Result<(), Box<dyn std::error::Error>> {
use parqour::WaveBudget;

let groups = spatial.intersecting_row_groups([-10.0, 40.0, 10.0, 60.0]);
let budget = WaveBudget::new(4 << 20, 16).with_max_gap_bytes(1024);
for wave in file.plan_waves(groups, &[id], budget) {
    let wave = wave?;
    for mut rows in wave.decode_with(&pool, fetch, &DecodeOptions::default()).await? {
        let ids = rows.read::<Vec<i64>>(id)?;
        # let _ = ids;
    }
}
# Ok(()) }
```

The limits cover compressed fetch bytes and range count after merging nearby
chunks within each group. Gap bytes count toward both the byte limit and the
pool. An indivisible group exceeding either limit travels alone. Check
`wave.is_oversized()` before fetching if the transport has a hard limit.
`decode_with` reserves the entire wave before I/O and returns an error if
the pool cannot admit it. Use smaller waves when decode memory is tight.

Extracted from [cogzilla](https://github.com/moradology/cogzilla).

Status: pre-release, not yet published to crates.io. The API may change before the first release.

## Why

Spatial catalog lookups (STAC-GeoParquet, Kerchunk-style reference stores, browser/WASM viewers) usually need a few columns from a few row groups, fetched over HTTP range requests. `parqour` targets that path:

- **Sans-IO.** You supply bytes; the reader tells you which byte ranges it needs next. Use any transport (HTTP, object store, `fetch` in WASM, a local file).
- **Ranged reads.** Open from a file suffix (one request in the common case), plan exact column-chunk ranges, then decode only what you fetched.
- **Bounded memory.** Plans are admitted against a `BoundedPool` before any decode allocation.
- **Spatial pruning.** With the `geoparquet` feature, row groups are pruned by bbox using GeoParquet 1.1 metadata or Parquet native geometry statistics; WKB is decoded in-crate.
- **Small and safe.** `#![forbid(unsafe_code)]`, a short dependency list, and builds for `wasm32-unknown-unknown` with and without default features. MSRV is Rust 1.88.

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

## Verification

[Lean 4](proofs/lean/README.md) checks hand-written mathematical models. It does not verify the Rust implementation against them.

- **RLE** — Each of eight lanes fits its unpacker's `u64`, `u128`, or sliding `u64` word. The sliding loads end within the computed window of at most 36 bytes, which fits the 40-byte scratch buffer.
- **ULEB128** — The unbounded codec round-trips natural numbers and preserves trailing bytes. Separate bounds characterize which fifth bytes fit at shift 28 for `u32` and which tenth bytes fit at shift 63 for `u64`.
- **ZigZag** — Encoding and decoding are mutual inverses on 32- and 64-bit words.

Rust has two `u32` varint paths. [RLE](src/encoding/rle.rs) enforces a five-byte limit. [CompactProtocol](src/compact.rs) decodes a `u64` and applies `u32::try_from`, so it can accept longer encodings of small values.

Differential oracles (run in CI by `oracle.yml`) compare decoded values, nulls, metadata, WKB geometries, and spatial pruning against PyArrow 26.0.1, DuckDB, Polars, GeoPandas/GDAL, DataFusion, FastParquet, Shapely, and the pinned Apache `parquet-testing` corpus. Run locally, e.g.: `cargo build --all-features --example parquet_oracle_dump && uv run --no-project --with 'numpy>=2' --with pyarrow==26.0.1 python tests/oracle/pyarrow_oracle.py`.

## License

[MIT](LICENSE). See [NOTICE](NOTICE) for Apache Parquet/Thrift specification attribution.

Maintainers: see [RELEASING.md](RELEASING.md) for release verification.
