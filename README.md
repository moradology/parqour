# mini-parquet

Minimal, pure-Rust, sans-IO ranged Apache Parquet reader and writer.

It exists for workloads like Kerchunk reference stores and STAC-GeoParquet catalogs, where pulling in the `arrow` / `parquet` / `thrift` dependency trees is too heavy. There is no I/O in the crate: you hand it byte slices (or a fetch closure) and it tells you which ranges to read.

- 1-RTT speculative footer parsing (`footer_tail_range`, `parse_footer_from_tail`, `parse_footer_with_fetch`)
- Row-group statistics pruning and per-column byte-range planning
- Nested `STRUCT` and `MAP` columns (leaf projection by path)
- GeoParquet `"geo"` metadata parsing and row-group bbox pruning (covering `bbox` struct columns)
- Page compression: `UNCOMPRESSED`, `SNAPPY`, `GZIP`, `ZSTD`, `BROTLI` (via pure-Rust `snap`, `flate2`/`zlib-rs`, `ruzstd`, `brotli`)
- `#![forbid(unsafe_code)]`; optional cooperative memory budget and cancellation hooks (`work` module)

## Quickstart

```rust
use mini_parquet::writer::{ParquetWriterOptions, WriteColumn, WriteColumnData, write_parquet};
use mini_parquet::{ParquetFile, TypedValues};

let cols = [WriteColumn::required(
    "id",
    WriteColumnData::Int64(vec![Some(1), Some(2)]),
)];
let bytes = write_parquet(&cols, &ParquetWriterOptions::default())?;

let file = ParquetFile::from_slice(&bytes)?;
assert_eq!(file.metadata().num_rows, 2);

let proj = file.project_row_group(0, &[&["id"]])?;
let id_col = proj.column(&["id"]).expect("projected id column");
let range = id_col.range(); // fetch exactly these bytes from any source
let decoded = id_col.decode(range.slice(&bytes).unwrap())?;
assert!(matches!(decoded.values, TypedValues::Int64(ref v) if v == &[1, 2]));
# Ok::<(), mini_parquet::ParquetError>(())
```

## Supported scope (honest version)

| Area | Supported | Not supported |
|---|---|---|
| Page types | Data page v1, v2, dictionary page | Index pages, bloom filters, page indexes |
| Encodings | `PLAIN`, `PLAIN_DICTIONARY` / `RLE_DICTIONARY`, `RLE` (levels, booleans), `DELTA_*` | `BYTE_STREAM_SPLIT`, other unlisted encodings |
| Physical types | `BOOLEAN`, `INT32`, `INT64`, `FLOAT`, `DOUBLE`, `BYTE_ARRAY`, `FIXED_LEN_BYTE_ARRAY` | `INT96` |
| Nesting | Optional/required leaves, `STRUCT`, `MAP`, repeated leaves | Full Dremel record assembly into row objects |
| Encryption | – | Parquet modular encryption |

Writer: minimal, aimed at fixtures and manifests (flat and nested columns, optional GeoParquet v1.1 `"geo"` metadata, per-page compression).

Zstd compression caveat: the pure-Rust `ruzstd` encoder only implements `Uncompressed` and `Fastest` (~level 1), so any positive `zstd_level` writes with `Fastest`. Decompression handles all standard zstd frames.

## Features

- `brotli` (default): Brotli page compression/decompression. Without it, Brotli pages return `ParquetError::Unsupported`.
- `test-util`: exposes `compress_snappy_for_test` for downstream tests.

## WASM

Builds for `wasm32-unknown-unknown` with and without default features (no C toolchain, no threads, no I/O). CI checks both.

## MSRV

Rust 1.88+, edition 2024.

## License

MIT
