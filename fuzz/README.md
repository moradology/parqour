# mini-parquet fuzz targets

Requires nightly and [`cargo-fuzz`](https://github.com/rust-fuzz/cargo-fuzz).

```sh
cargo +nightly fuzz run footer_projection fuzz/corpus/footer_projection fuzz/seeds/footer_projection
cargo +nightly fuzz run page_and_rows     fuzz/corpus/page_and_rows     fuzz/seeds/page_and_rows
```

- `footer_projection`: arbitrary file bytes, speculative suffix length and a mock fetch
  response mode (exact, short, oversized, whole file, empty). Checks that slice-open,
  callback open (`open_with`) and the sans-IO `open` / `FooterRequest::finish` path agree,
  every fetched and planned range lies within the file, mis-sized fetch responses are
  rejected, and plan -> admit (`BoundedPool`) -> decode never leaks or exceeds the pool. Seed layout: `suffix_len: u32 LE`, response-mode
  discriminant `u32` (+ payload byte), then raw file bytes.
- `page_and_rows`: a structured generator for schemas (a shared ancestor whose name length
  varies independently of leaf count), well-formed `DataPage` v1 pages and row-group
  metadata, with optional perturbations of the row count, value count or a single byte.
  Checks exact decode of consistent inputs, scalar/repeated cardinality, level/value
  consistency, row-grouping rejection of untrusted row counts, heap growth bounded by the
  memory pool limit, and the aggregate schema-path limit.

Hand-built fixtures come from `src/test_support/` (included via `#[path]`).
`seeds/` is checked in; `corpus/` and `artifacts/` are local. CI runs a 60 s smoke per
target on every push and 30 min nightly (`.github/workflows/fuzz.yml`).
