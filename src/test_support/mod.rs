//! Shared helpers for integration tests (also compiled into unit tests and the fuzz crate).
#![allow(
    dead_code,
    unreachable_pub,
    missing_docs,
    missing_debug_implementations
)]

pub mod codecs;
pub mod fixture;
pub mod pages;
pub mod thrift;
pub mod writer;

use mini_parquet::{
    DecodeOptions, DecodedColumn, DecodedRowGroup, ParquetError, ParquetFile, Unbounded,
};

/// Poll a future that must complete without yielding (all in-memory fetches are `ready`).
pub fn block_on<F: std::future::Future>(fut: F) -> F::Output {
    use std::pin::pin;
    use std::task::{Context, Poll, Waker};
    let mut cx = Context::from_waker(Waker::noop());
    match pin!(fut).as_mut().poll(&mut cx) {
        Poll::Ready(out) => out,
        Poll::Pending => panic!("in-memory future unexpectedly yielded Pending"),
    }
}

/// Plan, admit (unbounded) and decode `leaves` of `row_group` from complete file bytes.
pub fn decode_leaves(
    bytes: &[u8],
    row_group: usize,
    leaves: &[usize],
) -> Result<DecodedRowGroup, ParquetError> {
    let file = ParquetFile::from_slice(bytes)?;
    file.plan(row_group, leaves)?
        .admit(&Unbounded)?
        .decode_file_bytes(bytes, &DecodeOptions::default())
}

/// Decode the column at `path` of `row_group` from complete file bytes.
pub fn decode_path(
    bytes: &[u8],
    row_group: usize,
    path: &[&str],
) -> Result<DecodedColumn, ParquetError> {
    let leaf = ParquetFile::from_slice(bytes)?.leaf_index(path)?;
    Ok(decode_leaves(bytes, row_group, &[leaf])?
        .take(leaf)
        .expect("planned leaf"))
}
