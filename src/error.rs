//! Structured error types.

use std::fmt;

use crate::memory::MemoryError;

/// Pipeline stage at which corrupt input was detected.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Stage {
    /// Footer framing (`PAR1`, metadata length) or the Thrift `FileMetaData` body.
    Footer,
    /// A Thrift `PageHeader` inside a column chunk.
    PageHeader,
    /// Page decompression.
    Codec,
    /// Level or value decoding inside a page, or assembled column cardinality.
    Encoding,
    /// Row-group planning: column-chunk byte ranges and per-chunk value counts.
    Plan,
    /// GeoParquet `"geo"` key-value metadata.
    GeoMetadata,
}

impl fmt::Display for Stage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Footer => "footer",
            Self::PageHeader => "page header",
            Self::Codec => "codec",
            Self::Encoding => "encoding",
            Self::Plan => "plan",
            Self::GeoMetadata => "GeoParquet metadata",
        })
    }
}

/// A valid Parquet feature this crate (or this build of it) does not implement.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Unsupported {
    /// Encrypted Parquet footer (PARE magic).
    EncryptedFooter,
    /// Column chunk protected by Parquet modular encryption.
    EncryptedColumn,
    /// Column data lives in another file, as in an external metadata summary.
    ExternalColumnChunk(String),
    /// A compression codec, by name or Thrift id (e.g. `LZ4`).
    Codec(String),
    /// A value or level encoding in the position it appeared.
    Encoding(String),
    /// A physical type, page type or schema construct.
    Type(String),
    /// Support compiled out of this build; names the Cargo feature that enables it.
    FeatureDisabled(&'static str),
}

impl fmt::Display for Unsupported {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EncryptedFooter => f.write_str("encrypted footer (PARE)"),
            Self::EncryptedColumn => f.write_str("encrypted column chunk"),
            Self::ExternalColumnChunk(path) => {
                write!(f, "column chunk stored in external file '{path}'")
            }
            Self::Codec(c) => write!(f, "compression codec {c}"),
            Self::Encoding(e) => write!(f, "encoding {e}"),
            Self::Type(t) => write!(f, "type {t}"),
            Self::FeatureDisabled(feat) => write!(f, "requires the `{feat}` Cargo feature"),
        }
    }
}

/// Errors returned by Parquet parsing, decoding and writing.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum ParquetError {
    /// Structurally invalid, truncated or inconsistent Parquet data.
    #[error("corrupt Parquet {stage}: {msg}")]
    Corrupt {
        /// Where the corruption was detected.
        stage: Stage,
        /// Human-readable detail.
        msg: String,
    },
    /// A valid Parquet feature this crate does not implement.
    #[error("unsupported Parquet {0}")]
    Unsupported(Unsupported),
    /// A requested column path does not match any schema leaf.
    #[error("unknown Parquet column: {}", path.join("."))]
    UnknownColumn {
        /// The requested column path components.
        path: Vec<String>,
    },
    /// The caller passed an argument inconsistent with the file or the API contract
    /// (an out-of-range row group or leaf index, mismatched chunk count, wrong value type, ...).
    #[error("invalid argument: {0}")]
    InvalidInput(String),
    /// A format reader size or count limit was exceeded.
    #[error("Parquet limit exceeded: {0}")]
    LimitExceeded(String),
    /// A memory pool or a decode size cap rejected the request.
    #[error(transparent)]
    Memory(#[from] MemoryError),
    /// The caller's cancellation callback reported cancellation.
    #[error("Parquet decode cancelled")]
    Cancelled,
}

/// High-level cause classification for [`ParquetError`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ErrorKind {
    /// The input is structurally corrupt or truncated.
    Corrupt,
    /// A feature, codec or encoding is not supported.
    Unsupported,
    /// A requested column does not exist.
    NotFound,
    /// The caller passed an invalid argument.
    InvalidInput,
    /// The request can never fit the configured memory limit or size cap; retrying won't help.
    LimitExceeded,
    /// The request fits the limit but memory is temporarily unavailable; retry later.
    Busy,
    /// The caller cancelled the work.
    Cancelled,
}

impl ParquetError {
    /// Classify this error into a high-level [`ErrorKind`].
    #[inline]
    pub fn kind(&self) -> ErrorKind {
        match self {
            Self::Corrupt { .. } => ErrorKind::Corrupt,
            Self::Unsupported(_) => ErrorKind::Unsupported,
            Self::UnknownColumn { .. } => ErrorKind::NotFound,
            Self::InvalidInput(_) => ErrorKind::InvalidInput,
            Self::Memory(m) if m.transient => ErrorKind::Busy,
            Self::Memory(_) | Self::LimitExceeded(_) => ErrorKind::LimitExceeded,
            Self::Cancelled => ErrorKind::Cancelled,
        }
    }

    /// The stage that detected corruption, for [`ParquetError::Corrupt`].
    #[inline]
    pub fn stage(&self) -> Option<Stage> {
        match self {
            Self::Corrupt { stage, .. } => Some(*stage),
            _ => None,
        }
    }

    pub(crate) fn corrupt(stage: Stage, msg: String) -> Self {
        Self::Corrupt { stage, msg }
    }

    pub(crate) fn footer(msg: String) -> Self {
        Self::corrupt(Stage::Footer, msg)
    }

    pub(crate) fn page_header(msg: String) -> Self {
        Self::corrupt(Stage::PageHeader, msg)
    }

    pub(crate) fn codec(msg: String) -> Self {
        Self::corrupt(Stage::Codec, msg)
    }

    pub(crate) fn encoding(msg: String) -> Self {
        Self::corrupt(Stage::Encoding, msg)
    }

    pub(crate) fn plan(msg: String) -> Self {
        Self::corrupt(Stage::Plan, msg)
    }

    pub(crate) fn invalid(msg: String) -> Self {
        Self::InvalidInput(msg)
    }

    /// Re-tag a footer-stage corruption (the default for Thrift decoding) with `stage`.
    pub(crate) fn at_stage(self, stage: Stage) -> Self {
        match self {
            Self::Corrupt {
                stage: Stage::Footer,
                msg,
            } => Self::Corrupt { stage, msg },
            other => other,
        }
    }
}

impl From<Unsupported> for ParquetError {
    fn from(u: Unsupported) -> Self {
        Self::Unsupported(u)
    }
}

/// Error from [`crate::ParquetFile::open_with`] or [`crate::AdmittedRowGroup::decode_with`]:
/// either the caller's fetch failed or Parquet parsing/decoding failed.
#[derive(Debug, Clone, PartialEq)]
pub enum ReadError<E> {
    /// The fetch callback failed.
    Fetch(E),
    /// Parquet parsing failed.
    Parquet(ParquetError),
}

impl<E> From<ParquetError> for ReadError<E> {
    fn from(e: ParquetError) -> Self {
        Self::Parquet(e)
    }
}

impl<E: fmt::Display> fmt::Display for ReadError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Fetch(_) => f.write_str("fetch failed"),
            Self::Parquet(e) => e.fmt(f),
        }
    }
}

impl<E: std::error::Error + 'static> std::error::Error for ReadError<E> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Fetch(e) => Some(e),
            Self::Parquet(e) => e.source(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{ParquetError, ReadError};
    use std::error::Error;

    #[test]
    fn fetch_detail_appears_only_in_source() {
        let err = ReadError::Fetch(std::io::Error::other("network reset"));
        assert_eq!(err.to_string(), "fetch failed");
        let source = err.source().unwrap();
        assert_eq!(source.to_string(), "network reset");
        assert!(source.source().is_none());
    }

    #[test]
    fn parquet_error_is_transparent() {
        let inner = ParquetError::InvalidInput("bad index".into());
        let expected = inner.to_string();
        let err = ReadError::<std::io::Error>::Parquet(inner);
        assert_eq!(err.to_string(), expected);
        assert!(err.source().is_none());
    }

    #[test]
    fn read_error_clones_and_compares() {
        let fetch = ReadError::Fetch("timeout");
        let parquet = ReadError::Parquet(ParquetError::InvalidInput("bad index".into()));

        assert_eq!(fetch.clone(), fetch);
        assert_eq!(parquet.clone(), parquet);
        assert_ne!(fetch, parquet);
    }
}
