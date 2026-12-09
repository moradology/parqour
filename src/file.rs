//! High-level opened Parquet file and column-path row-group projection API.

use std::future::Future;

use crate::ByteRange;

use crate::ParquetError;
use crate::encoding::DecodedColumn;
use crate::metadata::{
    ColumnMetaData, FileMetaData, FooterParse, LeafColumn, PARQUET_MAGIC, check_fetched_footer_len,
    parse_file_metadata, parse_footer_from_tail,
};

/// An opened Parquet file binding parsed [`FileMetaData`] to the authoritative file length.
#[derive(Debug, Clone)]
pub struct ParquetFile {
    meta: FileMetaData,
    file_len: u64,
}

impl ParquetFile {
    /// Open a Parquet file from a complete in-memory byte slice.
    ///
    /// Binds `bytes.len() as u64` as the authoritative file length for all subsequent range
    /// projections and validates both leading and trailing `PAR1` magic markers.
    pub fn from_slice(bytes: &[u8]) -> Result<Self, ParquetError> {
        let file_len = bytes.len() as u64;
        if file_len < 12 {
            return Err(ParquetError::Format(format!(
                "Parquet file too small ({file_len} bytes)"
            )));
        }
        if bytes.get(..4) != Some(PARQUET_MAGIC.as_slice()) {
            return Err(ParquetError::Format(
                "missing leading PAR1 magic bytes".into(),
            ));
        }
        match parse_footer_from_tail(bytes, file_len)? {
            FooterParse::Complete(meta) => Ok(Self { meta, file_len }),
            FooterParse::NeedBytes { .. } => Err(ParquetError::Format(
                "incomplete Parquet footer in full-file slice".into(),
            )),
        }
    }

    /// Construct a [`ParquetFile`] from pre-parsed [`FileMetaData`] and its authoritative
    /// `file_len` in bytes.
    pub fn from_metadata(meta: FileMetaData, file_len: u64) -> Result<Self, ParquetError> {
        if file_len < 12 {
            return Err(ParquetError::Format(format!(
                "Parquet file too small ({file_len} bytes)"
            )));
        }
        Ok(Self { meta, file_len })
    }

    /// Open a [`ParquetFile`] from a speculative `tail` suffix and authoritative `file_len`,
    /// calling `fetch_range(range)` with a checked [`ByteRange`] when the Thrift footer metadata
    /// extends earlier than `tail`.
    ///
    /// The fetched buffer must be exactly `range.len()` bytes; shorter or longer responses
    /// are rejected with [`ParquetError::Format`] before any metadata parsing.
    pub async fn open_with_fetch<B, E, F, Fut>(
        tail: &[u8],
        file_len: u64,
        fetch_range: F,
        map_parquet_err: impl FnOnce(ParquetError) -> E,
    ) -> Result<Self, E>
    where
        B: AsRef<[u8]>,
        F: FnOnce(ByteRange) -> Fut,
        Fut: Future<Output = Result<B, E>>,
    {
        match parse_footer_from_tail(tail, file_len) {
            Ok(FooterParse::Complete(meta)) => {
                Self::from_metadata(meta, file_len).map_err(map_parquet_err)
            }
            Ok(FooterParse::NeedBytes { offset, length }) => {
                let range = match ByteRange::from_offset_len(offset, length)
                    .filter(|r| r.end <= file_len)
                {
                    Some(range) => range,
                    None => {
                        return Err(map_parquet_err(ParquetError::Format(format!(
                            "Parquet footer range {offset}..+{length} exceeds file length {file_len}"
                        ))));
                    }
                };
                let meta_bytes = fetch_range(range).await?;
                check_fetched_footer_len(meta_bytes.as_ref().len(), length)
                    .and_then(|()| parse_file_metadata(meta_bytes.as_ref()))
                    .and_then(|meta| Self::from_metadata(meta, file_len))
                    .map_err(map_parquet_err)
            }
            Err(e) => Err(map_parquet_err(e)),
        }
    }

    /// Borrow the parsed [`FileMetaData`].
    #[inline]
    pub fn metadata(&self) -> &FileMetaData {
        &self.meta
    }

    /// Consume this handle and return its parsed [`FileMetaData`].
    #[inline]
    pub fn into_metadata(self) -> FileMetaData {
        self.meta
    }

    /// Authoritative byte length of the opened Parquet file.
    #[inline]
    pub const fn file_len(&self) -> u64 {
        self.file_len
    }

    /// Total number of rows reported in the file footer.
    #[inline]
    pub const fn num_rows(&self) -> i64 {
        self.meta.num_rows
    }

    /// Number of row groups in the file.
    #[inline]
    pub fn num_row_groups(&self) -> usize {
        self.meta.row_groups.len()
    }

    /// Project a row group by schema column paths, preserving the caller's requested column order.
    ///
    /// Returns [`ParquetError::UnknownColumn`] if any requested path does not match a leaf column
    /// in the schema, or [`ParquetError::Format`] if `row_group` is out of range or a column
    /// chunk's byte range is invalid or exceeds the authoritative file length.
    pub fn project_row_group(
        &self,
        row_group: usize,
        paths: &[&[&str]],
    ) -> Result<RowGroupProjection, ParquetError> {
        let rg = self.meta.row_groups.get(row_group).ok_or_else(|| {
            ParquetError::Format(format!(
                "row group index {row_group} out of range (len {})",
                self.meta.row_groups.len()
            ))
        })?;
        if rg.num_rows < 0 {
            return Err(ParquetError::Format(format!(
                "negative Parquet row group num_rows: {}",
                rg.num_rows
            )));
        }

        let mut columns = Vec::with_capacity(paths.len());
        for &req_path in paths {
            let leaf =
                self.meta
                    .leaf_by_path(req_path)
                    .ok_or_else(|| ParquetError::UnknownColumn {
                        path: req_path.iter().map(|s| (*s).to_string()).collect(),
                    })?;
            let col_meta = rg
                .columns
                .get(leaf.leaf_index)
                .and_then(|c| c.meta_data.as_ref())
                .ok_or_else(|| {
                    ParquetError::Format(format!(
                        "missing ColumnMetaData for column '{}' (leaf {})",
                        leaf.path.join("."),
                        leaf.leaf_index
                    ))
                })?;
            if leaf.max_rep_level == 0 && col_meta.num_values != rg.num_rows {
                return Err(ParquetError::Format(format!(
                    "Parquet column '{}' num_values {} does not match row group num_rows {}",
                    leaf.path.join("."),
                    col_meta.num_values,
                    rg.num_rows
                )));
            }
            if leaf.max_rep_level > 0 && col_meta.num_values < rg.num_rows {
                return Err(ParquetError::Format(format!(
                    "Parquet repeated column '{}' num_values {} is less than row group num_rows {}",
                    leaf.path.join("."),
                    col_meta.num_values,
                    rg.num_rows
                )));
            }
            let range = col_meta.checked_byte_range(self.file_len)?;
            columns.push(ProjectedColumn {
                leaf: leaf.clone(),
                column_meta: col_meta.clone(),
                range,
                row_group_num_rows: rg.num_rows,
            });
        }

        Ok(RowGroupProjection {
            row_group,
            num_rows: rg.num_rows,
            columns,
        })
    }
}

/// Checked column-chunk byte range and decoding plan for a single row group.
#[derive(Debug, Clone)]
pub struct RowGroupProjection {
    row_group: usize,
    num_rows: i64,
    columns: Vec<ProjectedColumn>,
}

impl RowGroupProjection {
    /// Zero-based row group index.
    #[inline]
    pub const fn row_group(&self) -> usize {
        self.row_group
    }

    /// Number of rows in this row group.
    #[inline]
    pub const fn num_rows(&self) -> i64 {
        self.num_rows
    }

    /// Projected columns in the exact order requested by the caller.
    #[inline]
    pub fn columns(&self) -> &[ProjectedColumn] {
        &self.columns
    }

    /// Look up a projected column by its exact schema path.
    pub fn column(&self, path: &[&str]) -> Option<&ProjectedColumn> {
        self.columns.iter().find(|col| {
            col.leaf.path.len() == path.len() && col.leaf.path.iter().zip(path).all(|(a, b)| a == b)
        })
    }
}

/// A single projected leaf column binding its schema path, checked [`ByteRange`], and decoding
/// metadata together.
#[derive(Debug, Clone)]
pub struct ProjectedColumn {
    leaf: LeafColumn,
    column_meta: ColumnMetaData,
    range: ByteRange,
    row_group_num_rows: i64,
}

impl ProjectedColumn {
    /// Full schema path of this leaf column (e.g. `&["elevation"]` or
    /// `&["values", "list", "element"]`).
    #[inline]
    pub fn path(&self) -> &[String] {
        &self.leaf.path
    }

    /// Schema leaf descriptor including physical type, logical type, and max definition/repetition
    /// levels.
    #[inline]
    pub fn leaf(&self) -> &LeafColumn {
        &self.leaf
    }

    /// Row-group [`ColumnMetaData`] for this column chunk.
    #[inline]
    pub fn column_meta(&self) -> &ColumnMetaData {
        &self.column_meta
    }

    /// Leaf index in the file schema.
    #[inline]
    pub const fn leaf_index(&self) -> usize {
        self.leaf.leaf_index
    }

    /// Checked half-open [`ByteRange`] covering all pages (dictionary + data) of this column chunk.
    #[inline]
    pub const fn range(&self) -> ByteRange {
        self.range
    }

    /// Schema maximum definition level for this leaf.
    #[inline]
    pub const fn max_def_level(&self) -> u16 {
        self.leaf.max_def_level
    }

    /// Schema maximum repetition level for this leaf.
    #[inline]
    pub const fn max_rep_level(&self) -> u16 {
        self.leaf.max_rep_level
    }

    /// Returns `true` when this leaf has any repeated ancestor or leaf (`max_rep_level > 0`).
    #[inline]
    pub const fn is_repeated(&self) -> bool {
        self.leaf.max_rep_level > 0
    }

    /// Decode the fetched byte slice for this column chunk into a [`DecodedColumn`].
    pub fn decode(&self, chunk_bytes: &[u8]) -> Result<DecodedColumn, ParquetError> {
        self.decode_with_probe(chunk_bytes, &Default::default())
    }

    /// Decode this column, checking cancellation before each page.
    pub fn decode_with_probe(
        &self,
        chunk_bytes: &[u8],
        probe: &crate::work::CancelProbe,
    ) -> Result<DecodedColumn, ParquetError> {
        probe.check()?;
        let decoded = crate::encoding::decode_column_chunk_admitted(
            &self.leaf,
            &self.column_meta,
            chunk_bytes,
            crate::encoding::MAX_DECODED_COLUMN_BYTES,
            None,
            probe,
        )?;
        crate::encoding::validate_scalar_cardinality(
            &self.leaf,
            &decoded,
            self.row_group_num_rows,
        )?;
        Ok(decoded)
    }
}

#[cfg(test)]
mod tests;
