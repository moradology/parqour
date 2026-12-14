//! Minimal Thrift Parquet fixture builder for hand-crafted (including hostile) files.

use parqour::{CompressionCodec, Encoding, PhysicalType, Repetition};

use super::thrift::{CompactType, CompactWriter};

const PARQUET_MAGIC: &[u8; 4] = b"PAR1";

/// Logical type annotation for [`FixtureSchema::TypedLeaf`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FixtureLogicalType {
    None,
    Integer { bit_width: u8, is_signed: bool },
    Json,
    Uuid,
}

/// Schema element descriptor for [`ParquetFixtureBuilder`].
#[derive(Debug, Clone)]
pub enum FixtureSchema {
    Group {
        name: String,
        rep: Repetition,
        num_children: i32,
        converted_type: Option<i32>,
    },
    Leaf {
        name: String,
        pt: PhysicalType,
        rep: Repetition,
        timestamp_millis: bool,
    },
    TypedLeaf {
        name: String,
        pt: PhysicalType,
        rep: Repetition,
        type_length: Option<i32>,
        converted_type: Option<i32>,
        logical_type: FixtureLogicalType,
    },
}

impl FixtureSchema {
    /// Required or optional/repeated schema group node.
    #[must_use]
    pub fn group(name: impl Into<String>, rep: Repetition, num_children: i32) -> Self {
        Self::Group {
            name: name.into(),
            rep,
            num_children,
            converted_type: None,
        }
    }

    /// Plain physical leaf column.
    #[must_use]
    pub fn leaf(name: impl Into<String>, pt: PhysicalType, rep: Repetition) -> Self {
        Self::Leaf {
            name: name.into(),
            pt,
            rep,
            timestamp_millis: false,
        }
    }

    /// `REQUIRED INT64` leaf annotated with `TIMESTAMP(isAdjustedToUTC=true, unit=MILLIS)`.
    #[must_use]
    pub fn timestamp_millis(name: impl Into<String>) -> Self {
        Self::Leaf {
            name: name.into(),
            pt: PhysicalType::Int64,
            rep: Repetition::Required,
            timestamp_millis: true,
        }
    }

    /// Physical leaf with optional `type_length`, `converted_type`, and `logical_type`.
    #[must_use]
    pub fn typed_leaf(
        name: impl Into<String>,
        pt: PhysicalType,
        rep: Repetition,
        type_length: Option<i32>,
        converted_type: Option<i32>,
        logical_type: FixtureLogicalType,
    ) -> Self {
        Self::TypedLeaf {
            name: name.into(),
            pt,
            rep,
            type_length,
            converted_type,
            logical_type,
        }
    }
}

/// Column chunk written into a [`ParquetFixtureBuilder`] row group.
#[derive(Debug, Clone)]
pub struct FixtureChunk {
    pub pt: PhysicalType,
    pub path: Vec<String>,
    pub codec: CompressionCodec,
    pub encoding: Encoding,
    pub offset: i64,
    pub uncomp: usize,
    pub comp: usize,
    pub num_values: usize,
    pub min_value: Option<Vec<u8>>,
    pub max_value: Option<Vec<u8>>,
    pub null_count: Option<i64>,
}

/// Optional `column_orders` footer section (Thrift field 7).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FixtureColumnOrders {
    Omit,
    TypeDefined(usize),
    Undefined(usize),
}

#[derive(Debug, Clone)]
struct RowGroupRecord {
    chunks: Vec<FixtureChunk>,
    dict_offsets: Vec<Option<i64>>,
    encodings_override: Vec<Vec<Encoding>>,
    legacy_stats: bool,
    float_nan_count: Option<Option<i64>>,
    num_rows: i64,
    total_byte_size: i64,
}

/// Low-level Parquet file assembler for test fixtures with custom schemas, row groups,
/// per-chunk statistics, byte padding, `key_value_metadata`, and `column_orders`.
#[derive(Debug, Clone)]
pub struct ParquetFixtureBuilder {
    buf: Vec<u8>,
    schema: Vec<FixtureSchema>,
    row_groups: Vec<RowGroupRecord>,
    rg_spans: Vec<(usize, usize)>,
    kv_meta: Vec<(Vec<u8>, Option<Vec<u8>>)>,
    pub created_by: Option<String>,
    column_orders: FixtureColumnOrders,
}

impl Default for ParquetFixtureBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl ParquetFixtureBuilder {
    /// Start a new Parquet fixture buffer initialized with `PAR1`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            buf: Vec::from(*PARQUET_MAGIC),
            schema: Vec::new(),
            row_groups: Vec::new(),
            rg_spans: Vec::new(),
            kv_meta: Vec::new(),
            created_by: None,
            column_orders: FixtureColumnOrders::Omit,
        }
    }

    /// Wrap an already-assembled data prefix (starting with `PAR1`) so only the footer is emitted.
    #[must_use]
    pub fn from_prefix(buf: Vec<u8>) -> Self {
        Self {
            buf,
            schema: Vec::new(),
            row_groups: Vec::new(),
            rg_spans: Vec::new(),
            kv_meta: Vec::new(),
            created_by: None,
            column_orders: FixtureColumnOrders::Omit,
        }
    }

    /// Append `n` zero padding bytes to the data buffer (e.g. to separate row groups for range tests).
    pub fn pad(&mut self, n: usize) {
        self.buf.resize(self.buf.len() + n, 0u8);
    }

    /// Set the Parquet schema elements (including the root `"schema"` group).
    pub fn set_schema(&mut self, schema: Vec<FixtureSchema>) {
        self.schema = schema;
    }

    /// Append a `key_value_metadata` entry (e.g. `"geo"`).
    pub fn add_kv(&mut self, key: impl AsRef<[u8]>, value: impl AsRef<[u8]>) {
        self.add_raw_kv(key.as_ref(), Some(value.as_ref()));
    }

    pub fn add_raw_kv(&mut self, key: &[u8], value: Option<&[u8]>) {
        self.kv_meta.push((key.to_vec(), value.map(<[u8]>::to_vec)));
    }

    /// Configure the footer's `column_orders` list.
    pub fn set_column_orders(&mut self, orders: FixtureColumnOrders) {
        self.column_orders = orders;
    }

    /// Append raw pre-encoded page bytes and return their byte offset in the file.
    pub fn write_page_bytes(&mut self, page_bytes: &[u8]) -> i64 {
        let off = self.buf.len() as i64;
        self.buf.extend_from_slice(page_bytes);
        off
    }

    /// Record a row group spanning `[start_offset, self.buf.len())`.
    pub fn push_row_group(
        &mut self,
        start_offset: usize,
        num_rows: i64,
        total_byte_size: i64,
        chunks: Vec<FixtureChunk>,
    ) {
        self.rg_spans.push((start_offset, self.buf.len()));
        self.row_groups.push(RowGroupRecord {
            chunks,
            dict_offsets: Vec::new(),
            encodings_override: Vec::new(),
            legacy_stats: false,
            float_nan_count: None,
            num_rows,
            total_byte_size,
        });
    }

    /// Emit legacy `Statistics` fields 1 (`max`) / 2 (`min`) instead of 5/6 on the last row group.
    pub fn with_last_rg_legacy_stats(&mut self, legacy: bool) {
        if let Some(rg) = self.row_groups.last_mut() {
            rg.legacy_stats = legacy;
        }
    }

    /// Override `Statistics` field 9 (`nan_value_counts`) on float/double columns of the last row group.
    /// `Some(n)` emits `n`; `None` omits field 9 altogether (default is `Some(0)`).
    pub fn with_last_rg_float_nan_count(&mut self, nan_count: Option<i64>) {
        if let Some(rg) = self.row_groups.last_mut() {
            rg.float_nan_count = Some(nan_count);
        }
    }

    /// Attach per-column dictionary page offsets (Thrift field 11) to the most recently pushed row group.
    pub fn with_last_rg_dict_offsets(&mut self, offsets: Vec<Option<i64>>) {
        if let Some(rg) = self.row_groups.last_mut() {
            rg.dict_offsets = offsets;
        }
    }

    /// Override per-column encoding lists (Thrift field 2) on the most recently pushed row group.
    pub fn with_last_rg_encodings(&mut self, encodings: Vec<Vec<Encoding>>) {
        if let Some(rg) = self.row_groups.last_mut() {
            rg.encodings_override = encodings;
        }
    }

    /// Current byte offset of the data buffer.
    #[must_use]
    pub fn len(&self) -> usize {
        self.buf.len()
    }

    /// Whether the buffer contains no bytes.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }

    /// Finalize the Thrift `FileMetaData` footer and return `(parquet_bytes, row_group_spans)`.
    #[must_use]
    pub fn finish(mut self) -> (Vec<u8>, Vec<(usize, usize)>) {
        let total_rows: i64 = self.row_groups.iter().map(|rg| rg.num_rows).sum();
        let mut fmd = CompactWriter::new();
        let mut fl = 0i16;
        fmd.write_i32_field(&mut fl, 1, 2);

        // Field 2: schema
        fmd.write_field_hdr(&mut fl, 2, CompactType::List);
        fmd.write_list_header(CompactType::Struct, self.schema.len());
        for elem in &self.schema {
            let mut l = 0i16;
            match elem {
                FixtureSchema::Group {
                    name,
                    rep,
                    num_children,
                    converted_type,
                } => {
                    fmd.write_i32_field(&mut l, 3, *rep as i32);
                    fmd.write_str_field(&mut l, 4, name);
                    fmd.write_i32_field(&mut l, 5, *num_children);
                    if let Some(ct) = converted_type {
                        fmd.write_i32_field(&mut l, 6, *ct);
                    }
                }
                FixtureSchema::Leaf {
                    name,
                    pt,
                    rep,
                    timestamp_millis,
                } => {
                    fmd.write_i32_field(&mut l, 1, i32::from(*pt));
                    fmd.write_i32_field(&mut l, 3, *rep as i32);
                    fmd.write_str_field(&mut l, 4, name);
                    if *timestamp_millis {
                        fmd.write_field_hdr(&mut l, 10, CompactType::Struct);
                        let mut lt = 0i16;
                        fmd.write_field_hdr(&mut lt, 8, CompactType::Struct);
                        let mut ts = 0i16;
                        fmd.write_field_hdr(&mut ts, 1, CompactType::BoolTrue);
                        fmd.write_field_hdr(&mut ts, 2, CompactType::Struct);
                        let mut unit = 0i16;
                        fmd.write_field_hdr(&mut unit, 1, CompactType::Struct); // MILLIS
                        fmd.write_stop();
                        fmd.write_stop();
                        fmd.write_stop();
                        fmd.write_stop();
                    }
                }
                FixtureSchema::TypedLeaf {
                    name,
                    pt,
                    rep,
                    type_length,
                    converted_type,
                    logical_type,
                } => {
                    fmd.write_i32_field(&mut l, 1, i32::from(*pt));
                    if let Some(tl) = *type_length {
                        fmd.write_i32_field(&mut l, 2, tl);
                    }
                    fmd.write_i32_field(&mut l, 3, *rep as i32);
                    fmd.write_str_field(&mut l, 4, name);
                    if let Some(ct) = *converted_type {
                        fmd.write_i32_field(&mut l, 6, ct);
                    }
                    match *logical_type {
                        FixtureLogicalType::None => {}
                        FixtureLogicalType::Integer {
                            bit_width,
                            is_signed,
                        } => {
                            fmd.write_field_hdr(&mut l, 10, CompactType::Struct);
                            let mut lt = 0i16;
                            fmd.write_field_hdr(&mut lt, 10, CompactType::Struct); // INTEGER
                            let mut il = 0i16;
                            fmd.write_field_hdr(&mut il, 1, CompactType::Byte);
                            fmd.buf.push(bit_width);
                            fmd.write_bool_field(&mut il, 2, is_signed);
                            fmd.write_stop();
                            fmd.write_stop();
                        }
                        FixtureLogicalType::Json => {
                            fmd.write_field_hdr(&mut l, 10, CompactType::Struct);
                            let mut lt = 0i16;
                            fmd.write_field_hdr(&mut lt, 12, CompactType::Struct); // JSON
                            fmd.write_stop();
                            fmd.write_stop();
                        }
                        FixtureLogicalType::Uuid => {
                            fmd.write_field_hdr(&mut l, 10, CompactType::Struct);
                            let mut lt = 0i16;
                            fmd.write_field_hdr(&mut lt, 14, CompactType::Struct); // UUID
                            fmd.write_stop();
                            fmd.write_stop();
                        }
                    }
                }
            }
            fmd.write_stop();
        }

        // Field 3: num_rows
        fmd.write_i64_field(&mut fl, 3, total_rows);

        // Field 4: row_groups
        fmd.write_field_hdr(&mut fl, 4, CompactType::List);
        fmd.write_list_header(CompactType::Struct, self.row_groups.len());
        for rg in &self.row_groups {
            let mut rl = 0i16;
            fmd.write_field_hdr(&mut rl, 1, CompactType::List);
            fmd.write_list_header(CompactType::Struct, rg.chunks.len());
            for (ci, ch) in rg.chunks.iter().enumerate() {
                let dict_off = rg.dict_offsets.get(ci).copied().flatten();
                let mut cc = 0i16;
                fmd.write_i64_field(&mut cc, 2, dict_off.unwrap_or(ch.offset));
                fmd.write_field_hdr(&mut cc, 3, CompactType::Struct);
                let mut cm = 0i16;
                fmd.write_i32_field(&mut cm, 1, i32::from(ch.pt));
                fmd.write_field_hdr(&mut cm, 2, CompactType::List);
                if let Some(encs) = rg.encodings_override.get(ci).filter(|e| !e.is_empty()) {
                    fmd.write_list_header(CompactType::I32, encs.len());
                    for &enc in encs {
                        fmd.write_i32(i32::from(enc));
                    }
                } else {
                    fmd.write_list_header(CompactType::I32, 1);
                    fmd.write_i32(i32::from(ch.encoding));
                }
                fmd.write_field_hdr(&mut cm, 3, CompactType::List);
                fmd.write_list_header(CompactType::Binary, ch.path.len());
                for seg in &ch.path {
                    fmd.write_binary(seg.as_bytes());
                }
                fmd.write_i32_field(&mut cm, 4, i32::from(ch.codec));
                fmd.write_i64_field(&mut cm, 5, ch.num_values as i64);
                fmd.write_i64_field(&mut cm, 6, ch.uncomp as i64);
                fmd.write_i64_field(&mut cm, 7, ch.comp as i64);
                fmd.write_i64_field(&mut cm, 9, ch.offset);
                if let Some(doff) = dict_off {
                    fmd.write_i64_field(&mut cm, 11, doff);
                }
                if ch.min_value.is_some() || ch.max_value.is_some() || ch.null_count.is_some() {
                    fmd.write_field_hdr(&mut cm, 12, CompactType::Struct);
                    let mut st = 0i16;
                    if rg.legacy_stats {
                        if let Some(mx) = &ch.max_value {
                            fmd.write_binary_field(&mut st, 1, mx);
                        }
                        if let Some(mn) = &ch.min_value {
                            fmd.write_binary_field(&mut st, 2, mn);
                        }
                        if let Some(nc) = ch.null_count {
                            fmd.write_i64_field(&mut st, 3, nc);
                        }
                    } else {
                        if let Some(nc) = ch.null_count {
                            fmd.write_i64_field(&mut st, 3, nc);
                        }
                        if let Some(mx) = &ch.max_value {
                            fmd.write_binary_field(&mut st, 5, mx);
                        }
                        if let Some(mn) = &ch.min_value {
                            fmd.write_binary_field(&mut st, 6, mn);
                        }
                        if ch.max_value.is_some() {
                            fmd.write_bool_field(&mut st, 7, true);
                        }
                        if ch.min_value.is_some() {
                            fmd.write_bool_field(&mut st, 8, true);
                        }
                        if matches!(ch.pt, PhysicalType::Float | PhysicalType::Double)
                            && let Some(nan_c) = rg.float_nan_count.unwrap_or(Some(0))
                        {
                            fmd.write_i64_field(&mut st, 9, nan_c);
                        }
                    }
                    fmd.write_stop();
                }
                fmd.write_stop();
                fmd.write_stop();
            }
            fmd.write_i64_field(&mut rl, 2, rg.total_byte_size);
            fmd.write_i64_field(&mut rl, 3, rg.num_rows);
            fmd.write_stop();
        }

        // Field 5: key_value_metadata
        if !self.kv_meta.is_empty() {
            fmd.write_field_hdr(&mut fl, 5, CompactType::List);
            fmd.write_list_header(CompactType::Struct, self.kv_meta.len());
            for (k, v) in &self.kv_meta {
                let mut kl = 0i16;
                fmd.write_binary_field(&mut kl, 1, k);
                if let Some(v) = v {
                    fmd.write_binary_field(&mut kl, 2, v);
                }
                fmd.write_stop();
            }
        }

        if let Some(writer) = self.created_by {
            fmd.write_str_field(&mut fl, 6, &writer);
        }

        // Field 7: column_orders
        match self.column_orders {
            FixtureColumnOrders::Omit => {}
            FixtureColumnOrders::TypeDefined(n) => {
                fmd.write_field_hdr(&mut fl, 7, CompactType::List);
                fmd.write_list_header(CompactType::Struct, n);
                for _ in 0..n {
                    let mut co = 0i16;
                    fmd.write_field_hdr(&mut co, 1, CompactType::Struct);
                    fmd.write_stop();
                    fmd.write_stop();
                }
            }
            FixtureColumnOrders::Undefined(n) => {
                fmd.write_field_hdr(&mut fl, 7, CompactType::List);
                fmd.write_list_header(CompactType::Struct, n);
                for _ in 0..n {
                    fmd.write_stop();
                }
            }
        }
        fmd.write_stop();

        self.buf.extend_from_slice(&fmd.buf);
        self.buf
            .extend_from_slice(&(fmd.buf.len() as u32).to_le_bytes());
        self.buf.extend_from_slice(PARQUET_MAGIC);
        (self.buf, self.rg_spans)
    }
}
