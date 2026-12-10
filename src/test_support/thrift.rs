//! Minimal Thrift `TCompactProtocol` writer for building Parquet test fixtures.

/// CompactProtocol wire field types (low 4 bits of a field header).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum CompactType {
    Stop = 0,
    BoolTrue = 1,
    BoolFalse = 2,
    Byte = 3,
    I16 = 4,
    I32 = 5,
    I64 = 6,
    Double = 7,
    Binary = 8,
    List = 9,
    Set = 10,
    Map = 11,
    Struct = 12,
}

/// Append-only `TCompactProtocol` encoder.
#[derive(Debug, Default)]
pub struct CompactWriter {
    pub buf: Vec<u8>,
}

impl CompactWriter {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn write_varint_u64(&mut self, mut v: u64) {
        while v >= 0x80 {
            self.buf.push((v as u8) | 0x80);
            v >>= 7;
        }
        self.buf.push(v as u8);
    }

    pub fn write_field_hdr(&mut self, last_id: &mut i16, id: i16, wire: CompactType) {
        let delta = i32::from(id) - i32::from(*last_id);
        if (1..=15).contains(&delta) {
            self.buf.push(((delta as u8) << 4) | (wire as u8));
        } else {
            self.buf.push(wire as u8);
            self.write_i32(i32::from(id));
        }
        *last_id = id;
    }

    pub fn write_stop(&mut self) {
        self.buf.push(0);
    }

    pub fn write_bool_field(&mut self, last_id: &mut i16, id: i16, v: bool) {
        let wire = if v {
            CompactType::BoolTrue
        } else {
            CompactType::BoolFalse
        };
        self.write_field_hdr(last_id, id, wire);
    }

    pub fn write_i32(&mut self, v: i32) {
        self.write_varint_u64(((v << 1) ^ (v >> 31)) as u32 as u64);
    }

    pub fn write_i64(&mut self, v: i64) {
        self.write_varint_u64(((v << 1) ^ (v >> 63)) as u64);
    }

    pub fn write_i32_field(&mut self, last_id: &mut i16, id: i16, v: i32) {
        self.write_field_hdr(last_id, id, CompactType::I32);
        self.write_i32(v);
    }

    pub fn write_i64_field(&mut self, last_id: &mut i16, id: i16, v: i64) {
        self.write_field_hdr(last_id, id, CompactType::I64);
        self.write_i64(v);
    }

    pub fn write_binary(&mut self, b: &[u8]) {
        self.write_varint_u64(b.len() as u64);
        self.buf.extend_from_slice(b);
    }

    pub fn write_binary_field(&mut self, last_id: &mut i16, id: i16, b: &[u8]) {
        self.write_field_hdr(last_id, id, CompactType::Binary);
        self.write_binary(b);
    }

    pub fn write_str_field(&mut self, last_id: &mut i16, id: i16, s: &str) {
        self.write_binary_field(last_id, id, s.as_bytes());
    }

    pub fn write_list_header(&mut self, elem: CompactType, len: usize) {
        if len < 15 {
            self.buf.push(((len as u8) << 4) | (elem as u8));
        } else {
            self.buf.push(0xf0 | (elem as u8));
            self.write_varint_u64(len as u64);
        }
    }
}
