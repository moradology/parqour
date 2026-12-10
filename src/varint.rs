//! LEB128 varint helpers.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum VarintError {
    UnexpectedEof,
    Overflow,
}

#[cfg(any(test, feature = "writer"))]
pub(crate) fn encode_varint_u64(mut v: u64, out: &mut Vec<u8>) {
    while v >= 0x80 {
        out.push(((v as u8) & 0x7F) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

/// Decode a `u64` varint, rejecting truncation and 10th-byte overflow.
pub(crate) fn decode_varint_u64(buf: &[u8], pos: &mut usize) -> Result<u64, VarintError> {
    let mut out = 0u64;
    let mut shift = 0u32;
    for step in 0..10 {
        let Some(&b) = buf.get(*pos) else {
            return Err(VarintError::UnexpectedEof);
        };
        *pos += 1;
        if step == 9 && b > 1 {
            return Err(VarintError::Overflow);
        }
        out |= u64::from(b & 0x7F) << shift;
        if (b & 0x80) == 0 {
            return Ok(out);
        }
        shift += 7;
    }
    Err(VarintError::Overflow)
}

/// Decode a `u32` varint, rejecting truncation and 5th-byte overflow.
pub(crate) fn decode_varint_u32(buf: &[u8], pos: &mut usize) -> Result<u32, VarintError> {
    let mut out = 0u32;
    let mut shift = 0u32;
    for step in 0..5 {
        let Some(&b) = buf.get(*pos) else {
            return Err(VarintError::UnexpectedEof);
        };
        *pos += 1;
        if step == 4 && b > 0x0F {
            return Err(VarintError::Overflow);
        }
        out |= u32::from(b & 0x7F) << shift;
        if (b & 0x80) == 0 {
            return Ok(out);
        }
        shift += 7;
    }
    Err(VarintError::Overflow)
}
