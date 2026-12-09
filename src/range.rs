use std::fmt;
use std::ops::Range;

/// Checked half-open byte range `[start, end)` within a file.
///
/// Unlike [`std::ops::Range`], this type is `Copy` and offers helpers for slicing and for
/// converting to/from `(offset, len)` pairs. It converts losslessly to `Range<u64>`.
///
/// ```
/// use mini_parquet::ByteRange;
///
/// let range = ByteRange::from_offset_len(16, 32).unwrap();
/// assert_eq!(range.end, 48);
/// assert_eq!(range.to_offset_len(), (16, 32));
/// assert_eq!(std::ops::Range::from(range), 16..48);
/// assert_eq!(ByteRange::from_start_end(48, 16), None);
/// assert_eq!(ByteRange::from_offset_len(u64::MAX, 1), None);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ByteRange {
    /// Inclusive start byte offset.
    pub start: u64,
    /// Exclusive end byte offset.
    pub end: u64,
}

impl ByteRange {
    /// Construct `[start, end)`, returning `None` if `end < start`.
    #[inline]
    pub const fn from_start_end(start: u64, end: u64) -> Option<Self> {
        if end < start {
            None
        } else {
            Some(Self { start, end })
        }
    }

    /// Construct from `offset` and `len`, returning `None` if `offset + len` overflows.
    #[inline]
    pub const fn from_offset_len(offset: u64, len: u64) -> Option<Self> {
        match offset.checked_add(len) {
            Some(end) => Some(Self { start: offset, end }),
            None => None,
        }
    }

    /// Number of bytes covered.
    #[inline]
    pub const fn len(self) -> u64 {
        self.end.saturating_sub(self.start)
    }

    /// Whether the range covers zero bytes.
    #[inline]
    pub const fn is_empty(self) -> bool {
        self.len() == 0
    }

    /// Convert to an `(offset, len)` pair.
    #[inline]
    pub const fn to_offset_len(self) -> (u64, u64) {
        (self.start, self.len())
    }

    /// Borrow `bytes[start..end]`, or `None` if out of bounds.
    #[inline]
    pub fn slice(self, bytes: &[u8]) -> Option<&[u8]> {
        if self.end < self.start {
            return None;
        }
        let start = usize::try_from(self.start).ok()?;
        let end = usize::try_from(self.end).ok()?;
        bytes.get(start..end)
    }
}

impl From<ByteRange> for Range<u64> {
    fn from(r: ByteRange) -> Self {
        r.start..r.end
    }
}

impl fmt::Display for ByteRange {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "bytes {}..{}", self.start, self.end)
    }
}
