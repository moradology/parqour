use super::*;

/// Limits for one fetch callback. A single indivisible row group may exceed either
/// limit, including zero. Use [`RowGroupWave::is_oversized`] to detect that case.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WaveBudget {
    max_wave_bytes: u64,
    max_ranges_per_wave: usize,
    max_gap_bytes: u64,
}

impl WaveBudget {
    /// Limit total compressed bytes and requests after coalescing. By default
    /// only touching and overlapping chunks are combined.
    pub const fn new(max_wave_bytes: u64, max_ranges_per_wave: usize) -> Self {
        Self {
            max_wave_bytes,
            max_ranges_per_wave,
            max_gap_bytes: 0,
        }
    }

    /// Also fetch gaps up to this many bytes between chunks of the same group.
    /// Gaps count against both the fetch budget and memory admission.
    pub const fn with_max_gap_bytes(mut self, bytes: u64) -> Self {
        self.max_gap_bytes = bytes;
        self
    }
}

/// One batch of [`RowGroupPlan`]s in input order. Fetch ranges are coalesced
/// independently per group so changing wave boundaries never changes which
/// bytes are requested, even with gap filling enabled.
#[derive(Debug)]
pub struct RowGroupWave<'f> {
    plans: Vec<RowGroupPlan<'f>>,
    range_ends: Vec<usize>,
    ranges: Vec<ByteRange>,
    fetch_bytes: u64,
    gap_bytes: u64,
    oversized: bool,
}

impl ParquetFile {
    /// Greedily batch [`Self::plan`] results for a selection such as
    /// `spatial.candidate_row_groups(query)`. Preserves order and duplicates.
    ///
    /// Holds at most one additional plan ahead of the returned wave. An invalid
    /// plan terminates iteration with an error after any preceding valid wave.
    /// Empty selections yield nothing. Groups with no bytes are emitted alone
    /// and require no fetch. Consume one wave at a time to bound in-flight I/O.
    /// Decode memory is independently limited by the pool in [`RowGroupWave::decode_with`].
    ///
    /// Process and drop each wave before advancing to keep one wave in flight.
    ///
    /// ```rust,no_run
    /// # use parqour::{BoundedPool, DecodeOptions, ParquetFile};
    /// # async fn fetch(_: Vec<std::ops::Range<u64>>) -> std::io::Result<Vec<Vec<u8>>> { todo!() }
    /// # async fn run(file: ParquetFile, groups: Vec<usize>, id: usize, pool: BoundedPool) -> Result<(), Box<dyn std::error::Error>> {
    /// use parqour::WaveBudget;
    ///
    /// let budget = WaveBudget::new(4 << 20, 16).with_max_gap_bytes(1024);
    /// for wave in file.plan_waves(groups, &[id], budget) {
    ///     let wave = wave?;
    ///     for mut rows in wave.decode_with(&pool, fetch, &DecodeOptions::default()).await? {
    ///         let ids = rows.read::<Vec<i64>>(id)?;
    ///         # let _ = ids;
    ///     }
    /// }
    /// # Ok(()) }
    /// ```
    ///
    /// The limits cover compressed fetch bytes and range count after merging nearby
    /// chunks within each group. Gap bytes count toward both the byte limit and the
    /// pool. An indivisible group exceeding either limit travels alone. Check
    /// `wave.is_oversized()` before fetching if the transport has a hard limit.
    /// `decode_with` reserves the entire wave before I/O and returns an error if
    /// the pool cannot admit it. Use smaller waves when decode memory is tight.
    pub fn plan_waves<'f>(
        &'f self,
        row_groups: impl IntoIterator<Item = usize>,
        leaves: &[usize],
        budget: WaveBudget,
    ) -> impl Iterator<Item = Result<RowGroupWave<'f>, ParquetError>> {
        let mut groups = row_groups.into_iter().fuse();
        let mut pending = None;
        let mut ranges = Vec::new();
        let mut failed = false;
        std::iter::from_fn(move || {
            if failed {
                return None;
            }
            let mut wave = RowGroupWave {
                plans: Vec::new(),
                range_ends: Vec::new(),
                ranges: Vec::new(),
                fetch_bytes: 0,
                gap_bytes: 0,
                oversized: false,
            };
            loop {
                let next = pending
                    .take()
                    .or_else(|| groups.next().map(|rg| self.plan(rg, leaves)));
                let plan = match next {
                    None => break,
                    Some(Ok(plan)) => plan,
                    Some(Err(err)) if wave.plans.is_empty() => {
                        failed = true;
                        return Some(Err(err));
                    }
                    Some(Err(err)) => {
                        pending = Some(Err(err));
                        break;
                    }
                };
                let start = wave.ranges.len();
                ranges.clear();
                ranges.extend(plan.ranges().filter(|r| !r.is_empty()));

                let gaps = coalesce(&mut ranges, budget.max_gap_bytes);
                // Disjoint intervals within one file cannot sum to more than file_len.
                let bytes = ranges.iter().map(|r| r.len()).sum::<u64>();
                let exceeds = bytes > budget.max_wave_bytes - wave.fetch_bytes
                    || ranges.len() > budget.max_ranges_per_wave - start;
                if !wave.plans.is_empty() && (exceeds || bytes == 0) {
                    pending = Some(Ok(plan));
                    break;
                }
                wave.fetch_bytes += bytes;
                wave.gap_bytes += gaps;
                wave.ranges.append(&mut ranges);
                wave.range_ends.push(wave.ranges.len());
                wave.oversized = exceeds;
                wave.plans.push(plan);
                if exceeds
                    || bytes == 0
                    || wave.fetch_bytes == budget.max_wave_bytes
                    || wave.ranges.len() == budget.max_ranges_per_wave
                {
                    break;
                }
            }
            (!wave.plans.is_empty()).then_some(Ok(wave))
        })
    }
}

// Sort by physical offset, independent of projection/schema order.
fn coalesce(ranges: &mut Vec<ByteRange>, max_gap: u64) -> u64 {
    ranges.sort_unstable_by_key(|r| r.start());
    let mut gaps = 0;
    ranges.dedup_by(|next, prev| {
        let gap = next.start().saturating_sub(prev.end());
        if gap > max_gap {
            return false;
        }
        gaps += gap;
        *prev =
            ByteRange::from_start_end(prev.start(), prev.end().max(next.end())).unwrap_or(*prev);
        true
    });
    gaps
}

impl<'f> RowGroupWave<'f> {
    /// Checked plans with the original, unmerged leaf ranges.
    pub fn plans(&self) -> &[RowGroupPlan<'f>] {
        &self.plans
    }

    /// Nonempty fetch ranges in group order, then physical offset order.
    pub fn ranges(&self) -> &[ByteRange] {
        &self.ranges
    }

    /// Total requested bytes, including any gaps.
    pub fn fetch_bytes(&self) -> u64 {
        self.fetch_bytes
    }

    /// Whether the only group in this wave exceeds a configured limit.
    pub fn is_oversized(&self) -> bool {
        self.oversized
    }

    /// Admit all plans and gap bytes before issuing one fetch, then decode in
    /// input order. The callback contract matches [`AdmittedRowGroup::decode_with`].
    /// No callback for a zero-byte wave. Drop outputs to release their reservations.
    pub async fn decode_with<B, E, F, Fut>(
        self,
        pool: &dyn MemoryPool,
        fetch: F,
        opts: &DecodeOptions<'_>,
    ) -> Result<Vec<DecodedRowGroup>, ReadError<E>>
    where
        B: AsRef<[u8]>,
        F: FnOnce(Vec<Range<u64>>) -> Fut,
        Fut: Future<Output = Result<Vec<B>, E>>,
    {
        check_cancel(opts.cancel)?;
        let admitted = self
            .plans
            .into_iter()
            .map(|p| p.admit(pool))
            .collect::<Result<Vec<_>, _>>()?;
        let _gaps = if self.gap_bytes > 0 {
            Some(Reservation::reserve(pool, self.gap_bytes).map_err(ParquetError::from)?)
        } else {
            None
        };
        let buffers = if self.ranges.is_empty() {
            Vec::new()
        } else {
            fetch(self.ranges.iter().copied().map(Into::into).collect())
                .await
                .map_err(ReadError::Fetch)?
        };
        check_cancel(opts.cancel)?;
        if buffers.len() != self.ranges.len() {
            return Err(wave_count_error(self.ranges.len(), buffers.len()).into());
        }
        for (bytes, &range) in buffers.iter().zip(&self.ranges) {
            check_fetched_len(bytes.as_ref().len(), range)?;
        }
        let mut start = 0;
        let mut decoded = Vec::with_capacity(admitted.len());
        for (group, end) in admitted.into_iter().zip(self.range_ends) {
            let ranges = &self.ranges[start..end];
            let chunks = group
                .ranges()
                .map(|chunk| {
                    if chunk.is_empty() {
                        return Ok(&[][..]);
                    }
                    let i = ranges.partition_point(|r| r.end() <= chunk.start());
                    let offset = chunk.start() - ranges[i].start();
                    ByteRange::from_offset_len(offset, chunk.len())
                        .and_then(|r| r.slice(buffers[start + i].as_ref()))
                        .ok_or_else(|| ParquetError::invalid("chunk outside fetched range".into()))
                })
                .collect::<Result<Vec<_>, _>>()?;
            decoded.push(group.decode(&chunks, opts)?);
            start = end;
        }
        Ok(decoded)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coalescing_sorts_counts_only_real_gaps_and_handles_end_of_file() {
        let r = |start, end| ByteRange::from_start_end(start, end).unwrap();
        let mut ranges = vec![
            r(13, 16),
            r(6, 10),
            r(4, 8),
            r(5, 7),
            r(10, 11),
            r(u64::MAX - 1, u64::MAX),
        ];
        assert_eq!(coalesce(&mut ranges, 2), 2);
        assert_eq!(ranges, [r(4, 16), r(u64::MAX - 1, u64::MAX)]);
        assert_eq!(coalesce(&mut ranges, u64::MAX), u64::MAX - 17);
        assert_eq!(ranges, [r(4, u64::MAX)]);
    }
}
