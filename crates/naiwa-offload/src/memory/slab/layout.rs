//! Offset-to-range layout map for bump-carved [`Slab`](super::Slab) allocations.

/// One carved range: where it starts and how many bytes it took.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Range {
    pub offset: usize,
    pub bytes: usize,
}

impl Range {
    pub(crate) fn end(&self) -> usize {
        self.offset + self.bytes
    }
}

/// The slab's map from byte offsets to the ranges carved there.
///
/// Ranges are pushed in allocation order, which is also offset order (a bump allocator), so "the
/// ranges a span covers" is a contiguous slice found by binary search. That is the whole query
/// the loan needs: which banks does `[from, end)` displace, so their slots can be emptied before
/// it and refilled after it.
#[derive(Default, Clone, Debug)]
pub(crate) struct Layout {
    ranges: Vec<Range>,
}

impl Layout {
    pub(super) fn push(&mut self, offset: usize, bytes: usize) {
        self.ranges.push(Range { offset, bytes });
    }

    /// Bytes carved so far: the end of the last range.
    pub(crate) fn end(&self) -> usize {
        self.ranges.last().map_or(0, |r| r.end())
    }

    pub(crate) fn count(&self) -> usize {
        self.ranges.len()
    }

    /// The ranges a span touches, in offset order.
    #[cfg(test)]
    pub(crate) fn overlapping(&self, from: usize, to: usize) -> &[Range] {
        let first = self.ranges.partition_point(|r| r.end() <= from);
        let rest = &self.ranges[first..];
        let n = rest.partition_point(|r| r.offset < to);
        &rest[..n]
    }

    /// The offset where a span of `bytes` ending at the end of the carved region starts, or
    /// `None` when the slab has not carved that much yet.
    #[cfg(test)]
    pub(crate) fn tail_start(&self, bytes: usize) -> Option<usize> {
        self.end().checked_sub(bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::Layout;

    /// The loan addresses the slab by byte offset, so the map from offsets to carved ranges is
    /// what says which banks a span displaces. Pure arithmetic - no device needed.
    #[test]
    fn the_layout_says_which_ranges_a_span_covers() {
        // Three layers' banks, the middle one bigger, exactly as the mixed-quant packs come.
        let mut layout = Layout::default();
        for (offset, bytes) in [(0usize, 48usize), (48, 52), (100, 40)] {
            layout.push(offset, bytes);
        }
        assert_eq!(layout.end(), 140);
        assert_eq!(layout.count(), 3);

        // A span inside one range touches only that range.
        let one = layout.overlapping(60, 90);
        assert_eq!(one.len(), 1);
        assert_eq!(one[0].offset, 48);
        // A span across a boundary touches both sides, in offset order.
        let two = layout.overlapping(40, 60);
        assert_eq!(two.iter().map(|r| r.offset).collect::<Vec<_>>(), vec![0, 48]);
        // The whole region is all of them.
        assert_eq!(layout.overlapping(0, 140).len(), 3);
        // A span that starts in a gap or past the end touches nothing.
        assert!(layout.overlapping(140, 200).is_empty());

        // The tail: `tail_start` is the offset a `bytes`-long loan ending at the carved end begins at.
        assert_eq!(layout.tail_start(40), Some(100));
        assert_eq!(layout.tail_start(140), Some(0));
        assert_eq!(
            layout.tail_start(141),
            None,
            "a loan bigger than the cache has no start"
        );
    }
}
