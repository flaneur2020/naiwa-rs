//! Lazily-allocated pageable host-RAM arena for 4-token interleaved KV pages.

/// Host-RAM paged KV arena backed by lazily-allocated 8 MiB slabs of normal pageable memory
/// (zero `mlock` cap, scales transparently from 4K to 256K+ context lengths).
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) struct HostKvArena {
    slabs: Vec<Option<Vec<u8>>>,
    page_bytes: usize,
}

#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
impl HostKvArena {
    const SLAB_PAGES: usize = 1024;

    pub(crate) fn new(page_bytes: usize) -> Self {
        Self {
            slabs: Vec::new(),
            page_bytes,
        }
    }

    pub(crate) fn ensure_page_mut(&mut self, page_id: usize) -> &mut [u8] {
        let slab_idx = page_id / Self::SLAB_PAGES;
        let off = (page_id % Self::SLAB_PAGES) * self.page_bytes;
        if slab_idx >= self.slabs.len() {
            self.slabs.resize_with(slab_idx + 1, || None);
        }
        let slab = self.slabs[slab_idx]
            .get_or_insert_with(|| vec![0u8; Self::SLAB_PAGES * self.page_bytes]);
        &mut slab[off..off + self.page_bytes]
    }

    pub(crate) fn get_page(&self, page_id: usize) -> Option<&[u8]> {
        let slab_idx = page_id / Self::SLAB_PAGES;
        let off = (page_id % Self::SLAB_PAGES) * self.page_bytes;
        let slab = self.slabs.get(slab_idx)?.as_ref()?;
        Some(&slab[off..off + self.page_bytes])
    }

    #[allow(dead_code)]
    pub(crate) fn allocated_bytes(&self) -> usize {
        self.slabs
            .iter()
            .filter_map(|s| s.as_ref().map(Vec::len))
            .sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arena_allocates_slabs_lazily_and_round_trips_pages() {
        let mut arena = HostKvArena::new(64);
        assert_eq!(arena.allocated_bytes(), 0);
        assert!(arena.get_page(0).is_none());

        arena.ensure_page_mut(5).fill(0xAB);
        assert_eq!(arena.allocated_bytes(), 1024 * 64);
        assert_eq!(arena.get_page(5).unwrap(), &[0xAB; 64]);
        assert!(arena.get_page(2050).is_none());

        arena.ensure_page_mut(2050).fill(0xCD);
        // Slab 1 (pages 1024..2048) remains unallocated!
        assert_eq!(arena.allocated_bytes(), 2 * 1024 * 64);
        assert_eq!(arena.get_page(2050).unwrap(), &[0xCD; 64]);
        assert!(arena.get_page(1500).is_none());
    }
}
