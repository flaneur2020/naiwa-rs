//! General resident-slot page table with CLOCK second-chance eviction, O(1) pin epochs,
//! host-mirror tracking, miss-streak filtering, and dirty-patch batching.
//!
//! Pure host-side directory (zero CUDA/tensor dependency) used by device-backed paged pools
//! (such as sparse KV offloading) to map logical `page_id`s onto a bounded set of resident slots.

/// Resident-slot directory mapping logical page IDs to `[0, num_slots)` (or `-1` = host-only).
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) struct PageSlotTable {
    num_slots: usize,
    /// Authoritative host mirror of the device page table (`-1` = absent, `>= 0` = resident slot).
    host_slot_of: Vec<i32>,
    /// Which logical `page_id` occupies slot `s` (`-1` = free).
    slot_owner: Vec<i32>,
    /// CLOCK second-chance reference bits per resident slot.
    slot_ref: Vec<u8>,
    /// Pin epoch per slot; slots with `slot_pin_epoch[s] == pin_epoch` cannot be evicted.
    slot_pin_epoch: Vec<u32>,
    pin_epoch: u32,
    /// Free resident slot stack.
    free_slots: Vec<usize>,
    /// CLOCK eviction hand.
    clock_hand: usize,
    /// Whether `page_id` has an up-to-date copy in its host backing store.
    page_in_host: Vec<bool>,
    /// Consecutive miss counter per logical page (for N-hit admission/promotion filters).
    miss_streak: Vec<u8>,
    /// Logical `page_id`s whose `host_slot_of[pid]` changed since the last device sync.
    dirty_pages: Vec<i32>,
}

#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
impl PageSlotTable {
    pub(crate) fn new(num_slots: usize, initial_pages: usize) -> Self {
        Self {
            num_slots,
            host_slot_of: vec![-1i32; initial_pages],
            slot_owner: vec![-1i32; num_slots],
            slot_ref: vec![0u8; num_slots],
            slot_pin_epoch: vec![0u32; num_slots],
            pin_epoch: 1,
            free_slots: (0..num_slots).rev().collect(),
            clock_hand: 0,
            page_in_host: vec![false; initial_pages],
            miss_streak: vec![0u8; initial_pages],
            dirty_pages: Vec::new(),
        }
    }

    #[inline]
    pub(crate) fn num_slots(&self) -> usize {
        self.num_slots
    }

    #[inline]
    pub(crate) fn has_free_slots(&self) -> bool {
        !self.free_slots.is_empty()
    }

    #[inline]
    pub(crate) fn free_slot_count(&self) -> usize {
        self.free_slots.len()
    }

    #[inline]
    pub(crate) fn host_slot_table(&self) -> &[i32] {
        &self.host_slot_of
    }

    #[inline]
    pub(crate) fn slot_of(&self, page_id: usize) -> Option<usize> {
        let &s = self.host_slot_of.get(page_id)?;
        (s >= 0).then_some(s as usize)
    }

    #[inline]
    pub(crate) fn is_mirrored(&self, page_id: usize) -> bool {
        self.page_in_host.get(page_id).copied().unwrap_or(false)
    }

    #[inline]
    pub(crate) fn mark_mirrored(&mut self, page_id: usize) {
        if let Some(flag) = self.page_in_host.get_mut(page_id) {
            *flag = true;
        }
    }

    /// Grow page-indexed metadata to cover at least `needed_pages`.
    /// Returns `true` when the table grew (and clears `dirty_pages` because the caller must
    /// upload the entire resized `host_slot_table()` to the device).
    pub(crate) fn ensure_capacity(&mut self, needed_pages: usize) -> bool {
        if needed_pages <= self.host_slot_of.len() {
            return false;
        }
        let new_cap = (self.host_slot_of.len() * 2)
            .max(needed_pages)
            .next_multiple_of(1024);
        self.host_slot_of.resize(new_cap, -1);
        self.page_in_host.resize(new_cap, false);
        self.miss_streak.resize(new_cap, 0);
        self.dirty_pages.clear();
        true
    }

    /// Advance the pin epoch in O(1), unpinning all previously pinned slots.
    pub(crate) fn next_pin_epoch(&mut self) -> u32 {
        self.pin_epoch = self.pin_epoch.wrapping_add(1);
        if self.pin_epoch == 0 {
            self.slot_pin_epoch.fill(0);
            self.pin_epoch = 1;
        }
        self.pin_epoch
    }

    /// Pin `page_id`'s resident slot (if any) for the current epoch and mark it referenced.
    #[inline]
    pub(crate) fn pin_page(&mut self, page_id: usize) {
        if let Some(s) = self.slot_of(page_id) {
            self.pin_slot(s);
        }
    }

    /// Pin resident `slot` for the current epoch and mark it referenced.
    #[inline]
    pub(crate) fn pin_slot(&mut self, slot: usize) {
        self.slot_pin_epoch[slot] = self.pin_epoch;
        self.slot_ref[slot] = 1;
    }

    /// Clear `slot`'s pin so it is immediately eligible for eviction on subsequent passes.
    #[inline]
    pub(crate) fn unpin_slot(&mut self, slot: usize) {
        self.slot_pin_epoch[slot] = 0;
    }

    /// Increment `page_id`'s consecutive miss counter if it is in-bounds and not resident.
    /// Returns the new streak, or `None` if already resident or out of bounds.
    #[inline]
    pub(crate) fn record_miss(&mut self, page_id: usize) -> Option<u8> {
        if page_id >= self.miss_streak.len() || self.host_slot_of[page_id] >= 0 {
            return None;
        }
        let streak = self.miss_streak[page_id].saturating_add(1);
        self.miss_streak[page_id] = streak;
        Some(streak)
    }

    /// Acquire a resident slot: pops from `free_slots` first, otherwise runs CLOCK second-chance
    /// eviction over unpinned slots (optionally requiring `page_in_host[owner] == true`).
    ///
    /// Returns `Some((slot, evicted_page_id))` or `None` if no eligible slot exists.
    pub(crate) fn acquire_slot(
        &mut self,
        allow_evict_unmirrored: bool,
    ) -> Option<(usize, Option<usize>)> {
        if let Some(s) = self.free_slots.pop() {
            return Some((s, None));
        }
        let n = self.num_slots;
        if n == 0 {
            return None;
        }
        for _ in 0..(2 * n) {
            let s = self.clock_hand;
            self.clock_hand = (s + 1) % n;
            if self.slot_pin_epoch[s] == self.pin_epoch {
                continue;
            }
            let owner = self.slot_owner[s];
            if owner < 0 {
                return Some((s, None));
            }
            let owner_u = owner as usize;
            if !allow_evict_unmirrored && !self.page_in_host[owner_u] {
                continue;
            }
            if self.slot_ref[s] != 0 {
                self.slot_ref[s] = 0;
                continue;
            }
            self.host_slot_of[owner_u] = -1;
            self.dirty_pages.push(owner);
            self.slot_owner[s] = -1;
            return Some((s, Some(owner_u)));
        }
        None
    }

    /// Bind `page_id` to `slot`, pinning it for the current epoch and queuing a device patch.
    pub(crate) fn bind_slot(&mut self, page_id: usize, slot: usize) {
        self.host_slot_of[page_id] = slot as i32;
        self.slot_owner[slot] = page_id as i32;
        self.slot_ref[slot] = 1;
        self.slot_pin_epoch[slot] = self.pin_epoch;
        self.miss_streak[page_id] = 0;
        self.dirty_pages.push(page_id as i32);
    }

    /// Detach `page_id` from its resident slot (if any), returning that slot to `free_slots`.
    pub(crate) fn detach_page(&mut self, page_id: usize) {
        if let Some(su) = self.slot_of(page_id) {
            self.host_slot_of[page_id] = -1;
            self.dirty_pages.push(page_id as i32);
            self.slot_owner[su] = -1;
            self.slot_ref[su] = 0;
            self.slot_pin_epoch[su] = 0;
            self.free_slots.push(su);
        }
    }

    /// Invalidate logical pages `[start_page, start_page + count)`: detach any resident slots
    /// and clear host-mirror / miss-streak state.
    pub(crate) fn invalidate_pages(&mut self, start_page: usize, count: usize) {
        let end = (start_page + count).min(self.host_slot_of.len());
        for pid in start_page..end {
            self.detach_page(pid);
            self.page_in_host[pid] = false;
            self.miss_streak[pid] = 0;
        }
    }

    /// Detach any stale resident slot for `page_id` and mark its host backing copy valid.
    pub(crate) fn reset_for_restore(&mut self, page_id: usize) {
        self.detach_page(page_id);
        self.page_in_host[page_id] = true;
        self.miss_streak[page_id] = 0;
    }

    /// Deduplicate pending dirty page IDs in-place so parallel device patch kernels never have
    /// duplicate-target write races, and return `(dirty_page_ids, host_slot_table)`.
    pub(crate) fn dedup_dirty_with_table(&mut self) -> (&[i32], &[i32]) {
        self.dirty_pages.sort_unstable();
        self.dirty_pages.dedup();
        (&self.dirty_pages, &self.host_slot_of)
    }

    #[cfg(test)]
    pub(crate) fn dedup_dirty(&mut self) -> &[i32] {
        self.dedup_dirty_with_table().0
    }

    #[inline]
    pub(crate) fn clear_dirty(&mut self) {
        self.dirty_pages.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::PageSlotTable;

    #[test]
    fn clock_eviction_respects_pins_mirrors_and_second_chance() {
        let mut t = PageSlotTable::new(3, 16);
        assert!(t.has_free_slots());

        // Fill all 3 slots in epoch 1 (all pinned in epoch 1).
        for pid in 0..3 {
            let (s, ev) = t.acquire_slot(false).unwrap();
            assert_eq!(ev, None);
            t.bind_slot(pid, s);
            t.mark_mirrored(pid);
        }
        assert!(!t.has_free_slots());
        // Everything is pinned in epoch 1 -> cannot evict.
        assert_eq!(t.acquire_slot(true), None);

        // Advance to epoch 2 and re-pin only page 0 (slot 0).
        t.next_pin_epoch();
        t.pin_page(0);
        // Mark page 1 unmirrored by invalidating & rebinding page 1 without mark_mirrored.
        t.invalidate_pages(1, 1);
        let (s1, ev) = t.acquire_slot(false).unwrap();
        assert_eq!(ev, None);
        t.bind_slot(1, s1);
        t.unpin_slot(s1);
        // Now slot 0 is pinned (page 0), slot 1 is unmirrored (page 1), slot 2 is mirrored (page 2).
        // With allow_evict_unmirrored=false, only page 2 is eligible (after CLOCK clears its ref bit).
        let (ev_slot, ev_pid) = t.acquire_slot(false).unwrap();
        assert_eq!(ev_pid, Some(2));
        assert_eq!(t.slot_of(2), None);
        t.bind_slot(9, ev_slot);
        t.mark_mirrored(9);
        assert_eq!(t.slot_of(9), Some(ev_slot));
        assert_eq!(t.slot_of(0), Some(0));

        // Dirty list deduplicates repeated updates to the same page.
        t.invalidate_pages(9, 1);
        let dirty = t.dedup_dirty().to_vec();
        assert!(dirty.windows(2).all(|w| w[0] < w[1]));
        t.clear_dirty();
        assert!(t.dedup_dirty().is_empty());
    }

    #[test]
    fn miss_streak_and_resize_behave_consistently() {
        let mut t = PageSlotTable::new(2, 8);
        assert_eq!(t.record_miss(3), Some(1));
        assert_eq!(t.record_miss(3), Some(2));

        // Binding page 3 resets streak and makes record_miss return None.
        let (s, _) = t.acquire_slot(false).unwrap();
        t.bind_slot(3, s);
        assert_eq!(t.record_miss(3), None);

        // Resizing grows capacity and clears pending dirty list (full upload path).
        assert!(!t.ensure_capacity(8));
        assert!(t.ensure_capacity(20));
        assert!(t.host_slot_table().len() >= 1024);
        assert!(t.dedup_dirty().is_empty());
        assert_eq!(t.slot_of(3), Some(s));
    }
}
