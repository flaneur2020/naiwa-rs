//! One VRAM allocation carved into ranges: the foundation of lending the expert cache's memory
//! to the prefill stream.
//!
//! Component layout:
//! - [`Slab`]: bump-allocated single VRAM allocation with re-viewable byte ranges (`QCudaStorage::borrow_from`).
//! - [`layout`]: offset-to-range map ([`Layout`], [`Range`]) for loan span arithmetic.
//! - [`borrow_gate`]: [`BorrowGate`] coordinating slot fills against prefill-stream borrows.

mod borrow_gate;
mod layout;

pub(crate) use borrow_gate::BorrowGate;
pub(crate) use layout::Layout;
#[allow(unused_imports)]
pub(crate) use layout::Range;

use std::sync::Mutex;

use candle_core::quantized::cuda::QCudaStorage;
use candle_core::quantized::GgmlDType;
use candle_core::Device;

/// One VRAM allocation, handed out as byte ranges.
///
/// Every expert-cache bank is a range of this slab instead of its own `cudaMalloc`, which is what
/// makes the memory *lendable*: a run of the slab can later be re-viewed by the prefill stream,
/// and the banks that overlap it are the ones whose slots get emptied to make room.
///
/// The ranges are a bump allocation, never freed: the cache's shape does not change after load,
/// so there is nothing to reclaim, and a bump cursor keeps a layer's bank contiguous - which is
/// the property the kernels and the borrow both need.
///
/// The layout is recorded as each range is carved ([`Layout`]), because the loan addresses the
/// slab by **byte offset** and has to know which banks a range covers: strata's `slot_offsets`,
/// which its cache keeps for exactly this (`expert_cache.cpp:561-583`).
pub(crate) struct Slab {
    storage: QCudaStorage,
    cursor: Mutex<usize>,
    layout: Mutex<Layout>,
    bytes: usize,
}

impl Slab {
    /// Whether the provider carves banks from a slab at all. **On by default**: the cache's bytes
    /// are otherwise a pile of separate `cudaMalloc`s and nothing can be lent from them.
    /// `NAIWA_CACHE_SLAB=0` turns it off (probe: the pre-M33 layout, one allocation per bank).
    pub(crate) fn enabled() -> bool {
        crate::config::runtime().cache_slab
    }

    /// Allocate `bytes` of VRAM. The slab's own dtype is irrelevant - `F32` has a block size of
    /// one, so the element count is a byte count and every range re-views the bytes with its own
    /// quantised type.
    pub(crate) fn new(device: &Device, bytes: usize) -> candle_core::Result<Self> {
        let dev = device
            .as_cuda_device()
            .map_err(|e| candle_core::Error::Msg(format!("slab needs a CUDA device: {e}")))?;
        let storage = QCudaStorage::zeros(dev, bytes / 4, GgmlDType::F32)?;
        let bytes = storage.storage_size_in_bytes();
        Ok(Self {
            storage,
            cursor: Mutex::new(0),
            layout: Mutex::new(Layout::default()),
            bytes,
        })
    }

    pub(crate) fn bytes(&self) -> usize {
        self.bytes
    }

    pub(crate) fn used(&self) -> usize {
        *self.cursor.lock().unwrap()
    }

    /// What has been carved so far: the query side of [`Self::alloc`], for the loan's address
    /// arithmetic.
    pub(crate) fn layout(&self) -> std::sync::MutexGuard<'_, Layout> {
        self.layout.lock().unwrap()
    }

    /// Whether the prompt path borrows its layer buffers from the pool instead of holding VRAM of
    /// its own.
    ///
    /// **On by default again since M35 §16** (256-byte projection alignment fix in
    /// `borrow_buffers` resolved the single-chunk IQ3_XXS/IQ4_NL NaN defect). Read as a **value**
    /// (`NAIWA_PREFILL_BORROW=0` disables).
    pub(crate) fn borrowing() -> bool {
        crate::config::runtime().prefill_borrow
    }

    /// The slab's device pointer: the borrow ranges are `[base, base + end)`.
    pub(crate) fn base(&self) -> candle_core::Result<u64> {
        Ok(self.storage.device_ptr()? as u64)
    }

    /// A range at `offset` of `el_count` elements at `dtype`, for a buffer that reuses the low
    /// end of the slab instead of taking VRAM of its own. Unlike [`Self::alloc`] this does not
    /// advance the cursor: the range is already owned by whichever cache banks were carved first,
    /// and the caller empties those slots.
    pub(crate) fn borrow_at(
        &self,
        offset: usize,
        el_count: usize,
        dtype: GgmlDType,
        device: &Device,
    ) -> candle_core::Result<QCudaStorage> {
        let dev = device
            .as_cuda_device()
            .map_err(|e| candle_core::Error::Msg(format!("slab needs a CUDA device: {e}")))?;
        QCudaStorage::borrow_from(&self.storage, offset, el_count, dtype, dev)
    }

    /// A range of `el_count` elements at `dtype`, or `None` when the slab is full.
    pub(crate) fn alloc(
        &self,
        el_count: usize,
        dtype: GgmlDType,
        device: &Device,
    ) -> candle_core::Result<Option<QCudaStorage>> {
        let dev = device
            .as_cuda_device()
            .map_err(|e| candle_core::Error::Msg(format!("slab needs a CUDA device: {e}")))?;
        let mut cursor = self.cursor.lock().unwrap();
        // `borrow_from` pads the range the same way `zeros` does, so ask it for the range and roll back on failure.
        match QCudaStorage::borrow_from(&self.storage, *cursor, el_count, dtype, dev) {
            Ok(storage) => {
                let offset = *cursor;
                *cursor += storage.allocated_bytes();
                drop(cursor);
                self.layout
                    .lock()
                    .unwrap()
                    .push(offset, storage.allocated_bytes());
                Ok(Some(storage))
            }
            Err(_) => Ok(None),
        }
    }
}

#[cfg(test)]
mod tests {
    use candle_core::quantized::cuda::QCudaStorage;
    use candle_core::quantized::{GgmlDType, QStorage};
    use candle_core::Device;

    /// `NAIWA_SLAB_DBG=1 cargo test --release --features cuda -- --ignored --test-threads=1 slab::`
    ///
    /// Checks the three things the borrow relies on: the range starts at its offset, a borrowed
    /// range is a *view* (dropping it does not free the slab), and two ranges can be read as
    /// different quantised types.
    #[test]
    #[ignore = "needs a CUDA device; run with --ignored --test-threads=1"]
    fn a_borrowed_range_is_a_view_of_the_slab() {
        let device = Device::new_cuda(0).expect("cuda");
        let dev = device.as_cuda_device().expect("cuda device");
        // 16 MiB of bytes, allocated as F32 elements (block size 1, so el_count == bytes / 4).
        let bytes = 16 << 20;
        let slab = QCudaStorage::zeros(dev, bytes / 4, GgmlDType::F32).expect("slab");
        let base = slab.device_ptr().expect("slab ptr");

        let a = QCudaStorage::borrow_from(&slab, 0, 1 << 20, GgmlDType::IQ3_S, dev).expect("a");
        let b =
            QCudaStorage::borrow_from(&slab, 1 << 20, 2 << 20, GgmlDType::IQ4XS, dev).expect("b");
        assert_eq!(
            a.device_ptr().unwrap() as usize,
            base as usize,
            "the first range starts at the slab"
        );
        assert_eq!(
            b.device_ptr().unwrap() as usize,
            base as usize + (1 << 20),
            "the second starts at its offset"
        );
        assert!(
            a.storage_size_in_bytes() <= 1 << 20,
            "a's bytes stay inside its range"
        );
        assert!(b.storage_size_in_bytes() <= 2 << 20);

        drop(a);
        drop(b);
        let c = QCudaStorage::borrow_from(&slab, 1 << 20, 2 << 20, GgmlDType::IQ3_XXS, dev)
            .expect("c");
        assert_eq!(c.device_ptr().unwrap() as usize, base as usize + (1 << 20));
        assert_eq!(slab.storage_size_in_bytes(), bytes);

        match QStorage::Cuda(slab) {
            QStorage::Cuda(s) => assert_eq!(s.storage_size_in_bytes(), bytes),
            _ => unreachable!(),
        }
    }
}
