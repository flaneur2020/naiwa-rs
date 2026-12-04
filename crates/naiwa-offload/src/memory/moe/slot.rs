//! Slot storage, quantized bank views (`SlotMemory`), and per-layer slot state for the MoE cache.

use std::sync::Arc;

use candle_core::quantized::QTensor;
use parking_lot::{ArcRwLockReadGuard, RawRwLock, RwLock};

#[cfg(not(feature = "cuda"))]
use crate::transport::DmaEngine;
use crate::transport::Fence;

/// Shared handle to a [`SlotBuf`] synchronized by an `RwLock` (multiple concurrent GPU readers,
/// exclusive writer before DMA overwrite or slab loan).
pub(crate) type SlotHandle = Arc<RwLock<SlotBuf>>;

/// Owned reader lease on a [`SlotBuf`]; prevents any writer from overwriting the slot's VRAM
/// until the reader has queued its kernels, recorded its [`Fence`], and dropped this lease.
pub(crate) type SlotRead = ArcRwLockReadGuard<RawRwLock, SlotBuf>;

#[cfg(feature = "cuda")]
mod cuda_slot {
    use std::sync::Arc;

    use candle_core::cuda::cudarc::driver::sys;
    use candle_core::quantized::cuda::QCudaStorage;
    use candle_core::quantized::{QStorage, QTensor};
    use candle_core::{Device, Error, Result, Shape};

    use crate::transport::{DmaEngine, DmaTask};

    /// One expert projection's device memory, overwritten in place over a [`CopyStream`].
    pub(crate) struct SlotMemory {
        tensor: Arc<QTensor>,
        /// The slot's storage, kept so a sub-range of it can be viewed without a copy via
        /// `QCudaStorage::borrow_from`. `None` when the slot's last bytes land in row padding.
        storage: Option<QCudaStorage>,
        ptr: sys::CUdeviceptr,
        len: usize,
    }

    impl SlotMemory {
        #[inline]
        pub(crate) fn tensor(&self) -> &Arc<QTensor> {
            &self.tensor
        }

        /// The expert's first byte on the device: what a borrow range is compared against.
        #[inline]
        pub(crate) fn ptr(&self) -> sys::CUdeviceptr {
            self.ptr
        }

        #[inline]
        pub(crate) fn len(&self) -> usize {
            self.len
        }

        /// Queue an async H2D upload of `src` into this slot's device memory on `dma`.
        ///
        /// # Safety
        /// `src` must be page-locked and live until `dma` completes.
        #[inline]
        pub(crate) unsafe fn upload_async(
            &self,
            dma: &DmaEngine,
            src: &[u8],
            exact: bool,
        ) -> Result<()> {
            let bad = if exact {
                src.len() != self.len
            } else {
                src.len() > self.len
            };
            if bad {
                candle_core::bail!(
                    "slot upload of {} bytes into a {}-byte slot",
                    src.len(),
                    self.len
                );
            }
            dma.submit(DmaTask::H2d {
                dst: self.ptr,
                src: src.as_ptr(),
                bytes: src.len(),
            })
        }

        /// A zero-copy view of `el_count` elements at `byte_offset` inside this slot's bytes.
        pub(crate) fn sub_view(
            &self,
            byte_offset: usize,
            el_count: usize,
            shape: Shape,
            dev: &candle_core::CudaDevice,
        ) -> Result<QTensor> {
            let base = self
                .storage
                .as_ref()
                .ok_or_else(|| Error::Msg("this slot has no viewable storage".into()))?;
            let storage =
                QCudaStorage::borrow_from(base, byte_offset, el_count, self.tensor.dtype(), dev)?;
            QTensor::new(QStorage::Cuda(storage), shape)
        }

        /// Allocate standalone bank storage sized and typed from `stack` for `slots` experts.
        pub(crate) fn bank_storage(
            device: &Device,
            stack: &QTensor,
            slots: usize,
        ) -> Result<QCudaStorage> {
            let Device::Cuda(dev) = device else {
                candle_core::bail!("bank_storage on a non-CUDA device");
            };
            let dims = stack.shape().dims();
            let (n, k) = (dims[dims.len() - 2], dims[dims.len() - 1]);
            QCudaStorage::zeros(dev, slots * n * k, stack.dtype())
        }

        /// Assemble a `[slots, n, k]` bank tensor and per-slot `SlotMemory` views over `storage`
        /// (either standalone or carved from a `Slab`).
        pub(crate) fn bank_from_storage(
            device: &Device,
            stack: &QTensor,
            slots: usize,
            storage: QCudaStorage,
        ) -> Result<(Arc<QTensor>, Vec<Self>)> {
            let dims = stack.shape().dims();
            let (n, k) = (dims[dims.len() - 2], dims[dims.len() - 1]);
            let dtype = stack.dtype();
            let stride = n * (k / dtype.block_size()) * dtype.type_size();
            if storage.storage_size_in_bytes() < slots * stride {
                candle_core::bail!(
                    "bank of {slots} experts got {} bytes, needs {}",
                    storage.storage_size_in_bytes(),
                    slots * stride
                );
            }
            let base = storage.device_ptr()? as sys::CUdeviceptr;
            let views_storage = storage.clone();
            let dev = device.as_cuda_device()?;
            let tensor = Arc::new(QTensor::new(QStorage::Cuda(storage), (slots, n, k))?);
            let views = (0..slots)
                .map(|i| {
                    let storage =
                        QCudaStorage::borrow_from(&views_storage, i * stride, n * k, dtype, dev)
                            .ok();
                    Ok(Self {
                        tensor: Arc::clone(&tensor),
                        storage,
                        ptr: base + (i * stride) as sys::CUdeviceptr,
                        len: stride,
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            Ok((tensor, views))
        }

        /// Allocate standalone device memory shaped like the whole of `stack`.
        pub(crate) fn alloc_like(device: &Device, stack: &QTensor) -> Result<Self> {
            let Device::Cuda(dev) = device else {
                candle_core::bail!("alloc_like on a non-CUDA device");
            };
            let storage = QCudaStorage::zeros(dev, stack.shape().elem_count(), stack.dtype())?;
            Self::from_storage(stack, storage)
        }

        /// Build a `SlotMemory` over caller-provided storage (e.g. a slab borrow range).
        pub(crate) fn from_storage(stack: &QTensor, storage: QCudaStorage) -> Result<Self> {
            let len = storage.storage_size_in_bytes();
            let ptr = storage.device_ptr()? as sys::CUdeviceptr;
            let tensor = Arc::new(QTensor::new(
                QStorage::Cuda(storage.clone()),
                stack.shape().clone(),
            )?);
            Ok(Self {
                tensor,
                storage: Some(storage),
                ptr,
                len,
            })
        }
    }
}

#[cfg(feature = "cuda")]
pub(crate) use cuda_slot::SlotMemory;

#[cfg(not(feature = "cuda"))]
pub(crate) enum SlotMemory {}

#[cfg(not(feature = "cuda"))]
impl SlotMemory {
    pub(crate) fn tensor(&self) -> &Arc<QTensor> {
        match *self {}
    }

    pub(crate) fn ptr(&self) -> u64 {
        match *self {}
    }

    pub(crate) fn len(&self) -> usize {
        match *self {}
    }

    /// # Safety
    /// See the CUDA version.
    pub(crate) unsafe fn upload_async(
        &self,
        _dma: &DmaEngine,
        _src: &[u8],
        _exact: bool,
    ) -> candle_core::Result<()> {
        match *self {}
    }

    pub(crate) fn alloc_like(
        _device: &candle_core::Device,
        _stack: &QTensor,
    ) -> candle_core::Result<Self> {
        candle_core::bail!("SlotMemory::alloc_like requires cuda feature")
    }
}

/// One cache slot: reservation/published state, permanent storage, and LRU age.
pub(crate) struct Slot {
    /// Reserved (weights copying) or published expert; `None` = empty.
    pub(crate) expert: Option<usize>,
    /// Published contents. Readers acquire a [`SlotRead`] under the state lock, so a later fill
    /// waits on the `RwLock` until in-flight readers finish fencing and drop their leases.
    pub(crate) buf: Option<SlotHandle>,
    /// Copy-stream mode: the slot's permanent buffer; `None` while lent.
    pub(crate) storage: Arc<parking_lot::Mutex<Option<SlotHandle>>>,
    /// `tick` of the last decode hit or fill; drives LRU replacement.
    pub(crate) last_use: u64,
}

impl Slot {
    pub(crate) fn empty() -> Self {
        Self {
            expert: None,
            buf: None,
            storage: Arc::new(parking_lot::Mutex::new(None)),
            last_use: 0,
        }
    }
}

/// One expert's three projections.
#[derive(Clone)]
pub(crate) struct Projections {
    pub(crate) gate: Arc<QTensor>,
    pub(crate) up: Arc<QTensor>,
    pub(crate) down: Arc<QTensor>,
}

/// Slots `[first, first + len)` of a layer in copy-stream mode: one `[len, N, K]` device
/// allocation per projection, which the fused decode kernel indexes by `slot - first`.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) struct Bank {
    pub(crate) first: usize,
    pub(crate) proj: Projections,
}

/// The two legal ways a slot can hold an expert.
pub(crate) enum SlotData {
    /// Non-copy-stream mode: this slot owns a fresh per-expert QTensor set.
    Owned(Projections),
    /// Copy-stream mode: this slot is a view into a shared bank, overwritten in place.
    Banked {
        bank: Arc<Bank>,
        memory: [SlotMemory; 3],
    },
}

/// One slot's contents plus the read fence readers record after launching its kernels.
pub(crate) struct SlotBuf {
    pub(crate) data: SlotData,
    pub(crate) fence: Fence,
}

/// Bytes one expert of a **layer** takes on the device: the three projections, each in its own format.
pub(crate) fn slot_bytes_from_stack(
    stacks: &(Arc<QTensor>, Arc<QTensor>, Arc<QTensor>),
) -> Option<u64> {
    let gate = projection_bytes(&stacks.0)?;
    let up = projection_bytes(&stacks.1)?;
    let down = projection_bytes(&stacks.2)?;
    Some(gate + up + down)
}

/// One projection's bytes per expert.
fn projection_bytes(qt: &QTensor) -> Option<u64> {
    let dims = qt.shape().dims();
    if dims.len() < 2 {
        return None;
    }
    let (n, k) = (dims[dims.len() - 2], dims[dims.len() - 1]);
    let block_size = qt.dtype().block_size();
    if k % block_size != 0 {
        return None;
    }
    Some((n * (k / block_size) * qt.dtype().type_size()) as u64)
}

/// Slot-bytes estimate for a single expert from a `QTensor` stack.
#[cfg(test)]
pub(crate) fn slot_bytes_from_qtensor(qt: &QTensor) -> Option<u64> {
    let dims = qt.shape().dims();
    if dims.len() < 2 {
        return None;
    }
    let (n, k) = (dims[dims.len() - 2], dims[dims.len() - 1]);
    let block_size = qt.dtype().block_size();
    if k % block_size != 0 {
        return None;
    }
    let type_size = qt.dtype().type_size();
    Some((3 * n * (k / block_size) * type_size) as u64)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    use parking_lot::RwLock;

    #[test]
    fn writer_waits_for_slot_read_guards_to_drop() {
        let slot = Arc::new(RwLock::new(42u32));
        let r1 = RwLock::read_arc_recursive(&slot);
        let r2 = RwLock::read_arc_recursive(&slot);
        assert_eq!(*r1, 42);
        let writer_slot = Arc::clone(&slot);
        let start = Instant::now();
        let t = std::thread::spawn(move || {
            *writer_slot.write() = 99;
            start.elapsed()
        });
        std::thread::sleep(Duration::from_millis(20));
        drop((r1, r2));
        let waited = t.join().unwrap();
        assert!(waited >= Duration::from_millis(15));
        assert_eq!(*slot.read(), 99);
    }
}
