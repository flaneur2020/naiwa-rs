//! Device VRAM pool inspection (`free_bytes`) and trimming (`trim_device_pool`).

#[cfg(feature = "cuda")]
mod cuda {
    use candle_core::cuda::cudarc::driver::sys;
    use candle_core::{Device, Error, Result};

    use crate::transport::pinned::cu_check;

    /// Free device bytes (the driver's view, after any pool trim).
    pub fn free_bytes(device: &Device) -> Option<usize> {
        let Device::Cuda(dev) = device else {
            return None;
        };
        let stream = dev.cuda_stream();
        stream.context().mem_get_info().ok().map(|(free, _)| free)
    }

    /// Return this device's unused stream-ordered memory pool blocks to the CUDA driver.
    ///
    /// Synchronizes the **context** first (not just candle's stream) because `cuMemFreeAsync` runs
    /// on cudarc's dealloc stream, then trims both the default and active device memory pools.
    pub fn trim_device_pool(device: &Device) -> Result<()> {
        let Device::Cuda(dev) = device else {
            return Ok(());
        };
        let stream = dev.cuda_stream();
        let context = stream.context();
        context.synchronize().map_err(Error::wrap)?;
        let dev = context.ordinal() as i32;
        let mut pools: [sys::CUmemoryPool; 2] = [std::ptr::null_mut(); 2];
        // SAFETY: `context` is live and bound to this device; both handles are owned by CUDA.
        cu_check(
            unsafe { sys::cuDeviceGetDefaultMemPool(&mut pools[0], dev) },
            "cuDeviceGetDefaultMemPool",
        )?;
        cu_check(
            unsafe { sys::cuDeviceGetMemPool(&mut pools[1], dev) },
            "cuDeviceGetMemPool",
        )?;
        for pool in pools {
            if pool.is_null() {
                continue;
            }
            // SAFETY: live pool of this context; the caller synchronized, so no block is in use.
            cu_check(unsafe { sys::cuMemPoolTrimTo(pool, 0) }, "cuMemPoolTrimTo")?;
        }
        Ok(())
    }
}

#[cfg(feature = "cuda")]
pub use cuda::{free_bytes, trim_device_pool};

#[cfg(not(feature = "cuda"))]
pub fn free_bytes(_device: &candle_core::Device) -> Option<usize> {
    None
}

#[cfg(not(feature = "cuda"))]
pub fn trim_device_pool(_device: &candle_core::Device) -> candle_core::Result<()> {
    Ok(())
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use super::trim_device_pool;

    #[test]
    fn pool_trim_returns_freed_tensors() {
        use candle_core::quantized::cuda::QCudaStorage;
        use candle_core::quantized::{QStorage, QTensor};
        let Ok(dev) = candle_core::Device::new_cuda(0) else {
            return;
        };
        let candle_core::Device::Cuda(cdev) = &dev else {
            return;
        };
        let free = |d: &candle_core::Device| -> usize {
            let c = d.as_cuda_device().unwrap().cuda_stream().context().clone();
            c.mem_get_info().unwrap().0
        };
        let bytes = 400 << 20;
        let t = {
            let s = QCudaStorage::zeros(cdev, bytes / 2, candle_core::quantized::GgmlDType::F16)
                .unwrap();
            QTensor::new(QStorage::Cuda(s), (bytes / 2,)).unwrap()
        };
        let held = free(&dev);
        drop(t);
        trim_device_pool(&dev).unwrap();
        let after = free(&dev);
        assert!(
            after.saturating_sub(held) >= bytes * 3 / 4,
            "trim returned {:.0} MiB of the {:.0} MiB tensor",
            after.saturating_sub(held) as f64 / (1u64 << 20) as f64,
            bytes as f64 / (1u64 << 20) as f64,
        );
    }
}
