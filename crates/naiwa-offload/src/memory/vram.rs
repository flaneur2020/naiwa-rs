//! Device VRAM queries and CUDA stream-ordered memory pool trimming.

#[cfg(feature = "cuda")]
mod cuda {
    use candle_core::cuda::cudarc::driver::sys;
    use candle_core::{Device, Error, Result};

    fn cu_check(rc: sys::CUresult, ctx: &str) -> Result<()> {
        if rc == sys::CUresult::CUDA_SUCCESS {
            Ok(())
        } else {
            candle_core::bail!("CUDA driver error in {ctx}: {rc:?}")
        }
    }

    /// Free device bytes (the driver's view, after any pool trim).
    pub fn free_bytes(device: &Device) -> Option<usize> {
        let Device::Cuda(dev) = device else {
            return None;
        };
        dev.cuda_stream()
            .context()
            .mem_get_info()
            .ok()
            .map(|(free, _)| free)
    }

    /// Synchronize the CUDA context and trim both the default and active stream-ordered memory pools.
    pub fn trim_device_pool(device: &Device) -> Result<()> {
        let Device::Cuda(dev) = device else {
            return Ok(());
        };
        let context = dev.cuda_stream().context().clone();
        context.synchronize().map_err(Error::wrap)?;
        let ordinal = context.ordinal() as i32;
        let mut pools: [sys::CUmemoryPool; 2] = [std::ptr::null_mut(); 2];
        // SAFETY: `context` is live and synchronized; both pool handles are owned by CUDA.
        cu_check(
            unsafe { sys::cuDeviceGetDefaultMemPool(&mut pools[0], ordinal) },
            "cuDeviceGetDefaultMemPool",
        )?;
        cu_check(
            unsafe { sys::cuDeviceGetMemPool(&mut pools[1], ordinal) },
            "cuDeviceGetMemPool",
        )?;
        for pool in pools.into_iter().filter(|p| !p.is_null()) {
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
    use super::{free_bytes, trim_device_pool};

    #[test]
    fn pool_trim_returns_freed_tensors() {
        use candle_core::quantized::cuda::QCudaStorage;
        use candle_core::quantized::{GgmlDType, QStorage, QTensor};
        let Ok(dev) = candle_core::Device::new_cuda(0) else {
            return;
        };
        let candle_core::Device::Cuda(cdev) = &dev else {
            return;
        };
        let bytes = 400 << 20;
        let t = {
            let s = QCudaStorage::zeros(cdev, bytes / 2, GgmlDType::F16).unwrap();
            QTensor::new(QStorage::Cuda(s), (bytes / 2,)).unwrap()
        };
        let held = free_bytes(&dev).unwrap();
        drop(t);
        trim_device_pool(&dev).unwrap();
        let after = free_bytes(&dev).unwrap();
        assert!(
            after.saturating_sub(held) >= bytes * 3 / 4,
            "trim returned {:.0} MiB of {:.0} MiB",
            after.saturating_sub(held) as f64 / (1u64 << 20) as f64,
            bytes as f64 / (1u64 << 20) as f64,
        );
    }
}
