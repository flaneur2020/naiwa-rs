//! MoE-specific host placement adapters layered over [`crate::memory::host_pin`].
//!
//! Applies Linux 2 MiB transparent huge pages and CUDA `cuMemHostRegister` page-locking to
//! routed-expert `QTensor` stacks.

use std::sync::Arc;

use candle_core::quantized::QTensor;
use candle_core::Device;
use naiwa_quant::MoEExperts;

use crate::memory::host_pin::{advise_huge_pages, PinnedHostReg};

/// A page-locked routed-expert weight stack keeping its backing `Arc<QTensor>` alive.
pub type PinnedStack = PinnedHostReg<Arc<QTensor>>;

/// The host bytes of a CPU-resident stack; `None` for device storage, whose `data()` is a copy.
fn host_bytes(stack: &QTensor) -> candle_core::Result<Option<&[u8]>> {
    Ok(match stack.data()? {
        std::borrow::Cow::Borrowed(bytes) => Some(bytes),
        std::borrow::Cow::Owned(_) => None,
    })
}

/// Huge-page every expert stack of `experts`. Returns the bytes advised.
pub fn advise_expert_stacks(experts: &MoEExperts) -> candle_core::Result<usize> {
    let Some((gate, up, down)) = experts.expert_qtensors() else {
        return Ok(0);
    };
    let mut advised = 0;
    for stack in [&gate, &up, &down] {
        if let Some(bytes) = host_bytes(stack)? {
            advised += advise_huge_pages(bytes);
        }
    }
    Ok(advised)
}

/// Page-lock `stack`'s host memory for `device`.
fn pin_stack(device: &Device, stack: Arc<QTensor>) -> candle_core::Result<Option<PinnedStack>> {
    let (ptr, len) = {
        let Some(bytes) = host_bytes(&stack)? else {
            return Ok(None);
        };
        (bytes.as_ptr(), bytes.len())
    };
    // SAFETY: `stack` owns the borrowed CPU storage for as long as the `Arc<QTensor>` lives.
    unsafe { PinnedHostReg::register(device, ptr, len, stack) }
}

/// Pin every expert stack of `experts` for copies to `device`. Stacks that cannot be pinned are
/// left pageable and reported in the error count.
pub fn pin_expert_stacks(experts: &MoEExperts, device: &Device) -> (Vec<PinnedStack>, usize) {
    let mut pinned = Vec::new();
    let mut failed = 0;
    let Some((gate, up, down)) = experts.expert_qtensors() else {
        return (pinned, failed);
    };
    for stack in [gate, up, down] {
        match pin_stack(device, stack) {
            Ok(Some(p)) => pinned.push(p),
            Ok(None) => {}
            Err(e) => {
                tracing::debug!("expert stack left pageable: {e}");
                failed += 1;
            }
        }
    }
    (pinned, failed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_bytes_borrows_cpu_storage() {
        let t =
            candle_core::Tensor::zeros((4, 32), candle_core::DType::F32, &Device::Cpu).unwrap();
        let qt = QTensor::quantize(&t, candle_core::quantized::GgmlDType::Q8_0).unwrap();
        let bytes = host_bytes(&qt).unwrap().unwrap();
        assert_eq!(bytes.len(), qt.storage_size_in_bytes());
    }

    #[cfg(not(feature = "cuda"))]
    #[test]
    fn nothing_is_pinned_without_cuda() {
        let t =
            candle_core::Tensor::zeros((4, 32), candle_core::DType::F32, &Device::Cpu).unwrap();
        let qt = QTensor::quantize(&t, candle_core::quantized::GgmlDType::Q8_0).unwrap();
        assert!(pin_stack(&Device::Cpu, Arc::new(qt)).unwrap().is_none());
    }
}
