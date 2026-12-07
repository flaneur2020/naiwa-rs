//! Minimal zero-copy `safetensors` reader backed by `memmap2`.
//!
//! Keeps large lookup tables (such as DFlash2's 254 MB predecessor/successor selector codebooks)
//! mmap-resident in host RAM while loading GPU projection matrices in BF16, Q8_0, or Q4_K.

use std::collections::HashMap;
use std::fs::File;
use std::path::Path;
use std::sync::Arc;

use anyhow::{bail, Context, Result};
use candle_core::quantized::{GgmlDType, QStorage, QTensor};
use candle_core::{DType, Device, Shape, Tensor};
use half::{bf16, f16};
use memmap2::Mmap;
use naiwa_quant::QLinear;
use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
pub struct TensorMeta {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub data_offsets: [usize; 2],
}

/// Weight storage format for GPU linear projections in `DFlash2DraftModel`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DFlash2Quant {
    /// Native BF16 dense matrices (`~535 MiB` GPU weights).
    Bf16,
    /// On-the-fly Q8_0 quantization (`~285 MiB` GPU weights, near-lossless, uses `fast_mmvq`).
    Q8_0,
    /// On-the-fly Q4_K quantization (`~160 MiB` GPU weights, uses `fast_mmvq`).
    Q4K,
}

impl DFlash2Quant {
    /// Resolve quantization mode from `NAIWA_DFLASH_QUANT` (`q8_0` | `q4_k` | `bf16`),
    /// defaulting to `Q8_0` on CUDA (saves ~250 MiB VRAM for the target expert cache while
    /// keeping near-BF16 fidelity) and `Bf16` on CPU.
    pub fn from_env(device: &Device) -> Self {
        match std::env::var("NAIWA_DFLASH_QUANT")
            .unwrap_or_default()
            .to_ascii_lowercase()
            .as_str()
        {
            "bf16" | "none" => Self::Bf16,
            "q8" | "q8_0" => Self::Q8_0,
            "q4" | "q4k" | "q4_k" => Self::Q4K,
            _ => {
                if device.is_cuda() {
                    Self::Q4K
                } else {
                    Self::Bf16
                }
            }
        }
    }
}

pub struct SafetensorsFile {
    mmap: Mmap,
    data_start: usize,
    tensors: HashMap<String, TensorMeta>,
}

impl SafetensorsFile {
    pub fn open(path: &Path) -> Result<Arc<Self>> {
        let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
        // SAFETY: file is a read-only model weight checkpoint not mutated while mapped.
        let mmap = unsafe { Mmap::map(&file) }
            .with_context(|| format!("mmapping {}", path.display()))?;
        if mmap.len() < 8 {
            bail!("safetensors file {} is truncated (< 8 bytes)", path.display());
        }
        let header_len = u64::from_le_bytes(mmap[..8].try_into().unwrap()) as usize;
        let data_start = 8usize
            .checked_add(header_len)
            .filter(|&end| end <= mmap.len())
            .ok_or_else(|| anyhow::anyhow!("invalid safetensors header length {header_len}"))?;
        let raw_hdr: HashMap<String, serde_json::Value> =
            serde_json::from_slice(&mmap[8..data_start])
                .with_context(|| format!("parsing safetensors header in {}", path.display()))?;
        let mut tensors = HashMap::with_capacity(raw_hdr.len());
        for (name, val) in raw_hdr {
            if name == "__metadata__" {
                continue;
            }
            let meta: TensorMeta = serde_json::from_value(val)
                .with_context(|| format!("parsing tensor meta for '{name}'"))?;
            let [s, e] = meta.data_offsets;
            if s > e || data_start + e > mmap.len() {
                bail!("tensor '{name}' byte range [{s}, {e}) out of bounds");
            }
            tensors.insert(name, meta);
        }
        Ok(Arc::new(Self {
            mmap,
            data_start,
            tensors,
        }))
    }

    pub fn meta(&self, name: &str) -> Result<&TensorMeta> {
        self.tensors
            .get(name)
            .or_else(|| self.tensors.get(&format!("model.{name}")))
            .ok_or_else(|| anyhow::anyhow!("missing safetensors weight '{name}'"))
    }

    pub fn bytes(&self, name: &str) -> Result<(&TensorMeta, &[u8])> {
        let meta = self.meta(name)?;
        let [s, e] = meta.data_offsets;
        Ok((meta, &self.mmap[self.data_start + s..self.data_start + e]))
    }

    /// Load a tensor onto `device` preserving its BF16/F16/F32 dtype (cast to `target_dtype`).
    pub fn load_tensor(
        &self,
        name: &str,
        target_dtype: DType,
        device: &Device,
    ) -> Result<Tensor> {
        let (meta, raw) = self.bytes(name)?;
        let shape = Shape::from_dims(&meta.shape);
        let src_dtype = match meta.dtype.as_str() {
            "BF16" => DType::BF16,
            "F16" => DType::F16,
            "F32" => DType::F32,
            other => bail!("unsupported safetensors dtype '{other}' for '{name}'"),
        };
        let t = Tensor::from_raw_buffer(raw, src_dtype, shape.dims(), &Device::Cpu)?;
        let t = if t.dtype() != target_dtype {
            t.to_dtype(target_dtype)?
        } else {
            t
        };
        Ok(if device.is_cpu() { t } else { t.to_device(device)? })
    }

    /// Load a 2D linear weight `[out_dim, in_dim]` as a `QLinear` (BF16, Q8_0, or Q4_K).
    pub fn load_linear(
        &self,
        name: &str,
        quant: DFlash2Quant,
        device: &Device,
    ) -> Result<(QLinear, usize)> {
        let (meta, raw) = self.bytes(name)?;
        anyhow::ensure!(
            meta.shape.len() == 2,
            "expected 2D linear weight for '{name}', got {:?}",
            meta.shape
        );
        let (out_dim, in_dim) = (meta.shape[0], meta.shape[1]);
        let ggml_dt = match quant {
            DFlash2Quant::Bf16 => None,
            DFlash2Quant::Q8_0 if in_dim.is_multiple_of(32) => Some(GgmlDType::Q8_0),
            DFlash2Quant::Q4K if in_dim.is_multiple_of(256) => Some(GgmlDType::Q4K),
            DFlash2Quant::Q4K if in_dim.is_multiple_of(32) => Some(GgmlDType::Q8_0),
            _ => None,
        };

        if let Some(dt) = ggml_dt {
            let f32_vals = raw_to_f32_vec(raw, &meta.dtype)?;
            let cpu_t = Tensor::from_vec(f32_vals, (out_dim, in_dim), &Device::Cpu)?;
            let qt_cpu = QTensor::quantize(&cpu_t, dt)?;
            let bytes = qt_cpu.storage_size_in_bytes();
            let qt = if device.is_cpu() {
                qt_cpu
            } else {
                let raw_q = qt_cpu.data()?;
                let storage = QStorage::from_data(raw_q, device, dt)?;
                QTensor::new(storage, (out_dim, in_dim))?
            };
            return Ok((QLinear::from_qtensor(Arc::new(qt), None), bytes));
        }

        let t = self.load_tensor(name, DType::BF16, device)?;
        let bytes = out_dim * in_dim * 2;
        Ok((QLinear::from_dense(t, None), bytes))
    }
}

pub(crate) fn raw_to_f32_vec(raw: &[u8], dtype: &str) -> Result<Vec<f32>> {
    match dtype {
        "BF16" => {
            let n = raw.len() / 2;
            let mut out = Vec::with_capacity(n);
            for chunk in raw.chunks_exact(2) {
                out.push(bf16::from_le_bytes([chunk[0], chunk[1]]).to_f32());
            }
            Ok(out)
        }
        "F16" => {
            let n = raw.len() / 2;
            let mut out = Vec::with_capacity(n);
            for chunk in raw.chunks_exact(2) {
                out.push(f16::from_le_bytes([chunk[0], chunk[1]]).to_f32());
            }
            Ok(out)
        }
        "F32" => {
            let n = raw.len() / 4;
            let mut out = Vec::with_capacity(n);
            for chunk in raw.chunks_exact(4) {
                out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
            Ok(out)
        }
        other => bail!("unsupported dtype '{other}'"),
    }
}
