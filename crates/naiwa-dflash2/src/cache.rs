//! Sliding-window ring KV cache for `DFlash2DraftModel`.
//!
//! Only committed target-context K/V vectors live in the cache (`5,120 B/tok` at BF16 for
//! Qwen4-35B-A3B-Dflash2 -> ~10.5 MiB total for a 2,112-token ring). Draft block K/V vectors
//! are ephemeral during a single draft step and overwritten by verified target context after
//! verification.

use candle_core::{DType, Device, Result, Tensor};

use crate::config::DFlash2Config;

struct LayerKv {
    k: Tensor, // [1, num_kv_heads, capacity, head_dim]
    v: Tensor, // [1, num_kv_heads, capacity, head_dim]
}

/// Per-sequence sliding-window KV cache for DFlash2 context states.
pub struct DFlash2KvCache {
    layers: Vec<LayerKv>,
    capacity: usize,
    sliding_window: usize,
    seq_len: usize,
}

impl DFlash2KvCache {
    /// Allocate a fresh KV cache sized for `cfg.sliding_window + extra_rollback_margin`.
    pub fn new(cfg: &DFlash2Config, dtype: DType, device: &Device) -> Result<Self> {
        let capacity = cfg.sliding_window + cfg.block_size.max(64);
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for _ in 0..cfg.num_hidden_layers {
            let k = Tensor::zeros((1, cfg.num_key_value_heads, capacity, cfg.head_dim), dtype, device)?;
            let v = Tensor::zeros((1, cfg.num_key_value_heads, capacity, cfg.head_dim), dtype, device)?;
            layers.push(LayerKv { k, v });
        }
        Ok(Self {
            layers,
            capacity,
            sliding_window: cfg.sliding_window,
            seq_len: 0,
        })
    }

    pub fn seq_len(&self) -> usize {
        self.seq_len
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn sliding_window(&self) -> usize {
        self.sliding_window
    }

    pub fn reset(&mut self) {
        self.seq_len = 0;
    }

    pub fn truncate(&mut self, new_len: usize) {
        self.seq_len = new_len.min(self.seq_len);
    }

    pub fn advance_seq_len(&mut self, new_len: usize) {
        self.seq_len = new_len;
    }

    /// Raw ring buffers `(k, v)` of shape `[1, num_kv_heads, capacity, head_dim]` for `layer_idx`.
    pub fn layer_kv_raw(&self, layer_idx: usize) -> (&Tensor, &Tensor) {
        let slot = &self.layers[layer_idx];
        (&slot.k, &slot.v)
    }

    /// Write `[1, num_kv_heads, n, head_dim]` context K/V tensors for logical positions
    /// `start_pos .. start_pos + n` into layer `layer_idx`.
    pub fn write_ctx(
        &mut self,
        layer_idx: usize,
        k: &Tensor,
        v: &Tensor,
        start_pos: usize,
    ) -> Result<()> {
        let n = k.dim(2)?;
        if n == 0 {
            return Ok(());
        }
        let cap = self.capacity;
        let (k, v, start_pos, n) = if n > cap {
            let skip = n - cap;
            (
                k.narrow(2, skip, cap)?,
                v.narrow(2, skip, cap)?,
                start_pos + skip,
                cap,
            )
        } else {
            (k.clone(), v.clone(), start_pos, n)
        };

        let slot = &self.layers[layer_idx];
        let ring_start = start_pos % cap;
        if ring_start + n <= cap {
            slot.k.slice_set(&k.contiguous()?, 2, ring_start)?;
            slot.v.slice_set(&v.contiguous()?, 2, ring_start)?;
        } else {
            let first = cap - ring_start;
            let second = n - first;
            slot.k
                .slice_set(&k.narrow(2, 0, first)?.contiguous()?, 2, ring_start)?;
            slot.v
                .slice_set(&v.narrow(2, 0, first)?.contiguous()?, 2, ring_start)?;
            slot.k
                .slice_set(&k.narrow(2, first, second)?.contiguous()?, 2, 0)?;
            slot.v
                .slice_set(&v.narrow(2, first, second)?.contiguous()?, 2, 0)?;
        }
        Ok(())
    }

    /// Read the committed context K/V window `[max(0, prefix_len - max_ctx) .. prefix_len]`
    /// for layer `layer_idx`. Returns `None` when `prefix_len == 0`.
    pub fn window_kv(
        &self,
        layer_idx: usize,
        prefix_len: usize,
        max_ctx: usize,
    ) -> Result<Option<(Tensor, Tensor)>> {
        let count = prefix_len.min(max_ctx).min(self.capacity);
        if count == 0 {
            return Ok(None);
        }
        let lo = prefix_len - count;
        let cap = self.capacity;
        let r_lo = lo % cap;
        let slot = &self.layers[layer_idx];
        if r_lo + count <= cap {
            Ok(Some((
                slot.k.narrow(2, r_lo, count)?,
                slot.v.narrow(2, r_lo, count)?,
            )))
        } else {
            let first = cap - r_lo;
            let second = count - first;
            let k = Tensor::cat(
                &[slot.k.narrow(2, r_lo, first)?, slot.k.narrow(2, 0, second)?],
                2,
            )?;
            let v = Tensor::cat(
                &[slot.v.narrow(2, r_lo, first)?, slot.v.narrow(2, 0, second)?],
                2,
            )?;
            Ok(Some((k, v)))
        }
    }

    /// Approximate VRAM usage of this KV cache in bytes.
    pub fn vram_bytes(&self) -> usize {
        self.layers
            .first()
            .map_or(0, |l| {
                let elems = l.k.elem_count();
                let bpe = l.k.dtype().size_in_bytes();
                self.layers.len() * 2 * elems * bpe
            })
    }

    /// Snapshot the committed context KV window (`0..self.seq_len`, capped at `sliding_window`)
    /// into host CPU RAM (0 VRAM) for prompt prefix caching.
    pub fn snapshot_to_cpu(&self) -> Result<DFlash2PrefixSnapshot> {
        let len = self.seq_len;
        let count = len.min(self.sliding_window).min(self.capacity);
        let mut layers = Vec::with_capacity(self.layers.len());
        if count > 0 {
            for i in 0..self.layers.len() {
                if let Some((k, v)) = self.window_kv(i, len, count)? {
                    layers.push((k.to_device(&Device::Cpu)?, v.to_device(&Device::Cpu)?));
                }
            }
        }
        Ok(DFlash2PrefixSnapshot {
            seq_len: len,
            start_pos: len - count,
            layers,
        })
    }

    /// Restore a previously snapshotted CPU context KV window onto this cache's device.
    pub fn restore_from_cpu(&mut self, snap: &DFlash2PrefixSnapshot) -> Result<()> {
        self.seq_len = 0;
        let Some(first) = self.layers.first() else {
            return Ok(());
        };
        let dev = first.k.device().clone();
        for (i, (k_cpu, v_cpu)) in snap.layers.iter().enumerate() {
            let k = k_cpu.to_device(&dev)?;
            let v = v_cpu.to_device(&dev)?;
            self.write_ctx(i, &k, &v, snap.start_pos)?;
        }
        self.seq_len = snap.seq_len;
        Ok(())
    }
}

/// Host-RAM snapshot of a DFlash2 prompt KV window (`5,120 B/tok`, ~150 KB for a 30-tok prompt).
#[derive(Clone)]
pub struct DFlash2PrefixSnapshot {
    pub seq_len: usize,
    pub start_pos: usize,
    pub layers: Vec<(Tensor, Tensor)>,
}
