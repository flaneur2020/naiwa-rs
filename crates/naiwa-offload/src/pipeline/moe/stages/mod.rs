//! Linear MoE decode stages (`Preload`, `Route`, `DmaMiss`, `CpuMiss`, `Gpu`).

mod cpu_miss;
mod dma_miss;
mod gpu;
mod preload;
mod route;

pub(crate) use cpu_miss::CpuMiss;
pub(crate) use dma_miss::DmaMiss;
pub(crate) use gpu::Gpu;
pub(crate) use preload::Preload;
pub(crate) use route::{PendingRoute, Route, RoutePlan};

/// A GPU-resident or PCIe-staged expert hit for one token: `(slot_read_guard, slot_index, weight)`.
pub(crate) type Hit = (crate::memory::SlotRead, usize, f32);

/// Pack ragged per-row `(id, weight)` lists into dense row-major `[rows, width]` vectors,
/// padding short rows with `(first_valid_id, 0.0)`.
pub(super) fn pack_padded_rows(rows: &[Vec<(u32, f32)>]) -> (Vec<u32>, Vec<f32>, usize) {
    let width = rows.iter().map(Vec::len).max().unwrap_or(0);
    let pad = rows.iter().flatten().next().map_or(0, |&(id, _)| id);
    let mut ids = Vec::with_capacity(rows.len() * width);
    let mut ws = Vec::with_capacity(rows.len() * width);
    for row in rows {
        for i in 0..width {
            let (id, w) = row.get(i).copied().unwrap_or((pad, 0.0));
            ids.push(id);
            ws.push(w);
        }
    }
    (ids, ws, width)
}
