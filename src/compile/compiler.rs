//! The per-circuit knobs the placement and routing passes read.
//!
//! [`PlacementKind`] selects the placement pass and [`StrategyKind`] the routing
//! pass's per-tick policy; [`CompilePlan`] bundles them for the sweep and comparison
//! harness. The grid and data-region size are chosen separately by the
//! [architecture](crate::compile::arch::Arch) and [layout](crate::compile::layout::Layout)
//! passes.

/// Which up-front qubit placement to use. The free-cell layouts ([`Moat`], [`Density`])
/// pair with their own placements ([`MoatPlacement`], [`DensityPlacement`]); this
/// selector covers the placements the bench harness sweeps on a fixed grid.
///
/// [`Moat`]: crate::compile::layout::Moat
/// [`Density`]: crate::compile::layout::Density
/// [`MoatPlacement`]: crate::compile::placement::MoatPlacement
/// [`DensityPlacement`]: crate::compile::placement::DensityPlacement
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlacementKind {
    RowMajor,
    InteractionAware,
    /// Density spacing with interacting qubits clustered onto adjacent lattice cells
    /// (short corridors). Pairs with the free-cell layouts.
    InteractionSpread,
}

/// Which per-tick serve/reshape policy the router runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StrategyKind {
    Greedy,
    OneGatePerTick,
}

/// The placement + routing policy for a compile. The grid and data-region size are
/// chosen separately by the [architecture](crate::compile::arch::Arch) and
/// [layout](crate::compile::layout::Layout) passes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CompilePlan {
    pub placement: PlacementKind,
    pub strategy: StrategyKind,
    /// Scheduling occupancy of one `CultivateMagic`, in logical timesteps —
    /// distance-dependent
    /// ([`crate::ler::NoiseParams::cult_occupancy_rounds`]); a distance sweep
    /// compiles once per occupancy class. The legacy fixed occupancy is 2.0.
    pub cult_rounds: f64,
}

impl Default for CompilePlan {
    fn default() -> Self {
        Self {
            placement: PlacementKind::RowMajor,
            strategy: StrategyKind::Greedy,
            cult_rounds: 2.0,
        }
    }
}
