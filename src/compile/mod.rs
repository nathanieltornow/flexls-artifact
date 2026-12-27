//! Compilation pipeline. Four passes run in order: [architecture](arch) picks the
//! patch grid, [layout] carves the data region, [placement] binds qubits to slots,
//! and [routing] serves the placed circuit and lowers it to physical ops. The
//! [driver] wires them and produces the physical-op program.

pub mod arch;
pub mod compiler;
pub mod driver;
pub mod error;
pub mod frontier;
pub mod geometry;
pub mod grid;
pub mod layout;
pub mod machine;
pub mod placement;
pub mod reconfigurer;
pub mod routing;
pub mod schedule;

pub use arch::{Arch, Bound};
pub use compiler::{CompilePlan, PlacementKind, StrategyKind};
pub use driver::{compile, compile_plan, compile_select, Pipeline};
pub use error::CompileError;
pub use layout::{Compact, Density, Fill, Floorplan, LayoutPass, Moat, Rect, Rows};
pub use placement::{
    CompactCorePlacement, DensityPlacement, EvenPlacement, InteractionAware, InteractionSpread,
    MoatPlacement, Placed, PlacementPass, RowMajor,
};
pub use routing::{GreedyRouter, GreedyStrategy, OneGatePerTick, RoutingPass, Step, Strategy};
