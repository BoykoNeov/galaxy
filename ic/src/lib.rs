//! `galaxy-ic`: initial-condition generators for the N-body engine.
//!
//! Pure — produces a `galaxy_core::State` and nothing else (no I/O, no solver
//! dependency). The first model is the **Plummer sphere**, sampled exactly from
//! its analytic distribution function f(ℰ) ∝ ℰ^(7/2). It is the genuine first
//! galaxy and the building block for two-galaxy collision setups. See
//! `DESIGN.md` (M1) for context.

pub mod collision;
pub mod disk;
pub mod disk_collision;
pub mod eddington;
mod encounter;
pub mod gas_disk;
pub mod halo;
pub mod hernquist;
pub mod nfw;
pub mod nfw_collision;
pub mod nfw_truncated;
pub mod orient;
pub mod plummer;
pub mod rigid_halo;

pub use collision::Collision;
pub use disk::ExponentialDisk;
pub use disk_collision::DiskCollision;
pub use gas_disk::GasParams;
pub use halo::SphericalHalo;
pub use hernquist::Hernquist;
pub use nfw::Nfw;
pub use nfw_collision::NfwCollision;
pub use nfw_truncated::TruncatedNfw;
pub use orient::Orientation;
pub use plummer::Plummer;
pub use rigid_halo::RigidHalo;
