//! Resolution-independent bundle shape measures from TRX / TCK tractograms.
//!
//! The measures follow the published definitions in Yeh (2020, NeuroImage
//! 223:117329) but every estimator that touches a grid uses a fixed,
//! world-aligned isotropic grid in millimetres, and every along-bundle
//! quantity is parametrized by a centroid (`centroid` subcommand) that fixes
//! the orientation of the bundle. See README.md for the exact definitions.
//!
//! Nothing here is derived from DSI Studio source code.

pub mod assign;
pub mod atlas;
pub mod bake;
pub mod centroid;
pub mod geometry;
pub mod grouping;
pub mod io;
pub mod mesh;
pub mod profile;
pub mod reeb;
pub mod reeb_match;
pub mod shape;
pub mod superellipse;
pub mod synthetic;
pub mod traclus;
pub mod tufts;

pub use centroid::{compute_centroid, Centroid, CentroidOptions};
pub use io::{list_groups, load_bundle, Bundle};
pub use mesh::{build_bundle_mesh, BundleMesh, MeshParams};
pub use profile::{profile_bundle, NodeProfile, ProfileOptions};
pub use shape::{shape_measures, ShapeMeasures, ShapeOptions};
pub use tufts::{find_tufts, Tuft, TuftOptions, TuftReport};
