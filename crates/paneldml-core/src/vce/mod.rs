// crates/paneldml-core/src/vce/mod.rs
pub mod bootstrap;
pub mod cluster;
pub mod hac;
pub mod spatial;

use crate::vce::cluster::CgmConfig;
use crate::vce::hac::HacConfig;

/// Unified covariance estimator selector shared across all paneldml estimators.
#[derive(Debug, Clone)]
pub enum VceSpec {
    Cluster(CgmConfig),
    DriscollKraay(HacConfig),
    PanelNeweyWest(HacConfig),
}

impl Default for VceSpec {
    fn default() -> Self {
        Self::Cluster(CgmConfig::default())
    }
}
