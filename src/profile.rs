//! Per-node cross-sectional profile along a centroid.

use std::collections::HashSet;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::assign::NodeAssigner;
use crate::centroid::Centroid;
use crate::geometry::{
    convex_hull_area, dist, dot, mean, pca_2d, perpendicular_frame, raster_area_2d, resample_step,
    sub, P3,
};
use crate::io::Bundle;

#[derive(Clone, Copy, Debug)]
pub struct ProfileOptions {
    /// Streamlines are resampled to this step (mm) before assignment so the
    /// result does not depend on the input point spacing. Default 0.5.
    pub step_mm: f32,
    /// Edge of the fixed 2-D raster cell used for cross-sectional area, mm.
    /// Default 1.0.
    pub cell_mm: f32,
}

impl Default for ProfileOptions {
    fn default() -> Self {
        Self {
            step_mm: 0.5,
            cell_mm: 1.0,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NodeProfile {
    pub node: usize,
    pub arc_mm: f32,
    pub position: P3,
    pub tangent: P3,
    pub n_points: usize,
    pub n_streamlines: usize,
    /// Occupied 1 mm² cells of the perpendicular plane (× cell area).
    pub raster_area_mm2: f32,
    /// Convex hull of the projected points.
    pub hull_area_mm2: f32,
    /// 2·sqrt(raster_area/π).
    pub equiv_diameter_mm: f32,
    /// 2·sqrt(hull_area/π).
    pub hull_diameter_mm: f32,
    /// sqrt of the larger / smaller eigenvalue of the 2-D covariance, mm.
    pub sigma_major_mm: f32,
    pub sigma_minor_mm: f32,
    /// 1 − sigma_minor/sigma_major (0 = isotropic, 1 = line).
    pub anisotropy: f32,
    /// RMS in-plane distance of the points to their own mean, mm.
    pub rms_spread_mm: f32,
    /// Mean position of the assigned points (the subject's own centre line).
    pub mean_position: P3,
    /// Distance from the subject's mean position to the centroid node, mm.
    pub offset_mm: f32,
}

/// Resample, assign and summarise the cross-section at every centroid node.
pub fn profile_bundle(
    bundle: &Bundle,
    centroid: &Centroid,
    opts: &ProfileOptions,
) -> Vec<NodeProfile> {
    let assigner = NodeAssigner::new(&centroid.nodes);
    let resampled: Vec<Vec<P3>> = bundle
        .streamlines
        .par_iter()
        .map(|s| resample_step(s, opts.step_mm))
        .collect();
    let assigned = assigner.assign_all(&resampled);
    profile_from_assignments(&resampled, &assigned, centroid, opts)
}

/// Same as [`profile_bundle`] for streamlines that are already resampled and
/// assigned (so `shape` and `tufts` can reuse the work).
pub fn profile_from_assignments(
    resampled: &[Vec<P3>],
    assigned: &[Vec<u32>],
    centroid: &Centroid,
    opts: &ProfileOptions,
) -> Vec<NodeProfile> {
    let n = centroid.n_nodes();
    let mut per_node: Vec<Vec<P3>> = vec![Vec::new(); n];
    let mut per_node_sl: Vec<HashSet<u32>> = vec![HashSet::new(); n];
    for (si, (s, a)) in resampled.iter().zip(assigned.iter()).enumerate() {
        for (p, &k) in s.iter().zip(a.iter()) {
            per_node[k as usize].push(*p);
            per_node_sl[k as usize].insert(si as u32);
        }
    }
    (0..n)
        .into_par_iter()
        .map(|k| {
            let pts = &per_node[k];
            let node = centroid.nodes[k];
            let t = centroid.tangents[k];
            let (u, v) = perpendicular_frame(t);
            let proj: Vec<[f32; 2]> = pts
                .iter()
                .map(|&p| {
                    let d = sub(p, node);
                    [dot(d, u), dot(d, v)]
                })
                .collect();
            let raster = raster_area_2d(&proj, opts.cell_mm);
            let hull = convex_hull_area(&proj);
            let (s1, s2, rms) = pca_2d(&proj);
            let mp = mean(pts);
            NodeProfile {
                node: k,
                arc_mm: centroid.arc_mm[k],
                position: node,
                tangent: t,
                n_points: pts.len(),
                n_streamlines: per_node_sl[k].len(),
                raster_area_mm2: raster,
                hull_area_mm2: hull,
                equiv_diameter_mm: 2.0 * (raster / std::f32::consts::PI).sqrt(),
                hull_diameter_mm: 2.0 * (hull / std::f32::consts::PI).sqrt(),
                sigma_major_mm: s1,
                sigma_minor_mm: s2,
                anisotropy: if s1 > 0.0 { 1.0 - s2 / s1 } else { 0.0 },
                rms_spread_mm: rms,
                mean_position: mp,
                offset_mm: if pts.is_empty() {
                    f32::NAN
                } else {
                    dist(mp, node)
                },
            }
        })
        .collect()
}

pub fn profile_csv_header() -> &'static str {
    "node,arc_mm,x,y,z,tx,ty,tz,n_points,n_streamlines,raster_area_mm2,hull_area_mm2,equiv_diameter_mm,hull_diameter_mm,sigma_major_mm,sigma_minor_mm,anisotropy,rms_spread_mm,mean_x,mean_y,mean_z,offset_mm"
}

pub fn profile_csv_row(p: &NodeProfile) -> String {
    format!(
        "{},{:.3},{:.3},{:.3},{:.3},{:.4},{:.4},{:.4},{},{},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.4},{:.3},{:.3},{:.3},{:.3},{:.3}",
        p.node,
        p.arc_mm,
        p.position[0],
        p.position[1],
        p.position[2],
        p.tangent[0],
        p.tangent[1],
        p.tangent[2],
        p.n_points,
        p.n_streamlines,
        p.raster_area_mm2,
        p.hull_area_mm2,
        p.equiv_diameter_mm,
        p.hull_diameter_mm,
        p.sigma_major_mm,
        p.sigma_minor_mm,
        p.anisotropy,
        p.rms_spread_mm,
        p.mean_position[0],
        p.mean_position[1],
        p.mean_position[2],
        p.offset_mm
    )
}
