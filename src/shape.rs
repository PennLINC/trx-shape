//! Whole-bundle shape measures (Yeh 2020 definitions, fixed-grid estimators).

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::assign::NodeAssigner;
use crate::centroid::Centroid;
use crate::geometry::{
    dist, dot, length, mean, perpendicular_frame, raster_area_2d, resample_step, sub, P3,
};
use crate::io::Bundle;
use crate::mesh::{build_bundle_mesh, BundleMesh, MeshParams};
use crate::profile::{profile_from_assignments, NodeProfile, ProfileOptions};
use crate::tufts::split_endpoints;

#[derive(Clone, Copy, Debug)]
pub struct ShapeOptions {
    /// Resampling step before voxelization / assignment, mm. Default 0.5.
    pub step_mm: f32,
    pub mesh: MeshParams,
    /// Cell edge for the end-region raster, mm. Default 1.0.
    pub end_cell_mm: f32,
    /// Also compute the per-node profile (cheap; used for the trunk diameter).
    pub profile_cell_mm: f32,
}

impl Default for ShapeOptions {
    fn default() -> Self {
        Self {
            step_mm: 0.5,
            mesh: MeshParams::default(),
            end_cell_mm: 1.0,
            profile_cell_mm: 1.0,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EndRegion {
    pub end: String,
    pub terminal_node: usize,
    pub n_endpoints: usize,
    pub center: P3,
    /// Occupied cells of the plane perpendicular to the terminal tangent.
    pub area_mm2: f32,
    /// 1.5 × the mean distance of the endpoints to their centre, mm (for a
    /// uniform disc the mean distance is 2R/3, so this recovers R; the same
    /// factor scilpy uses).
    pub radius_mm: f32,
    /// sqrt(area/π): radius of the disc with the same area.
    pub equiv_radius_mm: f32,
    /// π · radius² / area: 1 for a filled disc, > 1 for a hollow or
    /// scattered end region (scilpy convention).
    pub irregularity: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ShapeMeasures {
    pub source: String,
    pub n_streamlines: usize,
    pub n_points_resampled: usize,
    pub step_mm: f32,
    pub voxel_size_mm: f32,
    pub sigma_mm: f32,
    pub threshold_fraction: f32,
    pub min_component_volume_mm3: f32,
    pub iso_level: f32,
    pub robust_peak: f32,
    pub n_mesh_components: usize,
    pub n_mesh_components_kept: usize,

    pub mean_length_mm: f32,
    pub median_length_mm: f32,
    pub sd_length_mm: f32,
    pub min_length_mm: f32,
    pub max_length_mm: f32,
    /// Mean over streamlines of the distance between their two endpoints.
    pub span_mm: f32,
    /// Distance between the two end-region centres.
    pub span_centers_mm: f32,
    /// mean_length / span.
    pub curl: f32,

    pub volume_mm3: f32,
    pub voxel_volume_mm3: f32,
    pub occupancy_volume_mm3: f32,
    pub surface_area_mm2: f32,
    pub diameter_mm: f32,
    pub elongation: f32,
    pub irregularity: f32,

    pub centroid_n_nodes: usize,
    pub centroid_length_mm: f32,
    pub quarter_volumes_mm3: [f32; 4],
    pub trunk_volume_mm3: f32,
    pub branch_volume_mm3: f32,
    /// Median equivalent diameter over the trunk nodes (25–74 of 100).
    pub trunk_diameter_mm: f32,

    pub end_regions: Vec<EndRegion>,
    pub total_end_area_mm2: f32,
    pub total_end_radius_mm: f32,
}

pub struct ShapeResult {
    pub measures: ShapeMeasures,
    pub mesh: Option<BundleMesh>,
    pub profile: Vec<NodeProfile>,
}

fn median(v: &mut [f32]) -> f32 {
    if v.is_empty() {
        return f32::NAN;
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

/// Compute every whole-bundle measure. `centroid` fixes the parametrization
/// (quarters, ends); pass one computed from the bundle itself if no template
/// centroid is available.
pub fn shape_measures(bundle: &Bundle, centroid: &Centroid, opts: &ShapeOptions) -> ShapeResult {
    let n_nodes = centroid.n_nodes();
    let assigner = NodeAssigner::new(&centroid.nodes);
    let resampled: Vec<Vec<P3>> = bundle
        .streamlines
        .par_iter()
        .map(|s| resample_step(s, opts.step_mm))
        .collect();
    let assigned = assigner.assign_all(&resampled);
    let n_points: usize = resampled.iter().map(|s| s.len()).sum();

    // Lengths (from the original polylines).
    let mut lengths: Vec<f32> = bundle.streamlines.par_iter().map(|s| length(s)).collect();
    let mean_len = lengths.iter().sum::<f32>() / lengths.len().max(1) as f32;
    let sd_len = (lengths.iter().map(|l| (l - mean_len).powi(2)).sum::<f32>()
        / lengths.len().max(1) as f32)
        .sqrt();
    let min_len = lengths.iter().cloned().fold(f32::INFINITY, f32::min);
    let max_len = lengths.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let median_len = median(&mut lengths);

    // End regions.
    let (start_pts, end_pts) = split_endpoints(&resampled, &assigned);
    let mut end_regions = Vec::new();
    for (name, pts, terminal) in [
        ("start", &start_pts, 0usize),
        ("end", &end_pts, n_nodes - 1),
    ] {
        let positions: Vec<P3> = pts.iter().map(|e| e.1).collect();
        let center = mean(&positions);
        let t = centroid.tangents[terminal];
        let (u, v) = perpendicular_frame(t);
        let proj: Vec<[f32; 2]> = positions
            .iter()
            .map(|&p| {
                let d = sub(p, center);
                [dot(d, u), dot(d, v)]
            })
            .collect();
        let area = raster_area_2d(&proj, opts.end_cell_mm);
        let mean_r = if positions.is_empty() {
            f32::NAN
        } else {
            positions.iter().map(|&p| dist(p, center)).sum::<f32>() / positions.len() as f32
        };
        let radius = 1.5 * mean_r;
        end_regions.push(EndRegion {
            end: name.into(),
            terminal_node: terminal,
            n_endpoints: positions.len(),
            center,
            area_mm2: area,
            radius_mm: radius,
            equiv_radius_mm: (area / std::f32::consts::PI).sqrt(),
            irregularity: if area > 0.0 {
                std::f32::consts::PI * radius * radius / area
            } else {
                f32::NAN
            },
        });
    }
    let span_centers = dist(end_regions[0].center, end_regions[1].center);
    let span = {
        let n = start_pts.len().min(end_pts.len());
        if n == 0 {
            f32::NAN
        } else {
            start_pts
                .iter()
                .zip(end_pts.iter())
                .map(|(a, b)| dist(a.1, b.1))
                .sum::<f32>()
                / n as f32
        }
    };
    let curl = if span > 0.0 {
        mean_len / span
    } else {
        f32::NAN
    };
    let total_end_area = end_regions.iter().map(|e| e.area_mm2).sum::<f32>();
    let total_end_radius = end_regions.iter().map(|e| e.radius_mm).sum::<f32>();

    // Volumetric estimator on the fixed grid.
    let all_points: Vec<P3> = resampled.iter().flatten().copied().collect();
    let mesh = build_bundle_mesh(&all_points, &opts.mesh);

    let (volume, voxel_volume, occupancy, area, iso, peak, ncomp, nkept) = match &mesh {
        Some(m) => (
            m.volume_mm3,
            m.voxel_volume_mm3,
            m.occupancy_volume_mm3,
            m.surface_area_mm2,
            m.iso,
            m.peak,
            m.n_components,
            m.n_components_kept,
        ),
        None => (0.0, 0.0, 0.0, 0.0, f32::NAN, f32::NAN, 0, 0),
    };
    let diameter = if mean_len > 0.0 {
        2.0 * (volume / (std::f32::consts::PI * mean_len)).sqrt()
    } else {
        f32::NAN
    };
    let elongation = if diameter > 0.0 {
        mean_len / diameter
    } else {
        f32::NAN
    };
    let irregularity = if diameter > 0.0 {
        area / (std::f32::consts::PI * diameter * mean_len)
    } else {
        f32::NAN
    };

    // Quarter volumes: every grid sample at/above the iso-level is assigned
    // to the quarter of its nearest centroid node.
    let mut quarters = [0.0f32; 4];
    if let Some(m) = &mesh {
        let vv = m.grid.voxel_size.powi(3);
        let g = &m.grid;
        let counts: Vec<[usize; 4]> = (0..g.nz)
            .into_par_iter()
            .map(|iz| {
                let mut c = [0usize; 4];
                for iy in 0..g.ny {
                    for ix in 0..g.nx {
                        if m.blurred[g.idx(ix, iy, iz)] >= m.iso {
                            let (k, _) = assigner.nearest(g.sample_position(ix, iy, iz));
                            let q = (k * 4 / n_nodes).min(3);
                            c[q] += 1;
                        }
                    }
                }
                c
            })
            .collect();
        for c in counts {
            for q in 0..4 {
                quarters[q] += c[q] as f32 * vv;
            }
        }
    }
    let trunk = quarters[1] + quarters[2];
    let branch = quarters[0] + quarters[3];

    // Per-node profile and trunk diameter.
    let profile = profile_from_assignments(
        &resampled,
        &assigned,
        centroid,
        &ProfileOptions {
            step_mm: opts.step_mm,
            cell_mm: opts.profile_cell_mm,
        },
    );
    let (q1, q3) = (n_nodes / 4, (3 * n_nodes) / 4);
    let mut trunk_d: Vec<f32> = profile[q1..q3]
        .iter()
        .map(|p| p.equiv_diameter_mm)
        .collect();
    let trunk_diameter = median(&mut trunk_d);

    let measures = ShapeMeasures {
        source: bundle.source.clone(),
        n_streamlines: bundle.n_streamlines(),
        n_points_resampled: n_points,
        step_mm: opts.step_mm,
        voxel_size_mm: opts.mesh.voxel_size,
        sigma_mm: opts.mesh.sigma_mm,
        threshold_fraction: opts.mesh.threshold_fraction,
        min_component_volume_mm3: opts.mesh.min_component_volume,
        iso_level: iso,
        robust_peak: peak,
        n_mesh_components: ncomp,
        n_mesh_components_kept: nkept,
        mean_length_mm: mean_len,
        median_length_mm: median_len,
        sd_length_mm: sd_len,
        min_length_mm: min_len,
        max_length_mm: max_len,
        span_mm: span,
        span_centers_mm: span_centers,
        curl,
        volume_mm3: volume,
        voxel_volume_mm3: voxel_volume,
        occupancy_volume_mm3: occupancy,
        surface_area_mm2: area,
        diameter_mm: diameter,
        elongation,
        irregularity,
        centroid_n_nodes: n_nodes,
        centroid_length_mm: centroid.length_mm,
        quarter_volumes_mm3: quarters,
        trunk_volume_mm3: trunk,
        branch_volume_mm3: branch,
        trunk_diameter_mm: trunk_diameter,
        end_regions,
        total_end_area_mm2: total_end_area,
        total_end_radius_mm: total_end_radius,
    };
    ShapeResult {
        measures,
        mesh,
        profile,
    }
}
