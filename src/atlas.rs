//! Group endpoint-tuft atlas: pool the endpoints of many sessions' bundles
//! (all in one template space), run the density watershed once, and then
//! report, for any single bundle in that space, the share of its streamlines
//! that terminates in each atlas tuft. A count becomes a vector of
//! continuous shares with a fixed meaning across sessions and subjects.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::assign::NodeAssigner;
use crate::centroid::Centroid;
use crate::geometry::{mean, resample_step, P3};
use crate::tufts::{density_label_grid, peel_branch_nodes, split_endpoints, LabelGrid};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AtlasTuft {
    pub id: usize,
    /// Share of the pooled endpoints at this end.
    pub pooled_fraction: f32,
    pub centroid: P3,
    pub n_voxels: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AtlasEnd {
    pub end: String,
    pub n_pooled_endpoints: usize,
    pub tufts: Vec<AtlasTuft>,
    pub grid: LabelGrid,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TuftAtlas {
    pub scale_mm: f32,
    pub min_fraction: f32,
    pub n_bundles: usize,
    pub n_streamlines_pooled: usize,
    pub start: AtlasEnd,
    pub end: AtlasEnd,
}

/// Endpoints of one bundle split by end, using the template centroid.
pub fn bundle_endpoints(
    streamlines: &[Vec<P3>],
    centroid: &Centroid,
    step_mm: f32,
) -> (Vec<P3>, Vec<P3>) {
    let assigner = NodeAssigner::new(&centroid.nodes);
    let resampled: Vec<Vec<P3>> = streamlines
        .par_iter()
        .map(|s| resample_step(s, step_mm))
        .collect();
    let assigned = assigner.assign_all(&resampled);
    let (s, e) = split_endpoints(&resampled, &assigned);
    (
        s.into_iter().map(|x| x.1).collect(),
        e.into_iter().map(|x| x.1).collect(),
    )
}

fn build_end(
    end: &str,
    pooled: &[P3],
    scale: f32,
    min_fraction: f32,
    threshold: f32,
    prominence: f32,
) -> AtlasEnd {
    let mut grid =
        density_label_grid(pooled, scale, 1.0, threshold, prominence).unwrap_or(LabelGrid {
            origin: [0.0; 3],
            voxel_size: 1.0,
            dims: [1, 1, 1],
            voxels: Vec::new(),
        });
    let labels = grid.assign(pooled, scale);
    let n = grid.n_labels();
    let mut count = vec![0usize; n];
    for l in labels.iter().flatten() {
        count[*l] += 1;
    }
    let min_n = ((min_fraction * pooled.len() as f32).ceil() as usize).max(1);
    let mut order: Vec<usize> = (0..n).filter(|&c| count[c] >= min_n).collect();
    order.sort_by_key(|&c| std::cmp::Reverse(count[c]));
    let mut map: Vec<Option<i32>> = vec![None; n];
    for (new, &old) in order.iter().enumerate() {
        map[old] = Some(new as i32);
    }
    grid.relabel(&map);
    let mut tufts = Vec::new();
    for (new, &old) in order.iter().enumerate() {
        let pts: Vec<P3> = pooled
            .iter()
            .zip(labels.iter())
            .filter(|(_, l)| **l == Some(old))
            .map(|(p, _)| *p)
            .collect();
        tufts.push(AtlasTuft {
            id: new,
            pooled_fraction: count[old] as f32 / pooled.len().max(1) as f32,
            centroid: mean(&pts),
            n_voxels: grid.voxels.iter().filter(|v| v.3 == new as i32).count(),
        });
    }
    AtlasEnd {
        end: end.into(),
        n_pooled_endpoints: pooled.len(),
        tufts,
        grid,
    }
}

/// Build the atlas from several bundles (each as streamlines in the template
/// space). Every bundle contributes equally: its endpoints are weighted by
/// resampling to `per_bundle` endpoints (deterministic every-k-th) so a
/// session with more streamlines does not dominate the density.
pub fn build_atlas(
    bundles: &[Vec<Vec<P3>>],
    centroid: &Centroid,
    scale: f32,
    min_fraction: f32,
    per_bundle: usize,
) -> TuftAtlas {
    let mut pooled_s = Vec::new();
    let mut pooled_e = Vec::new();
    let mut n_sl = 0;
    for b in bundles {
        n_sl += b.len();
        let (s, e) = bundle_endpoints(b, centroid, 0.5);
        let stride = (s.len() / per_bundle.max(1)).max(1);
        pooled_s.extend(s.iter().step_by(stride));
        pooled_e.extend(e.iter().step_by(stride));
    }
    TuftAtlas {
        scale_mm: scale,
        min_fraction,
        n_bundles: bundles.len(),
        n_streamlines_pooled: n_sl,
        start: build_end("start", &pooled_s, scale, min_fraction, 0.05, 0.2),
        end: build_end("end", &pooled_e, scale, min_fraction, 0.05, 0.2),
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ShareTuft {
    pub id: usize,
    pub n_streamlines: usize,
    pub share: f32,
    /// share >= min_fraction
    pub present: bool,
    pub endpoint_centroid: P3,
    /// Node where this tuft peels from the rest (None if it never does or
    /// the tuft is absent).
    pub branch_node: Option<usize>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ShareEnd {
    pub end: String,
    pub n_present: usize,
    pub unassigned_share: f32,
    pub tufts: Vec<ShareTuft>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ShareReport {
    pub n_streamlines: usize,
    pub scale_mm: f32,
    pub min_fraction: f32,
    pub start: ShareEnd,
    pub end: ShareEnd,
}

/// Shares of one bundle (in the atlas space) across the atlas tufts.
pub fn atlas_shares(
    streamlines: &[Vec<P3>],
    centroid: &Centroid,
    atlas: &TuftAtlas,
    branch_threshold: f32,
) -> ShareReport {
    let n_nodes = centroid.n_nodes();
    let mid = n_nodes / 2;
    let assigner = NodeAssigner::new(&centroid.nodes);
    let resampled: Vec<Vec<P3>> = streamlines
        .par_iter()
        .map(|s| resample_step(s, 0.5))
        .collect();
    let assigned = assigner.assign_all(&resampled);
    let (sp, ep) = split_endpoints(&resampled, &assigned);
    let n_sl = streamlines.len().max(1);
    let one = |end: &AtlasEnd, pts: &[(usize, P3, u32)], toward_start: bool| -> ShareEnd {
        let positions: Vec<P3> = pts.iter().map(|x| x.1).collect();
        let labels = end.grid.assign(&positions, atlas.scale_mm);
        let k = end.tufts.len();
        let mut members: Vec<Vec<usize>> = vec![Vec::new(); k];
        let mut cents: Vec<Vec<P3>> = vec![Vec::new(); k];
        let mut unassigned = 0usize;
        for ((i, p, _), l) in pts.iter().zip(labels.iter()) {
            match l {
                Some(l) if *l < k => {
                    members[*l].push(*i);
                    cents[*l].push(*p);
                }
                _ => unassigned += 1,
            }
        }
        let present: Vec<bool> = members
            .iter()
            .map(|m| m.len() as f32 / n_sl as f32 >= atlas.min_fraction)
            .collect();
        let present_members: Vec<Vec<usize>> = members
            .iter()
            .zip(&present)
            .filter(|(_, p)| **p)
            .map(|(m, _)| m.clone())
            .collect();
        let peel = peel_branch_nodes(
            &resampled,
            &assigned,
            &present_members,
            n_nodes,
            mid,
            toward_start,
            atlas.min_fraction,
            branch_threshold,
        );
        let mut pi = 0;
        let tufts = (0..k)
            .map(|t| {
                let bn = if present[t] {
                    let b = peel.branch[pi];
                    pi += 1;
                    b
                } else {
                    None
                };
                ShareTuft {
                    id: t,
                    n_streamlines: members[t].len(),
                    share: members[t].len() as f32 / n_sl as f32,
                    present: present[t],
                    endpoint_centroid: mean(&cents[t]),
                    branch_node: bn,
                }
            })
            .collect::<Vec<_>>();
        ShareEnd {
            end: end.end.clone(),
            n_present: present.iter().filter(|p| **p).count(),
            unassigned_share: unassigned as f32 / n_sl as f32,
            tufts,
        }
    };
    ShareReport {
        n_streamlines: streamlines.len(),
        scale_mm: atlas.scale_mm,
        min_fraction: atlas.min_fraction,
        start: one(&atlas.start, &sp, true),
        end: one(&atlas.end, &ep, false),
    }
}
