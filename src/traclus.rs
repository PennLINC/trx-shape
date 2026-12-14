//! Tufts from TRACLUS-style partition-and-group clustering (Lee, Han &
//! Whang 2007, "Trajectory clustering: a partition-and-group framework").
//!
//! 1. Each streamline is partitioned into line segments of arc length
//!    `scale_mm` (the chords between consecutive points of the streamline
//!    resampled at that step), not by the paper's MDL partitioning: its
//!    costs are in bits per input point, so on densely sampled streamlines
//!    a whole streamline would collapse to one chord. A fixed step tied to
//!    the clustering scale needs no extra parameter.
//! 2. Segments are clustered with DBSCAN under the TRACLUS segment distance
//!    d = d⊥ + d∥ + dθ (unit weights), ε = `scale_mm`, and
//!    MinLns = `min_fraction` × (number of streamlines).
//! 3. A streamline's tuft at an end is the cluster of its terminal segment;
//!    clusters in which ≥ min_fraction of streamlines terminate are tufts.
//!    The cluster holding most segments at the trunk midpoint is the trunk;
//!    any other tuft's branch node is the innermost (5th percentile) node its
//!    segments reach.
//!
//! For speed the clustering runs on at most `MAX_STREAMLINES` evenly
//! subsampled streamlines; the others inherit the tuft of the nearest
//! sampled endpoint. MinLns as a fraction keeps the result independent of
//! that choice. Representative trajectories are not computed.

use std::collections::HashMap;

use kiddo::float::kdtree::KdTree;
use kiddo::SquaredEuclidean;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::assign::NodeAssigner;
use crate::centroid::Centroid;
use crate::geometry::{add, dist, dot, mean, norm, resample_step, scale as vscale, sub, P3};
use crate::tufts::{split_endpoints, EndReport, Tuft, TuftMethod, TuftReport};

pub const MAX_STREAMLINES: usize = 4000;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TraclusReport {
    pub n_sampled_streamlines: usize,
    pub n_segments: usize,
    pub mean_segment_mm: f32,
    pub eps_mm: f32,
    pub min_lns: usize,
    pub n_clusters: usize,
    pub n_noise_segments: usize,
    /// Segments per cluster, largest first.
    pub cluster_sizes: Vec<usize>,
    /// Per cluster (same order as cluster_sizes): segments, streamlines,
    /// min node, max node.
    pub clusters: Vec<(usize, usize, u32, u32)>,
}

#[derive(Clone, Copy, Debug)]
pub struct Seg {
    pub s: P3,
    pub e: P3,
    pub streamline: usize,
    pub node_s: u32,
    pub node_e: u32,
}

impl Seg {
    fn len(&self) -> f32 {
        dist(self.s, self.e)
    }
    fn mid(&self) -> P3 {
        vscale(add(self.s, self.e), 0.5)
    }
}

/// TRACLUS distance components between segments; `li` must be the longer.
fn components(li: &Seg, lj: &Seg) -> (f32, f32, f32) {
    let d = sub(li.e, li.s);
    let l2 = dot(d, d).max(1e-12);
    let proj = |p: P3| -> (P3, f32) {
        let t = dot(sub(p, li.s), d) / l2;
        (add(li.s, vscale(d, t)), t)
    };
    let (ps, _) = proj(lj.s);
    let (pe, _) = proj(lj.e);
    let lp1 = dist(lj.s, ps);
    let lp2 = dist(lj.e, pe);
    let d_perp = if lp1 + lp2 > 1e-9 {
        (lp1 * lp1 + lp2 * lp2) / (lp1 + lp2)
    } else {
        0.0
    };
    let lpar1 = dist(li.s, ps).min(dist(li.e, ps));
    let lpar2 = dist(li.s, pe).min(dist(li.e, pe));
    let d_par = lpar1.min(lpar2);
    let dj = sub(lj.e, lj.s);
    let lj_len = norm(dj);
    let cos = if lj_len > 1e-9 {
        dot(d, dj) / (l2.sqrt() * lj_len)
    } else {
        1.0
    };
    let d_theta = if cos >= 0.0 {
        lj_len * (1.0 - cos * cos).max(0.0).sqrt()
    } else {
        lj_len
    };
    (d_perp, d_par, d_theta)
}

/// Full TRACLUS distance with unit weights.
pub fn seg_distance(a: &Seg, b: &Seg) -> f32 {
    let (li, lj) = if a.len() >= b.len() { (a, b) } else { (b, a) };
    let (p, q, t) = components(li, lj);
    p + q + t
}

/// Partition one streamline into chords of arc length `step` (node indices
/// via `assigner`).
fn partition(points: &[P3], streamline: usize, assigner: &NodeAssigner, step: f32) -> Vec<Seg> {
    let pts = resample_step(points, step);
    let mut out = Vec::new();
    for w in pts.windows(2) {
        let (s, e) = (w[0], w[1]);
        if dist(s, e) < 1e-3 {
            continue;
        }
        out.push(Seg {
            s,
            e,
            streamline,
            node_s: assigner.nearest(s).0 as u32,
            node_e: assigner.nearest(e).0 as u32,
        });
    }
    out
}

/// DBSCAN over segments. Returns cluster id per segment (`None` = noise).
fn dbscan(segs: &[Seg], eps: f32, min_lns: usize, max_len: f32) -> Vec<Option<usize>> {
    let n = segs.len();
    let cell = eps + max_len;
    let key = |p: P3| -> (i32, i32, i32) {
        (
            (p[0] / cell).floor() as i32,
            (p[1] / cell).floor() as i32,
            (p[2] / cell).floor() as i32,
        )
    };
    let mut grid: HashMap<(i32, i32, i32), Vec<u32>> = HashMap::new();
    for (i, s) in segs.iter().enumerate() {
        grid.entry(key(s.mid())).or_default().push(i as u32);
    }
    let neighbours = |i: usize| -> Vec<u32> {
        let (cx, cy, cz) = key(segs[i].mid());
        let mut out = Vec::new();
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let Some(c) = grid.get(&(cx + dx, cy + dy, cz + dz)) {
                        for &j in c {
                            if j as usize != i && seg_distance(&segs[i], &segs[j as usize]) <= eps {
                                out.push(j);
                            }
                        }
                    }
                }
            }
        }
        out
    };
    let core: Vec<bool> = (0..n)
        .into_par_iter()
        .map(|i| neighbours(i).len() + 1 >= min_lns)
        .collect();
    let mut label: Vec<Option<usize>> = vec![None; n];
    let mut n_clusters = 0usize;
    let mut queue: Vec<u32> = Vec::new();
    for i in 0..n {
        if label[i].is_some() || !core[i] {
            continue;
        }
        let c = n_clusters;
        n_clusters += 1;
        label[i] = Some(c);
        queue.clear();
        queue.push(i as u32);
        let mut head = 0;
        while head < queue.len() {
            let j = queue[head] as usize;
            head += 1;
            if !core[j] {
                continue;
            }
            for k in neighbours(j) {
                let k = k as usize;
                if label[k].is_none() {
                    label[k] = Some(c);
                    queue.push(k as u32);
                }
            }
        }
    }
    label
}

fn percentile(v: &mut [u32], q: f32) -> u32 {
    v.sort_unstable();
    v[((v.len() - 1) as f32 * q).round() as usize]
}

/// TRACLUS tufts.
pub fn find_tufts_traclus(
    resampled: &[Vec<P3>],
    assigned: &[Vec<u32>],
    centroid: &Centroid,
    scale_mm: f32,
    min_fraction: f32,
) -> (TuftReport, TraclusReport) {
    let n_nodes = centroid.n_nodes();
    let n_sl = resampled.len();
    let mid = n_nodes / 2;
    let assigner = NodeAssigner::new(&centroid.nodes);
    let max_len = scale_mm;

    // Evenly subsample streamlines.
    let stride = n_sl.div_ceil(MAX_STREAMLINES);
    let sample: Vec<usize> = (0..n_sl).step_by(stride.max(1)).collect();
    let n_s = sample.len();
    let min_lns = ((min_fraction * n_s as f32).ceil() as usize).max(2);

    let segs: Vec<Seg> = sample
        .par_iter()
        .flat_map_iter(|&i| partition(&resampled[i], i, &assigner, max_len))
        .collect();
    let labels = dbscan(&segs, scale_mm, min_lns, max_len);
    let n_clusters = labels
        .iter()
        .flatten()
        .copied()
        .max()
        .map(|m| m + 1)
        .unwrap_or(0);
    let mut cluster_sizes = vec![0usize; n_clusters];
    for l in labels.iter().flatten() {
        cluster_sizes[*l] += 1;
    }

    // Trunk cluster: most segments touching the midpoint node.
    let mut mid_count = vec![0usize; n_clusters];
    for (s, l) in segs.iter().zip(labels.iter()) {
        if let Some(l) = l {
            let (a, b) = (
                s.node_s.min(s.node_e) as usize,
                s.node_s.max(s.node_e) as usize,
            );
            if a <= mid && mid <= b {
                mid_count[*l] += 1;
            }
        }
    }
    let trunk = (0..n_clusters)
        .max_by_key(|&c| mid_count[c])
        .filter(|&c| mid_count[c] > 0);

    // Terminal segment per sampled streamline at each end.
    let (start_pts, end_pts) = split_endpoints(resampled, assigned);
    let mut seg_by_sl: HashMap<usize, Vec<usize>> = HashMap::new();
    for (si, s) in segs.iter().enumerate() {
        seg_by_sl.entry(s.streamline).or_default().push(si);
    }

    let mut reports = Vec::new();
    for (end_name, pts, toward_start) in [("start", &start_pts, true), ("end", &end_pts, false)] {
        let terminal = if toward_start { 0 } else { n_nodes - 1 };
        // Cluster of the terminal segment for sampled streamlines.
        let mut sampled_label: Vec<(P3, Option<usize>)> = Vec::with_capacity(n_s);
        let mut term_label: HashMap<usize, Option<usize>> = HashMap::new();
        for &i in &sample {
            let ep = pts.iter().find(|x| x.0 == i).map(|x| x.1);
            let Some(ep) = ep else { continue };
            let lab = seg_by_sl
                .get(&i)
                .and_then(|ss| {
                    ss.iter()
                        .min_by(|&&a, &&b| {
                            let da = dist(segs[a].s, ep).min(dist(segs[a].e, ep));
                            let db = dist(segs[b].s, ep).min(dist(segs[b].e, ep));
                            da.partial_cmp(&db).unwrap()
                        })
                        .copied()
                })
                .and_then(|si| labels[si]);
            sampled_label.push((ep, lab));
            term_label.insert(i, lab);
        }
        // Propagate to every streamline via nearest sampled endpoint.
        let mut tree: KdTree<f32, u32, 3, 64, u32> =
            KdTree::with_capacity(sampled_label.len().max(1));
        for (j, (p, _)) in sampled_label.iter().enumerate() {
            tree.add(p, j as u32);
        }
        let mut sl_label: Vec<Option<usize>> = vec![None; n_sl];
        for &(i, p, _) in pts.iter() {
            sl_label[i] = match term_label.get(&i) {
                Some(l) => *l,
                None => {
                    if sampled_label.is_empty() {
                        None
                    } else {
                        let nn = tree.nearest_one::<SquaredEuclidean>(&p);
                        sampled_label[nn.item as usize].1
                    }
                }
            };
        }
        // Count terminating streamlines per cluster.
        let mut count = vec![0usize; n_clusters];
        for l in sl_label.iter().flatten() {
            count[*l] += 1;
        }
        let min_group = ((min_fraction * n_sl as f32).ceil() as usize).max(1);
        let mut order: Vec<usize> = (0..n_clusters).filter(|&c| count[c] >= min_group).collect();
        order.sort_by_key(|&c| std::cmp::Reverse(count[c]));
        let mut tufts = Vec::new();
        let mut covered = 0usize;
        for (rank, &c) in order.iter().enumerate() {
            let members: Vec<usize> = (0..n_sl).filter(|&i| sl_label[i] == Some(c)).collect();
            let ep: Vec<P3> = pts
                .iter()
                .filter(|x| sl_label[x.0] == Some(c))
                .map(|x| x.1)
                .collect();
            covered += members.len();
            let (branch, separates) = if Some(c) == trunk {
                (terminal, false)
            } else {
                // Innermost node the cluster's segments reach on this half.
                let mut inner: Vec<u32> = segs
                    .iter()
                    .zip(labels.iter())
                    .filter(|(_, l)| **l == Some(c))
                    .map(|(s, _)| {
                        if toward_start {
                            s.node_s.max(s.node_e)
                        } else {
                            s.node_s.min(s.node_e)
                        }
                    })
                    .filter(|&k| {
                        if toward_start {
                            (k as usize) <= mid
                        } else {
                            (k as usize) >= mid
                        }
                    })
                    .collect();
                if inner.is_empty() {
                    (terminal, false)
                } else {
                    let k = percentile(&mut inner, if toward_start { 0.95 } else { 0.05 }) as usize;
                    (k, true)
                }
            };
            tufts.push(Tuft {
                end: end_name.to_string(),
                cluster: rank,
                n_streamlines: members.len(),
                fraction: members.len() as f32 / n_sl as f32,
                endpoint_centroid: mean(&ep),
                branch_node: branch,
                branch_arc_mm: centroid.arc_mm[branch],
                separates,
                terminal_separation_mm: f32::NAN,
                members,
            });
        }
        reports.push(EndReport {
            end: end_name.to_string(),
            terminal_node: terminal,
            n_endpoints: pts.len(),
            n_clusters_total: count.iter().filter(|&&c| c > 0).count(),
            n_tufts: tufts.len(),
            tuft_coverage: if pts.is_empty() {
                0.0
            } else {
                covered as f32 / pts.len() as f32
            },
            tufts,
        });
    }
    let end = reports.pop().unwrap();
    let start = reports.pop().unwrap();
    let mut sizes = cluster_sizes.clone();
    sizes.sort_unstable_by(|a, b| b.cmp(a));
    let mut clusters: Vec<(usize, usize, u32, u32)> = (0..n_clusters)
        .map(|c| {
            let mut sls = std::collections::HashSet::new();
            let (mut lo, mut hi) = (u32::MAX, 0u32);
            for (s, l) in segs.iter().zip(labels.iter()) {
                if *l == Some(c) {
                    sls.insert(s.streamline);
                    lo = lo.min(s.node_s.min(s.node_e));
                    hi = hi.max(s.node_s.max(s.node_e));
                }
            }
            (cluster_sizes[c], sls.len(), lo, hi)
        })
        .collect();
    clusters.sort_unstable_by_key(|c| std::cmp::Reverse(c.0));
    (
        TuftReport {
            n_streamlines: n_sl,
            trunk_mid_node: mid,
            method: TuftMethod::Traclus,
            scale_mm,
            density_threshold: f32::NAN,
            min_prominence: f32::NAN,
            min_fraction,
            branch_threshold_mm: f32::NAN,
            start,
            end,
            body: None,
            detail: None,
        },
        TraclusReport {
            n_sampled_streamlines: n_s,
            n_segments: segs.len(),
            mean_segment_mm: segs.iter().map(|s| s.len()).sum::<f32>() / segs.len().max(1) as f32,
            eps_mm: scale_mm,
            min_lns,
            n_clusters,
            n_noise_segments: labels.iter().filter(|l| l.is_none()).count(),
            cluster_sizes: sizes,
            clusters,
        },
    )
}
