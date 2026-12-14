//! Endpoint clustering at a fixed mm scale and branch-node detection.

use std::collections::HashMap;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::assign::NodeAssigner;
use crate::centroid::Centroid;
use crate::geometry::{dist, mean, resample_step, P3};
use crate::io::Bundle;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TuftMethod {
    /// Endpoints are rasterized on a fixed 1 mm grid, blurred with
    /// sigma = scale/2, and supra-threshold voxels are flooded from their
    /// local maxima (watershed). Each basin is a tuft. Count-robust because
    /// the threshold is a fraction of the peak density.
    Density,
    /// Single-linkage clustering with cut distance = scale. Simple, but with
    /// dense endpoints every cluster chains together.
    Linkage,
    /// Trajectory grouping structure (Reeb graph of ε-connected streamlines
    /// along the centroid), see `grouping.rs`. Parameters: scale, min_fraction.
    Grouping,
    /// TRACLUS partition-and-group segment clustering, see `traclus.rs`.
    /// Parameters: scale (ε), min_fraction (MinLns).
    Traclus,
    /// Reeb graph of ε-connected, orientation-coherent components with
    /// α-persistence and edge absorption, see `reeb.rs`. Tufts are its leaf
    /// edges, which carry superellipse cross-section profiles.
    Reeb,
}

#[derive(Clone, Copy, Debug)]
pub struct TuftOptions {
    /// Resampling step before assignment, mm. Default 0.5.
    pub step_mm: f32,
    pub method: TuftMethod,
    /// Clustering scale, mm: single-linkage cut distance, or 2·sigma of the
    /// endpoint density blur. Default 5.
    pub scale_mm: f32,
    /// Density method: voxels below this fraction of the peak blurred
    /// endpoint density are not cluster cores. Default 0.05.
    pub density_threshold: f32,
    /// Density method: a basin whose saddle to a higher basin is above
    /// (1 − min_prominence) × its own peak is merged into that basin.
    /// Default 0.2.
    pub min_prominence: f32,
    /// Keep clusters holding at least this fraction of the bundle's
    /// streamlines. Default 0.02.
    pub min_fraction: f32,
    /// A cluster branches at the first node (walking from the trunk midpoint
    /// toward its end) where its mean position is more than this far (mm)
    /// from the mean position of all other streamlines. Default 4.
    pub branch_threshold_mm: f32,
    /// Options of the `reeb` method.
    pub reeb: crate::reeb::ReebOptions,
}

impl Default for TuftOptions {
    fn default() -> Self {
        Self {
            step_mm: 0.5,
            method: TuftMethod::Density,
            scale_mm: 5.0,
            density_threshold: 0.05,
            min_prominence: 0.2,
            min_fraction: 0.02,
            branch_threshold_mm: 4.0,
            reeb: Default::default(),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Tuft {
    /// "start" (node 0 side) or "end" (last node side).
    pub end: String,
    pub cluster: usize,
    pub n_streamlines: usize,
    /// Fraction of all streamlines in the bundle.
    pub fraction: f32,
    pub endpoint_centroid: P3,
    /// Node where the tuft peels off the still-attached part of the bundle;
    /// the terminal node if it never separates by more than the threshold.
    pub branch_node: usize,
    pub branch_arc_mm: f32,
    /// True when the separation threshold was reached before the terminal node.
    pub separates: bool,
    /// Separation from the rest of the bundle at the outermost node where
    /// both still have points, mm.
    pub terminal_separation_mm: f32,
    /// Indices of the member streamlines (not serialized; see `--out-trx`).
    #[serde(skip)]
    pub members: Vec<usize>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EndReport {
    pub end: String,
    pub terminal_node: usize,
    pub n_endpoints: usize,
    /// Clusters of any size.
    pub n_clusters_total: usize,
    /// Clusters at or above `min_fraction`.
    pub n_tufts: usize,
    /// Fraction of this end's endpoints covered by the kept tufts.
    pub tuft_coverage: f32,
    pub tufts: Vec<Tuft>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TuftReport {
    pub n_streamlines: usize,
    pub trunk_mid_node: usize,
    pub method: TuftMethod,
    pub scale_mm: f32,
    pub density_threshold: f32,
    pub min_prominence: f32,
    pub min_fraction: f32,
    pub branch_threshold_mm: f32,
    pub start: EndReport,
    pub end: EndReport,
    /// Side tufts along the body (`reeb` with `--morse distance` only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub body: Option<EndReport>,
    /// Method-specific detail (Reeb graph edges, TRACLUS clustering stats).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<serde_json::Value>,
}

/// An endpoint: (streamline index, position, assigned node).
pub type Endpoint = (usize, P3, u32);

/// For each streamline, which of its two endpoints belongs to the start
/// (node-0) end and which to the far end. Returns (start_endpoints,
/// end_endpoints).
pub fn split_endpoints(
    resampled: &[Vec<P3>],
    assigned: &[Vec<u32>],
) -> (Vec<Endpoint>, Vec<Endpoint>) {
    let mut start = Vec::with_capacity(resampled.len());
    let mut end = Vec::with_capacity(resampled.len());
    for (i, (s, a)) in resampled.iter().zip(assigned.iter()).enumerate() {
        if s.is_empty() {
            continue;
        }
        let (p0, k0) = (s[0], a[0]);
        let (p1, k1) = (*s.last().unwrap(), *a.last().unwrap());
        if k0 <= k1 {
            start.push((i, p0, k0));
            end.push((i, p1, k1));
        } else {
            start.push((i, p1, k1));
            end.push((i, p0, k0));
        }
    }
    (start, end)
}

/// Single-linkage clustering of points with cut distance `link`.
///
/// Uses a grid whose cell edge is `link/√3`, so every pair inside one cell
/// is within `link` and the cell is unioned in O(n); cells that are already
/// in the same component are skipped, and a cross-cell scan stops at the
/// first pair within `link`. Returns a cluster id per point.
pub fn single_linkage(points: &[P3], link: f32) -> Vec<usize> {
    let n = points.len();
    let mut parent: Vec<usize> = (0..n).collect();
    fn find(parent: &mut [usize], mut i: usize) -> usize {
        while parent[i] != i {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        i
    }
    let cell = link / 3f32.sqrt();
    let key = |p: P3| -> (i32, i32, i32) {
        (
            (p[0] / cell).floor() as i32,
            (p[1] / cell).floor() as i32,
            (p[2] / cell).floor() as i32,
        )
    };
    let mut grid: HashMap<(i32, i32, i32), Vec<usize>> = HashMap::new();
    for (i, &p) in points.iter().enumerate() {
        grid.entry(key(p)).or_default().push(i);
    }
    // Within a cell everything is connected.
    for members in grid.values() {
        for w in members.windows(2) {
            let (a, b) = (find(&mut parent, w[0]), find(&mut parent, w[1]));
            if a != b {
                parent[a] = b;
            }
        }
    }
    let l2 = link * link;
    let reach = (link / cell).ceil() as i32; // 2
    let mut keys: Vec<(i32, i32, i32)> = grid.keys().copied().collect();
    keys.sort_unstable();
    for &(cx, cy, cz) in &keys {
        let members = &grid[&(cx, cy, cz)];
        for dx in -reach..=reach {
            for dy in -reach..=reach {
                for dz in -reach..=reach {
                    let k2 = (cx + dx, cy + dy, cz + dz);
                    if k2 <= (cx, cy, cz) {
                        continue;
                    }
                    let Some(others) = grid.get(&k2) else {
                        continue;
                    };
                    if find(&mut parent, members[0]) == find(&mut parent, others[0]) {
                        continue;
                    }
                    'scan: for &i in members {
                        let d = points[i];
                        for &j in others {
                            let e = points[j];
                            let dd = (d[0] - e[0]).powi(2)
                                + (d[1] - e[1]).powi(2)
                                + (d[2] - e[2]).powi(2);
                            if dd <= l2 {
                                let (a, b) = (find(&mut parent, i), find(&mut parent, j));
                                if a != b {
                                    parent[a] = b;
                                }
                                break 'scan;
                            }
                        }
                    }
                }
            }
        }
    }
    let mut ids: HashMap<usize, usize> = HashMap::new();
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let r = find(&mut parent, i);
        let next = ids.len();
        out.push(*ids.entry(r).or_insert(next));
    }
    out
}

/// Density-mode clustering of endpoints: rasterize on a fixed grid, blur
/// with sigma = scale/2, keep voxels above `threshold` × peak, and flood
/// them from their local maxima in descending density order (watershed).
/// Endpoints in sub-threshold voxels join the nearest basin voxel within
/// `scale` mm; the rest are `None`.
pub fn density_clusters(
    points: &[P3],
    scale: f32,
    grid_mm: f32,
    threshold: f32,
    min_prominence: f32,
) -> Vec<Option<usize>> {
    match density_label_grid(points, scale, grid_mm, threshold, min_prominence) {
        Some(lg) => lg.assign(points, scale),
        None => vec![None; points.len()],
    }
}

/// A voxel grid of basin labels (−1 = no basin) produced by the density
/// watershed; reusable across bundles (see `atlas.rs`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LabelGrid {
    pub origin: P3,
    pub voxel_size: f32,
    pub dims: [usize; 3],
    /// (ix, iy, iz, label) for every labelled voxel.
    pub voxels: Vec<(u16, u16, u16, i32)>,
}

impl LabelGrid {
    pub fn n_labels(&self) -> usize {
        self.voxels.iter().map(|v| v.3 + 1).max().unwrap_or(0) as usize
    }

    fn grid(&self) -> crate::mesh::DensityGrid {
        crate::mesh::DensityGrid {
            origin: self.origin,
            voxel_size: self.voxel_size,
            nx: self.dims[0],
            ny: self.dims[1],
            nz: self.dims[2],
            density: Vec::new(),
        }
    }

    /// Relabel with `map[old] = Some(new)` (None drops the basin).
    pub fn relabel(&mut self, map: &[Option<i32>]) {
        self.voxels = self
            .voxels
            .iter()
            .filter_map(|&(x, y, z, l)| {
                map.get(l as usize).copied().flatten().map(|n| (x, y, z, n))
            })
            .collect();
    }

    /// Label of each point: its voxel's label, else the nearest labelled
    /// voxel within `scale` mm, else None.
    pub fn assign(&self, points: &[P3], scale: f32) -> Vec<Option<usize>> {
        let grid = self.grid();
        let mut dense: HashMap<usize, i32> = HashMap::new();
        let mut tree: kiddo::float::kdtree::KdTree<f32, u32, 3, 64, u32> =
            kiddo::float::kdtree::KdTree::with_capacity(self.voxels.len().max(1));
        for &(x, y, z, l) in &self.voxels {
            let i = grid.idx(x as usize, y as usize, z as usize);
            dense.insert(i, l);
            tree.add(
                &grid.sample_position(x as usize, y as usize, z as usize),
                i as u32,
            );
        }
        let s2 = scale * scale;
        points
            .iter()
            .map(|&p| {
                if let Some((ix, iy, iz)) = grid.voxel_of(p) {
                    if let Some(&l) = dense.get(&grid.idx(ix, iy, iz)) {
                        return Some(l as usize);
                    }
                }
                if dense.is_empty() {
                    return None;
                }
                let nn = tree.nearest_one::<kiddo::SquaredEuclidean>(&p);
                if nn.distance <= s2 {
                    dense.get(&(nn.item as usize)).map(|&l| l as usize)
                } else {
                    None
                }
            })
            .collect()
    }
}

/// Density watershed of `points` on a fixed grid; returns the basin label
/// grid (labels are dense ids in order of discovery).
pub fn density_label_grid(
    points: &[P3],
    scale: f32,
    grid_mm: f32,
    threshold: f32,
    min_prominence: f32,
) -> Option<LabelGrid> {
    use crate::mesh::{gaussian_blur_3d, voxelize};
    if points.is_empty() {
        return None;
    }
    let sigma_vox = (scale * 0.5 / grid_mm).max(0.5);
    let pad = (3.0 * sigma_vox).ceil() as usize + 1;
    let grid = voxelize(points, grid_mm, pad)?;
    let blurred = gaussian_blur_3d(&grid.density, grid.nx, grid.ny, grid.nz, sigma_vox);
    let peak = blurred.iter().cloned().fold(0.0f32, f32::max);
    let iso = threshold * peak;
    let mut supra: Vec<usize> = (0..blurred.len())
        .filter(|&i| blurred[i] >= iso && blurred[i] > 0.0)
        .collect();
    supra.sort_by(|&a, &b| blurred[b].partial_cmp(&blurred[a]).unwrap());
    let (nx, ny, nz) = (grid.nx, grid.ny, grid.nz);
    let mut label: Vec<u32> = vec![u32::MAX; blurred.len()];
    let mut peaks: Vec<f32> = Vec::new(); // peak density per label
    let mut parent: Vec<u32> = Vec::new(); // union-find for prominence merges
    fn root(parent: &mut [u32], mut l: u32) -> u32 {
        while parent[l as usize] != l {
            parent[l as usize] = parent[parent[l as usize] as usize];
            l = parent[l as usize];
        }
        l
    }
    for &i in &supra {
        let ix = i % nx;
        let iy = (i / nx) % ny;
        let iz = i / (nx * ny);
        // Distinct neighbouring basins (by root label) and the densest one.
        let mut best: Option<(f32, u32)> = None;
        let mut touching: Vec<u32> = Vec::new();
        for dz in -1i64..=1 {
            for dy in -1i64..=1 {
                for dx in -1i64..=1 {
                    if dx == 0 && dy == 0 && dz == 0 {
                        continue;
                    }
                    let (jx, jy, jz) = (ix as i64 + dx, iy as i64 + dy, iz as i64 + dz);
                    if jx < 0
                        || jy < 0
                        || jz < 0
                        || jx >= nx as i64
                        || jy >= ny as i64
                        || jz >= nz as i64
                    {
                        continue;
                    }
                    let j = grid.idx(jx as usize, jy as usize, jz as usize);
                    if label[j] == u32::MAX {
                        continue;
                    }
                    let r = root(&mut parent, label[j]);
                    if !touching.contains(&r) {
                        touching.push(r);
                    }
                    if best.map(|(v, _)| blurred[j] > v).unwrap_or(true) {
                        best = Some((blurred[j], r));
                    }
                }
            }
        }
        match best {
            Some((_, l)) => {
                label[i] = l;
                // This voxel is a saddle between every pair of touching
                // basins at density blurred[i]. Merge any basin whose peak
                // is not prominent enough above the saddle into the one
                // with the highest peak.
                if touching.len() > 1 {
                    let top = *touching
                        .iter()
                        .max_by(|&&a, &&b| {
                            peaks[a as usize].partial_cmp(&peaks[b as usize]).unwrap()
                        })
                        .unwrap();
                    for &t in &touching {
                        if t != top && blurred[i] >= peaks[t as usize] * (1.0 - min_prominence) {
                            parent[t as usize] = top;
                        }
                    }
                }
            }
            None => {
                let l = peaks.len() as u32;
                peaks.push(blurred[i]);
                parent.push(l);
                label[i] = l;
            }
        }
    }
    // Resolve merged labels to dense ids.
    let mut dense: Vec<u32> = vec![u32::MAX; peaks.len()];
    let mut n_dense = 0u32;
    for l in 0..peaks.len() as u32 {
        let r = root(&mut parent, l);
        if dense[r as usize] == u32::MAX {
            dense[r as usize] = n_dense;
            n_dense += 1;
        }
    }
    for &i in &supra {
        if label[i] != u32::MAX {
            let r = root(&mut parent, label[i]);
            label[i] = dense[r as usize];
        }
    }
    let voxels: Vec<(u16, u16, u16, i32)> = supra
        .iter()
        .copied()
        .filter(|&i| label[i] != u32::MAX)
        .map(|i| {
            (
                (i % nx) as u16,
                ((i / nx) % ny) as u16,
                (i / (nx * ny)) as u16,
                label[i] as i32,
            )
        })
        .collect();
    Some(LabelGrid {
        origin: grid.origin,
        voxel_size: grid.voxel_size,
        dims: [nx, ny, nz],
        voxels,
    })
}

/// Per-node sums of positions and counts for a subset of streamlines.
struct NodeSums {
    sum: Vec<[f64; 3]>,
    cnt: Vec<usize>,
}

impl NodeSums {
    fn new(n: usize) -> Self {
        Self {
            sum: vec![[0.0; 3]; n],
            cnt: vec![0; n],
        }
    }
    fn add(&mut self, k: usize, p: P3) {
        self.sum[k][0] += p[0] as f64;
        self.sum[k][1] += p[1] as f64;
        self.sum[k][2] += p[2] as f64;
        self.cnt[k] += 1;
    }
    fn mean(&self, k: usize) -> Option<P3> {
        if self.cnt[k] == 0 {
            None
        } else {
            let c = self.cnt[k] as f64;
            Some([
                (self.sum[k][0] / c) as f32,
                (self.sum[k][1] / c) as f32,
                (self.sum[k][2] / c) as f32,
            ])
        }
    }
}

/// Result of iterative peeling for one end.
pub struct Peeling {
    /// Branch node per tuft (None = never separated).
    pub branch: Vec<Option<usize>>,
    sums: Vec<NodeSums>,
    total: NodeSums,
    min_rest: usize,
}

impl Peeling {
    /// Separation (mm) of tuft `t` from all other streamlines at node `k`.
    pub fn separation(&self, t: usize, k: usize) -> Option<f32> {
        let cl = &self.sums[t];
        let a = cl.mean(k)?;
        let rest = self.total.cnt[k] as i64 - cl.cnt[k] as i64;
        if rest < self.min_rest as i64 {
            return None;
        }
        let c = rest as f64;
        let b = [
            ((self.total.sum[k][0] - cl.sum[k][0]) / c) as f32,
            ((self.total.sum[k][1] - cl.sum[k][1]) / c) as f32,
            ((self.total.sum[k][2] - cl.sum[k][2]) / c) as f32,
        ];
        Some(dist(a, b))
    }
}

/// Iterative peeling: walking from the trunk midpoint toward one end, at
/// each node the tuft (given as member streamline lists) most separated from
/// the mean of the still-attached streamlines is peeled off if the distance
/// exceeds `threshold`; the rest are re-tested at that node. A single tuft
/// left attached after others peeled branches where the last one did.
#[allow(clippy::too_many_arguments)]
pub fn peel_branch_nodes(
    resampled: &[Vec<P3>],
    assigned: &[Vec<u32>],
    members: &[Vec<usize>],
    n_nodes: usize,
    mid: usize,
    toward_start: bool,
    min_fraction: f32,
    threshold: f32,
) -> Peeling {
    let mut total = NodeSums::new(n_nodes);
    for (s, a) in resampled.iter().zip(assigned.iter()) {
        for (p, &k) in s.iter().zip(a.iter()) {
            total.add(k as usize, *p);
        }
    }
    let sums: Vec<NodeSums> = members
        .iter()
        .map(|ids| {
            let mut cl = NodeSums::new(n_nodes);
            for &si in ids {
                for (p, &k) in resampled[si].iter().zip(assigned[si].iter()) {
                    cl.add(k as usize, *p);
                }
            }
            cl
        })
        .collect();
    let nodes: Vec<usize> = if toward_start {
        (0..=mid).rev().collect()
    } else {
        (mid..n_nodes).collect()
    };
    let min_rest = ((min_fraction * total.cnt.iter().copied().max().unwrap_or(0) as f32).ceil()
        as usize)
        .max(1);
    let mut branch: Vec<Option<usize>> = vec![None; members.len()];
    let mut peeled = NodeSums::new(n_nodes);
    let mut last_peel: Option<usize> = None;
    let sep_of = |t: usize, k: usize, peeled: &NodeSums| -> Option<f32> {
        let cl = &sums[t];
        let a = cl.mean(k)?;
        let rest_cnt = total.cnt[k] as i64 - peeled.cnt[k] as i64 - cl.cnt[k] as i64;
        if rest_cnt < min_rest as i64 {
            return None;
        }
        let c = rest_cnt as f64;
        let b = [
            ((total.sum[k][0] - peeled.sum[k][0] - cl.sum[k][0]) / c) as f32,
            ((total.sum[k][1] - peeled.sum[k][1] - cl.sum[k][1]) / c) as f32,
            ((total.sum[k][2] - peeled.sum[k][2] - cl.sum[k][2]) / c) as f32,
        ];
        Some(dist(a, b))
    };
    for &k in &nodes {
        loop {
            let mut best: Option<(f32, usize)> = None;
            #[allow(clippy::needless_range_loop)]
            for t in 0..members.len() {
                if branch[t].is_some() {
                    continue;
                }
                if let Some(sp) = sep_of(t, k, &peeled) {
                    if sp > threshold && best.map(|(b, _)| sp > b).unwrap_or(true) {
                        best = Some((sp, t));
                    }
                }
            }
            match best {
                Some((_, t)) => {
                    branch[t] = Some(k);
                    last_peel = Some(k);
                    for kk in 0..n_nodes {
                        peeled.cnt[kk] += sums[t].cnt[kk];
                        for d in 0..3 {
                            peeled.sum[kk][d] += sums[t].sum[kk][d];
                        }
                    }
                }
                None => break,
            }
        }
    }
    let attached: Vec<usize> = (0..members.len())
        .filter(|&t| branch[t].is_none())
        .collect();
    if attached.len() == 1 {
        if let Some(k) = last_peel {
            branch[attached[0]] = Some(k);
        }
    }
    Peeling {
        branch,
        sums,
        total,
        min_rest,
    }
}

/// Cluster endpoints at each end and locate each cluster's branch node.
pub fn find_tufts(bundle: &Bundle, centroid: &Centroid, opts: &TuftOptions) -> TuftReport {
    find_tufts_with_assignments(bundle, centroid, opts).0
}

/// Like [`find_tufts`] but also returns the resampled streamlines and their
/// per-point node assignments, so callers can cut tuft segments.
pub fn find_tufts_with_assignments(
    bundle: &Bundle,
    centroid: &Centroid,
    opts: &TuftOptions,
) -> (TuftReport, Vec<Vec<P3>>, Vec<Vec<u32>>) {
    let assigner = NodeAssigner::new(&centroid.nodes);
    let resampled: Vec<Vec<P3>> = bundle
        .streamlines
        .par_iter()
        .map(|s| resample_step(s, opts.step_mm))
        .collect();
    let assigned = assigner.assign_all(&resampled);
    let report = find_tufts_from_assignments(&resampled, &assigned, centroid, opts);
    (report, resampled, assigned)
}

/// A piece of a streamline: the trunk part, or the part belonging to a tuft.
#[derive(Clone, Debug)]
pub struct Segment {
    pub streamline: usize,
    /// "trunk", "start_tuft_<k>" or "end_tuft_<k>".
    pub group: String,
    pub points: Vec<P3>,
}

/// Cut every streamline into a trunk piece and its tuft pieces. A tuft piece
/// is the run of points whose assigned node lies at or beyond the tuft's
/// branch node toward that end (nodes <= branch for the start end, >= branch
/// for the far end); a tuft that does not separate contributes no piece.
pub fn tuft_segments(
    resampled: &[Vec<P3>],
    assigned: &[Vec<u32>],
    report: &TuftReport,
) -> Vec<Segment> {
    let n = resampled.len();
    let mut start_cut: Vec<Option<(usize, u32)>> = vec![None; n];
    let mut end_cut: Vec<Option<(usize, u32)>> = vec![None; n];
    for t in &report.start.tufts {
        if t.separates {
            for &i in &t.members {
                start_cut[i] = Some((t.cluster, t.branch_node as u32));
            }
        }
    }
    for t in &report.end.tufts {
        if t.separates {
            for &i in &t.members {
                end_cut[i] = Some((t.cluster, t.branch_node as u32));
            }
        }
    }
    let mut out = Vec::new();
    for i in 0..n {
        let s = &resampled[i];
        let a = &assigned[i];
        let mut in_start = vec![false; s.len()];
        let mut in_end = vec![false; s.len()];
        if let Some((_, b)) = start_cut[i] {
            for (j, &k) in a.iter().enumerate() {
                in_start[j] = k <= b;
            }
        }
        if let Some((_, b)) = end_cut[i] {
            for (j, &k) in a.iter().enumerate() {
                in_end[j] = k >= b && !in_start[j];
            }
        }
        let mut push = |group: String, mask: &dyn Fn(usize) -> bool| {
            let pts: Vec<P3> = (0..s.len()).filter(|&j| mask(j)).map(|j| s[j]).collect();
            if pts.len() >= 2 {
                out.push(Segment {
                    streamline: i,
                    group,
                    points: pts,
                });
            }
        };
        if let Some((c, _)) = start_cut[i] {
            push(format!("start_tuft_{c}"), &|j| in_start[j]);
        }
        if let Some((c, _)) = end_cut[i] {
            push(format!("end_tuft_{c}"), &|j| in_end[j]);
        }
        push("trunk".to_string(), &|j| !in_start[j] && !in_end[j]);
    }
    out
}

pub fn find_tufts_from_assignments(
    resampled: &[Vec<P3>],
    assigned: &[Vec<u32>],
    centroid: &Centroid,
    opts: &TuftOptions,
) -> TuftReport {
    match opts.method {
        TuftMethod::Grouping => {
            let (mut r, g) = crate::grouping::find_tufts_grouping(
                resampled,
                assigned,
                centroid,
                opts.scale_mm,
                opts.min_fraction,
            );
            r.detail = serde_json::to_value(g).ok();
            return r;
        }
        TuftMethod::Traclus => {
            let (mut r, t) = crate::traclus::find_tufts_traclus(
                resampled,
                assigned,
                centroid,
                opts.scale_mm,
                opts.min_fraction,
            );
            r.detail = serde_json::to_value(t).ok();
            return r;
        }
        TuftMethod::Reeb => {
            let ropts = crate::reeb::ReebOptions {
                min_fraction: opts.min_fraction,
                ..opts.reeb
            };
            let g = crate::reeb::build_reeb_graph(resampled, assigned, centroid, &ropts);
            let mut r = crate::reeb::tufts_from_graph(&g, centroid, opts.min_fraction);
            r.detail = serde_json::to_value(g).ok();
            return r;
        }
        _ => {}
    }
    let n_nodes = centroid.n_nodes();
    let n_sl = resampled.len();
    let mid = n_nodes / 2;

    let (start_pts, end_pts) = split_endpoints(resampled, assigned);

    let analyse = |end_name: &str, pts: &[Endpoint], toward_start: bool| -> EndReport {
        let terminal = if toward_start { 0 } else { n_nodes - 1 };
        let positions: Vec<P3> = pts.iter().map(|e| e.1).collect();
        let labels: Vec<Option<usize>> = match opts.method {
            TuftMethod::Linkage => single_linkage(&positions, opts.scale_mm)
                .into_iter()
                .map(Some)
                .collect(),
            TuftMethod::Grouping | TuftMethod::Traclus | TuftMethod::Reeb => unreachable!(),
            TuftMethod::Density => density_clusters(
                &positions,
                opts.scale_mm,
                1.0,
                opts.density_threshold,
                opts.min_prominence,
            ),
        };
        let n_clusters = labels
            .iter()
            .flatten()
            .copied()
            .max()
            .map(|m| m + 1)
            .unwrap_or(0);
        let mut members: Vec<Vec<usize>> = vec![Vec::new(); n_clusters];
        for (i, l) in labels.iter().enumerate() {
            if let Some(l) = l {
                members[*l].push(i);
            }
        }
        let mut order: Vec<usize> = (0..n_clusters).collect();
        order.sort_by_key(|&c| std::cmp::Reverse(members[c].len()));
        let min_n = ((opts.min_fraction * n_sl as f32).ceil() as usize).max(1);
        // Kept clusters, largest first.
        let kept: Vec<usize> = order
            .iter()
            .copied()
            .take_while(|&c| members[c].len() >= min_n)
            .collect();
        let covered: usize = kept.iter().map(|&c| members[c].len()).sum();
        let sl_ids: Vec<Vec<usize>> = kept
            .iter()
            .map(|&c| members[c].iter().map(|&i| pts[i].0).collect())
            .collect();
        let peel = peel_branch_nodes(
            resampled,
            assigned,
            &sl_ids,
            n_nodes,
            mid,
            toward_start,
            opts.min_fraction,
            opts.branch_threshold_mm,
        );
        let nodes: Vec<usize> = if toward_start {
            (0..=mid).rev().collect()
        } else {
            (mid..n_nodes).collect()
        };

        let mut tufts = Vec::new();
        for (rank, &c) in kept.iter().enumerate() {
            let ep: Vec<P3> = members[c].iter().map(|&i| pts[i].1).collect();
            let terminal_sep = nodes
                .iter()
                .rev()
                .find_map(|&k| peel.separation(rank, k))
                .unwrap_or(f32::NAN);
            let (bn, separates) = match peel.branch[rank] {
                Some(k) => (k, true),
                None => (terminal, false),
            };
            tufts.push(Tuft {
                end: end_name.to_string(),
                cluster: rank,
                n_streamlines: sl_ids[rank].len(),
                fraction: sl_ids[rank].len() as f32 / n_sl as f32,
                endpoint_centroid: mean(&ep),
                branch_node: bn,
                branch_arc_mm: centroid.arc_mm[bn],
                separates,
                terminal_separation_mm: terminal_sep,
                members: sl_ids[rank].clone(),
            });
        }
        EndReport {
            end: end_name.to_string(),
            terminal_node: terminal,
            n_endpoints: pts.len(),
            n_clusters_total: n_clusters,
            n_tufts: tufts.len(),
            tuft_coverage: if pts.is_empty() {
                0.0
            } else {
                covered as f32 / pts.len() as f32
            },
            tufts,
        }
    };

    let start = analyse("start", &start_pts, true);
    let end = analyse("end", &end_pts, false);
    TuftReport {
        n_streamlines: n_sl,
        trunk_mid_node: mid,
        method: opts.method,
        scale_mm: opts.scale_mm,
        density_threshold: opts.density_threshold,
        min_prominence: opts.min_prominence,
        min_fraction: opts.min_fraction,
        branch_threshold_mm: opts.branch_threshold_mm,
        start,
        end,
        body: None,
        detail: None,
    }
}
