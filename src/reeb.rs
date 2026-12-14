//! Tufts as leaf edges of a Reeb graph built from connectivity and
//! persistence rather than from density valleys.
//!
//! Morse function: the template centroid node index, swept outward from the
//! trunk midpoint toward each end (so every junction is a *split* in the
//! sweep direction and node indices are comparable across subjects). At
//! every node the streamlines with a point assigned to it are grouped into
//! components by ε-connectivity (points within `epsilon_mm`, single linkage)
//! with an orientation-coherence term (segment directions within
//! `angle_deg`). Component identity is tracked across nodes by overlap: a
//! component links to the single previous-node component sharing the most
//! streamlines, provided they share at least δ/2 of them, where
//! δ = `min_fraction` × streamlines is also the smallest component that
//! forms a patch. Patches with no parent are births, with ≥ 2 children
//! splits, with none deaths; a second parent sharing ≥ δ/2 members records a
//! merge. α-persistence: a chain that ends (death or merge) less than
//! `alpha_mm` of arc after it was born is folded into its parent; two splits
//! closer than α along the Morse function are contracted into one.
//! Absorption: a leaf edge holding less than `absorb_max_share` of the
//! streamlines whose principal segment direction lies within
//! `theta_absorb_deg` of an adjacent (parent or sibling) larger edge is
//! absorbed by the best-aligned one.
//!
//! Every surviving edge carries its streamline ids, its share of the bundle,
//! and per node a superellipse fit (`superellipse.rs`) of the 2-D density of
//! its member points in the plane ⟂ the local axis (the members' principal
//! segment direction when within 30° of the template tangent, else the
//! tangent), smoothed with a Savitzky–Golay filter. Tufts are the leaf
//! edges; the branch node is the split vertex they hang from.

use std::collections::HashMap;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::centroid::Centroid;
use crate::geometry::{
    add, cross, dist, dot, mean, normalize, perpendicular_frame, scale, sub, P3,
};
use crate::superellipse::{fit_superellipse, savgol, unwrap_pi, SliceGrid};
use crate::tufts::{EndReport, Endpoint, Tuft, TuftMethod, TuftReport};

pub const NONE: u32 = u32::MAX;

/// serde_json writes NaN as `null`; these deserializers read it back as NaN.
pub mod nanf {
    use serde::{Deserialize, Deserializer};

    pub fn f32<'de, D: Deserializer<'de>>(d: D) -> Result<f32, D::Error> {
        Ok(Option::<f32>::deserialize(d)?.unwrap_or(f32::NAN))
    }
    pub fn vec<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<f32>, D::Error> {
        Ok(Vec::<Option<f32>>::deserialize(d)?
            .into_iter()
            .map(|v| v.unwrap_or(f32::NAN))
            .collect())
    }
    pub fn p3<'de, D: Deserializer<'de>>(d: D) -> Result<[f32; 3], D::Error> {
        let v = <[Option<f32>; 3]>::deserialize(d)?;
        Ok([
            v[0].unwrap_or(f32::NAN),
            v[1].unwrap_or(f32::NAN),
            v[2].unwrap_or(f32::NAN),
        ])
    }
    pub fn opt_p3<'de, D: Deserializer<'de>>(d: D) -> Result<Option<[f32; 3]>, D::Error> {
        Ok(Option::<[Option<f32>; 3]>::deserialize(d)?.map(|v| {
            [
                v[0].unwrap_or(f32::NAN),
                v[1].unwrap_or(f32::NAN),
                v[2].unwrap_or(f32::NAN),
            ]
        }))
    }
    pub fn vec_p3<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<[f32; 3]>, D::Error> {
        Ok(Vec::<[Option<f32>; 3]>::deserialize(d)?
            .into_iter()
            .map(|v| {
                [
                    v[0].unwrap_or(f32::NAN),
                    v[1].unwrap_or(f32::NAN),
                    v[2].unwrap_or(f32::NAN),
                ]
            })
            .collect())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ThresholdScope {
    Slice,
    Edge,
    Bundle,
}

impl std::str::FromStr for ThresholdScope {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "slice" => Ok(Self::Slice),
            "edge" => Ok(Self::Edge),
            "bundle" => Ok(Self::Bundle),
            o => Err(format!(
                "unknown threshold scope '{o}' (slice, edge, bundle)"
            )),
        }
    }
}

/// The Morse function swept to build the graph.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MorseFunction {
    /// Template node index, swept from the midpoint toward each end: end
    /// tufts (fans and their splits).
    #[default]
    Node,
    /// Distance from the template centroid, swept outward in `bin_mm`
    /// shells: side tufts leaving the body anywhere along it, and the end
    /// fans, as components that separate from the trunk envelope and
    /// persist outward.
    Distance,
}

impl std::str::FromStr for MorseFunction {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "node" => Ok(Self::Node),
            "distance" => Ok(Self::Distance),
            o => Err(format!("unknown Morse function '{o}' (node, distance)")),
        }
    }
}

fn nan() -> f32 {
    f32::NAN
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct ReebOptions {
    /// Which Morse function to sweep. Default node.
    #[serde(default)]
    pub morse: MorseFunction,
    /// Distance sweep: shell width, mm. Default 1.
    #[serde(default = "default_bin")]
    pub bin_mm: f32,
    /// Distance sweep: the trunk envelope ends where its single continuation
    /// keeps less than this fraction of its members in one shell (the body
    /// shell has died); the continuation is born as a tuft. Default 0.5.
    #[serde(default = "default_envelope_drop")]
    pub envelope_drop: f32,
    /// Distance sweep: leaves whose members end within this fraction of the
    /// nodes from either end are end tufts ("start"/"end"), the rest "body".
    /// Default 0.25 (the crate's quarter convention).
    #[serde(default = "default_end_zone")]
    pub end_zone: f32,
    /// ε of the per-node connectivity, mm. Default 2.
    pub epsilon_mm: f32,
    /// Segment directions must agree within this angle to be linked. Default 30.
    pub angle_deg: f32,
    /// α-persistence along the Morse function, mm of centroid arc. Default 5.
    pub alpha_mm: f32,
    /// δ: smallest component (fraction of the bundle's streamlines). Default 0.02.
    pub min_fraction: f32,
    /// Absorption angle, degrees. Default 20.
    pub theta_absorb_deg: f32,
    /// Only leaf edges below this share are absorption candidates. Default 0.1.
    pub absorb_max_share: f32,
    /// Points linked per level (evenly subsampled; entities without a sampled
    /// point join the component of their nearest coherent sampled point).
    /// Default 40000.
    pub max_points: usize,
    /// Cross-section slice: half extent and pixel, mm. Defaults 25 / 0.5.
    pub slice_half_mm: f32,
    pub slice_px_mm: f32,
    /// Blur of the 2-D slice density, mm. Default 1.
    pub sigma_mm: f32,
    /// Iso-level as a fraction of the robust peak (99th percentile of the
    /// blurred slice density at the points). Default 0.1.
    pub threshold_fraction: f32,
    /// Where the robust peak is taken: per slice (default; the section is
    /// the shape of that node's own density, so thinning fans keep their
    /// support), per edge, or over the whole bundle (one fixed iso-level).
    pub threshold_scope: ThresholdScope,
    /// Use the members' principal direction as slice normal only when within
    /// this angle of the template tangent. Default 30.
    pub tensor_max_deg: f32,
    /// Savitzky–Golay window (samples) and polynomial order. Defaults 9 / 3.
    pub sg_window: usize,
    pub sg_order: usize,
}

fn default_bin() -> f32 {
    1.0
}
fn default_envelope_drop() -> f32 {
    0.5
}
fn default_end_zone() -> f32 {
    0.25
}

impl Default for ReebOptions {
    fn default() -> Self {
        Self {
            morse: MorseFunction::Node,
            bin_mm: 1.0,
            envelope_drop: 0.5,
            end_zone: 0.25,
            epsilon_mm: 2.0,
            angle_deg: 30.0,
            alpha_mm: 5.0,
            min_fraction: 0.02,
            theta_absorb_deg: 20.0,
            absorb_max_share: 0.1,
            max_points: 40000,
            slice_half_mm: 25.0,
            slice_px_mm: 0.5,
            sigma_mm: 1.0,
            threshold_fraction: 0.1,
            threshold_scope: ThresholdScope::Slice,
            tensor_max_deg: 30.0,
            sg_window: 9,
            sg_order: 3,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ReebNode {
    pub id: usize,
    /// "root" (trunk midpoint), "birth", "split", "merge" or "death", in the
    /// outward sweep direction.
    pub event: String,
    /// "start", "end" or "mid".
    pub side: String,
    /// Template node index and arc length.
    pub node: usize,
    pub arc_mm: f32,
    /// Morse value of the event (= arc_mm for the node sweep, distance from
    /// the centroid for the distance sweep).
    #[serde(default = "nan", deserialize_with = "nanf::f32")]
    pub level_mm: f32,
    /// Mean position of the component's streamline points at this node.
    #[serde(deserialize_with = "nanf::p3")]
    pub position: P3,
    pub n_streamlines: usize,
}

/// Per-node cross-section profile of an edge.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct EdgeProfile {
    pub node: Vec<usize>,
    pub arc_mm: Vec<f32>,
    /// Slice centre (mean of the member points) and slice normal per node.
    #[serde(deserialize_with = "nanf::vec_p3")]
    pub centre: Vec<P3>,
    #[serde(deserialize_with = "nanf::vec_p3")]
    pub axis: Vec<P3>,
    /// Slice frame (u, v); theta is measured from u toward v.
    #[serde(deserialize_with = "nanf::vec_p3")]
    pub frame_u: Vec<P3>,
    #[serde(deserialize_with = "nanf::vec_p3")]
    pub frame_v: Vec<P3>,
    pub n_points: Vec<usize>,
    /// Iso-level used for each slice.
    #[serde(deserialize_with = "nanf::vec")]
    pub threshold: Vec<f32>,
    #[serde(deserialize_with = "nanf::vec")]
    pub a: Vec<f32>,
    #[serde(deserialize_with = "nanf::vec")]
    pub b: Vec<f32>,
    #[serde(deserialize_with = "nanf::vec")]
    pub theta: Vec<f32>,
    #[serde(deserialize_with = "nanf::vec")]
    pub n: Vec<f32>,
    #[serde(deserialize_with = "nanf::vec")]
    pub iou: Vec<f32>,
    #[serde(deserialize_with = "nanf::vec")]
    pub area_mm2: Vec<f32>,
    #[serde(deserialize_with = "nanf::vec")]
    pub a_s: Vec<f32>,
    #[serde(deserialize_with = "nanf::vec")]
    pub b_s: Vec<f32>,
    #[serde(deserialize_with = "nanf::vec")]
    pub theta_s: Vec<f32>,
    #[serde(deserialize_with = "nanf::vec")]
    pub n_s: Vec<f32>,
    /// Fraction of slices whose normal came from the members' own direction.
    pub frac_tensor_axis: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ReebEdge {
    pub id: usize,
    pub from: usize,
    pub to: usize,
    pub side: String,
    /// "trunk" (from the largest root to its first split) or "branch".
    pub kind: String,
    /// True when the edge ends in a death (or is swallowed by a merge): it
    /// has no continuation. A tuft is a terminal edge whose `to` node is a
    /// death; one whose `to` node is a merge is a side loop that rejoins.
    pub terminal: bool,
    pub node_from: usize,
    pub node_to: usize,
    /// Template node where the edge leaves the body (= node_from for the
    /// node sweep; the median node of its first patch for the distance sweep).
    #[serde(default)]
    pub body_node: usize,
    /// Morse range of the edge.
    #[serde(default = "nan", deserialize_with = "nanf::f32")]
    pub level_from_mm: f32,
    #[serde(default = "nan", deserialize_with = "nanf::f32")]
    pub level_to_mm: f32,
    pub length_mm: f32,
    pub n_streamlines: usize,
    /// n_streamlines / streamlines in the bundle.
    pub share: f32,
    /// Members whose endpoint on this side lies within the edge's nodes.
    pub n_terminating: usize,
    /// Mean endpoint of the terminating members (NaN when none).
    #[serde(deserialize_with = "nanf::p3")]
    pub endpoint_centroid: P3,
    /// Principal segment direction of the members over the edge.
    #[serde(deserialize_with = "nanf::p3")]
    pub axis: P3,
    /// Streamlines of absorbed edges folded into this one.
    pub n_absorbed: usize,
    pub streamlines: Vec<u32>,
    pub profile: EdgeProfile,
}

/// A terminal chain folded by α-persistence (what the sweep saw and dropped).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PrunedChain {
    pub side: String,
    pub body_node: usize,
    pub level_from_mm: f32,
    pub level_to_mm: f32,
    pub n_streamlines: usize,
    #[serde(deserialize_with = "nanf::p3")]
    pub position: P3,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ReebGraph {
    pub method: String,
    #[serde(default)]
    pub morse: MorseFunction,
    pub options: ReebOptions,
    pub n_streamlines: usize,
    pub n_nodes: usize,
    pub mid_node: usize,
    pub node_mm: f32,
    /// δ in streamlines.
    pub delta: usize,
    #[serde(deserialize_with = "nanf::f32")]
    pub slice_threshold: f32,
    pub nodes: Vec<ReebNode>,
    pub edges: Vec<ReebEdge>,
    pub n_alpha_pruned: usize,
    pub n_contracted: usize,
    pub n_absorbed: usize,
    /// Terminal chains dropped by α-persistence, for diagnostics.
    #[serde(default)]
    pub pruned: Vec<PrunedChain>,
}

impl ReebGraph {
    pub fn leaf_edges(&self) -> impl Iterator<Item = &ReebEdge> {
        self.edges.iter().filter(|e| e.terminal)
    }
    pub fn edges_from(&self, node: usize) -> Vec<&ReebEdge> {
        self.edges.iter().filter(|e| e.from == node).collect()
    }
}

/// Unit segment direction at every point of every resampled streamline.
fn directions(resampled: &[Vec<P3>]) -> Vec<Vec<P3>> {
    resampled
        .par_iter()
        .map(|s| {
            let n = s.len();
            (0..n)
                .map(|j| {
                    let a = if j == 0 { s[0] } else { s[j - 1] };
                    let b = if j + 1 == n { s[n - 1] } else { s[j + 1] };
                    normalize(sub(b, a))
                })
                .collect()
        })
        .collect()
}

/// Every resampled point of the bundle in one flat store.
struct Points {
    pos: Vec<P3>,
    dir: Vec<P3>,
    /// Template node of each point.
    node: Vec<u32>,
    /// Point range of streamline i is `off[i]..off[i + 1]`.
    off: Vec<usize>,
}

impl Points {
    fn n_streamlines(&self) -> usize {
        self.off.len() - 1
    }
}

fn flatten(resampled: &[Vec<P3>], assigned: &[Vec<u32>]) -> Points {
    let dirs = directions(resampled);
    let mut off = Vec::with_capacity(resampled.len() + 1);
    let mut pos = Vec::new();
    let mut dir = Vec::new();
    let mut node = Vec::new();
    off.push(0);
    for ((s, d), a) in resampled.iter().zip(dirs.iter()).zip(assigned.iter()) {
        pos.extend_from_slice(s);
        dir.extend_from_slice(d);
        node.extend_from_slice(a);
        off.push(pos.len());
    }
    Points {
        pos,
        dir,
        node,
        off,
    }
}

/// The Morse function discretised into levels, with the entities (streamlines
/// for the node sweep, excursions for the distance sweep) present at each.
struct Levels {
    n_entities: usize,
    /// Streamline of every entity.
    entity_sl: Vec<u32>,
    /// Per level: (entity, flat point index), grouped by entity.
    pts_at: Vec<Vec<(u32, u32)>>,
    /// Per level, per entity: index of its first entry in `pts_at[t]` or NONE.
    first: Vec<Vec<u32>>,
    /// Per level: entities present.
    present: Vec<Vec<u32>>,
    /// Morse value of each level (centroid arc in mm, or distance in mm).
    value: Vec<f32>,
    /// Template node of each level (node sweep only).
    node_of_level: Vec<Option<usize>>,
    /// Per entity: the levels at which it terminates (a streamline end), with
    /// the end position and its template node.
    term: Vec<Vec<(usize, P3, u32)>>,
}

impl Levels {
    fn n_levels(&self) -> usize {
        self.value.len()
    }

    /// Flat point indices of entity `e` at level `t`.
    fn points_of(&self, t: usize, e: u32) -> impl Iterator<Item = u32> + '_ {
        let start = self.first[t][e as usize];
        let row = &self.pts_at[t];
        let start = if start == NONE {
            row.len()
        } else {
            start as usize
        };
        row[start..]
            .iter()
            .take_while(move |(ee, _)| *ee == e)
            .map(|(_, f)| *f)
    }

    /// First point of entity `e` at level `t` (NONE when absent).
    #[inline]
    fn first_point(&self, t: usize, e: u32) -> u32 {
        let s = self.first[t][e as usize];
        if s == NONE {
            NONE
        } else {
            self.pts_at[t][s as usize].1
        }
    }

    fn finish(&mut self) {
        let n_e = self.n_entities;
        self.first = Vec::with_capacity(self.pts_at.len());
        self.present = Vec::with_capacity(self.pts_at.len());
        for row in self.pts_at.iter_mut() {
            row.sort_unstable();
            let mut first = vec![NONE; n_e];
            let mut present = Vec::new();
            for (i, &(e, _)) in row.iter().enumerate() {
                if first[e as usize] == NONE {
                    first[e as usize] = i as u32;
                    present.push(e);
                }
            }
            self.first.push(first);
            self.present.push(present);
        }
    }
}

/// Node sweep: levels are the template nodes, entities the streamlines.
fn node_levels(pts: &Points, centroid: &Centroid, assigned: &[Vec<u32>]) -> Levels {
    let n_nodes = centroid.n_nodes();
    let n_sl = pts.n_streamlines();
    let mut pts_at: Vec<Vec<(u32, u32)>> = vec![Vec::new(); n_nodes];
    for i in 0..n_sl {
        for f in pts.off[i]..pts.off[i + 1] {
            pts_at[pts.node[f] as usize].push((i as u32, f as u32));
        }
    }
    let (start_pts, end_pts) = split_endpoints_flat(assigned, pts);
    let mut term: Vec<Vec<(usize, P3, u32)>> = vec![Vec::new(); n_sl];
    for &(i, p, k) in start_pts.iter().chain(end_pts.iter()) {
        term[i].push((k as usize, p, k));
    }
    let mut l = Levels {
        n_entities: n_sl,
        entity_sl: (0..n_sl as u32).collect(),
        pts_at,
        first: Vec::new(),
        present: Vec::new(),
        value: centroid.arc_mm.clone(),
        node_of_level: (0..n_nodes).map(Some).collect(),
        term,
    };
    l.finish();
    l
}

/// Start/end endpoints as (streamline, position, node), from the flat store.
fn split_endpoints_flat(assigned: &[Vec<u32>], pts: &Points) -> (Vec<Endpoint>, Vec<Endpoint>) {
    let mut start = Vec::new();
    let mut end = Vec::new();
    for (i, a) in assigned.iter().enumerate() {
        if a.is_empty() {
            continue;
        }
        let (f0, f1) = (pts.off[i], pts.off[i + 1] - 1);
        let (k0, k1) = (a[0], *a.last().unwrap());
        if k0 <= k1 {
            start.push((i, pts.pos[f0], k0));
            end.push((i, pts.pos[f1], k1));
        } else {
            start.push((i, pts.pos[f1], k1));
            end.push((i, pts.pos[f0], k0));
        }
    }
    (start, end)
}

/// Distance of every point to the centroid polyline (segments subdivided to
/// ≤ 1 mm, nearest sample by kd-tree).
fn distance_to_centroid(pts: &Points, centroid: &Centroid) -> Vec<f32> {
    let mut dense: Vec<P3> = Vec::new();
    for w in centroid.nodes.windows(2) {
        let n = (dist(w[0], w[1]) / 1.0).ceil().max(1.0) as usize;
        for k in 0..n {
            let t = k as f32 / n as f32;
            dense.push(add(w[0], scale(sub(w[1], w[0]), t)));
        }
    }
    dense.push(*centroid.nodes.last().unwrap());
    let assigner = crate::assign::NodeAssigner::new(&dense);
    pts.pos.par_iter().map(|&p| assigner.nearest(p).1).collect()
}

/// Distance sweep: levels are `bin_mm` shells of distance from the centroid,
/// entities are excursions: runs of a streamline between consecutive close
/// approaches to the centroid (local minima of the smoothed distance with
/// prominence ≥ 1 mm), so that a streamline's two end fans and its body
/// exits are distinct entities.
fn distance_levels(pts: &Points, centroid: &Centroid, bin_mm: f32) -> (Levels, Vec<f32>) {
    let d = distance_to_centroid(pts, centroid);
    let n_sl = pts.n_streamlines();
    let d_max = d.iter().cloned().fold(0.0f32, f32::max);
    let n_levels = ((d_max / bin_mm).floor() as usize + 1).max(1);
    let mut pts_at: Vec<Vec<(u32, u32)>> = vec![Vec::new(); n_levels];
    let mut entity_sl: Vec<u32> = Vec::new();
    let mut term: Vec<Vec<(usize, P3, u32)>> = Vec::new();
    let half = 5usize; // smoothing window ±5 points = ±2.5 mm at 0.5 mm steps
    for i in 0..n_sl {
        let (o0, o1) = (pts.off[i], pts.off[i + 1]);
        let n = o1 - o0;
        if n == 0 {
            continue;
        }
        // Smoothed distance along the streamline.
        let sm: Vec<f32> = (0..n)
            .map(|j| {
                let lo = j.saturating_sub(half);
                let hi = (j + half + 1).min(n);
                d[o0 + lo..o0 + hi].iter().sum::<f32>() / (hi - lo) as f32
            })
            .collect();
        // Cut points: interior local minima with prominence ≥ 1 mm on both sides.
        let mut cuts: Vec<usize> = Vec::new();
        for j in 1..n.saturating_sub(1) {
            if sm[j] <= sm[j - 1] && sm[j] < sm[j + 1] {
                let left = sm[..j].iter().cloned().fold(f32::MIN, f32::max);
                let right = sm[j + 1..].iter().cloned().fold(f32::MIN, f32::max);
                if left - sm[j] >= 1.0 && right - sm[j] >= 1.0 {
                    cuts.push(j);
                }
            }
        }
        let mut bounds = vec![0usize];
        bounds.extend(cuts);
        bounds.push(n);
        for w in bounds.windows(2) {
            let (a, b) = (w[0], w[1]);
            if b <= a {
                continue;
            }
            let e = entity_sl.len() as u32;
            entity_sl.push(i as u32);
            let mut t = Vec::new();
            if a == 0 {
                t.push(((d[o0] / bin_mm).floor() as usize, pts.pos[o0], pts.node[o0]));
            }
            if b == n {
                t.push((
                    (d[o1 - 1] / bin_mm).floor() as usize,
                    pts.pos[o1 - 1],
                    pts.node[o1 - 1],
                ));
            }
            term.push(t);
            for j in a..b {
                let f = o0 + j;
                pts_at[(d[f] / bin_mm).floor() as usize].push((e, f as u32));
            }
        }
    }
    let mut l = Levels {
        n_entities: entity_sl.len(),
        entity_sl,
        pts_at,
        first: Vec::new(),
        present: Vec::new(),
        value: (0..n_levels).map(|t| t as f32 * bin_mm).collect(),
        node_of_level: vec![None; n_levels],
        term,
    };
    l.finish();
    (l, d)
}

fn find(parent: &mut [u32], mut i: u32) -> u32 {
    while parent[i as usize] != i {
        parent[i as usize] = parent[parent[i as usize] as usize];
        i = parent[i as usize];
    }
    i
}

/// ε-connected, orientation-coherent components of the entities at one
/// level. Up to `max_points` of the level's points are linked (single
/// linkage within ε, segment directions within the coherence angle); an
/// entity takes the component of its points (uniting them when they fall in
/// several), and an entity none of whose points was sampled joins the
/// nearest coherent sampled point within ε. Returns the component id per
/// entity (NONE when absent or not attachable) and the number of components.
fn components_at_level(
    pts: &Points,
    levels: &Levels,
    t: usize,
    opts: &ReebOptions,
) -> (Vec<u32>, usize) {
    let n_e = levels.n_entities;
    let mut comp = vec![NONE; n_e];
    let row = &levels.pts_at[t];
    if row.is_empty() {
        return (comp, 0);
    }
    let eps = opts.epsilon_mm;
    let eps2 = eps * eps;
    let cos_min = opts.angle_deg.to_radians().cos();
    let stride = row.len().div_ceil(opts.max_points.max(1)).max(1);
    let sampled: Vec<(u32, u32)> = row.iter().copied().step_by(stride).collect();
    let key = |p: P3| -> (i32, i32, i32) {
        (
            (p[0] / eps).floor() as i32,
            (p[1] / eps).floor() as i32,
            (p[2] / eps).floor() as i32,
        )
    };
    let mut grid: HashMap<(i32, i32, i32), Vec<u32>> = HashMap::new();
    for (s, &(_, f)) in sampled.iter().enumerate() {
        grid.entry(key(pts.pos[f as usize]))
            .or_default()
            .push(s as u32);
    }
    let mut parent: Vec<u32> = (0..sampled.len() as u32).collect();
    for (s, &(_, f)) in sampled.iter().enumerate() {
        let p = pts.pos[f as usize];
        let d = pts.dir[f as usize];
        let (cx, cy, cz) = key(p);
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    let Some(others) = grid.get(&(cx + dx, cy + dy, cz + dz)) else {
                        continue;
                    };
                    for &o in others {
                        let o = o as usize;
                        if o <= s {
                            continue;
                        }
                        let q = pts.pos[sampled[o].1 as usize];
                        let dd =
                            (p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) + (p[2] - q[2]).powi(2);
                        if dd <= eps2 && dot(d, pts.dir[sampled[o].1 as usize]).abs() >= cos_min {
                            let (a, b) = (find(&mut parent, s as u32), find(&mut parent, o as u32));
                            if a != b {
                                parent[a as usize] = b;
                            }
                        }
                    }
                }
            }
        }
    }
    // An entity with several sampled points unites their components.
    let mut first_of_entity: HashMap<u32, u32> = HashMap::new();
    for (s, &(e, _)) in sampled.iter().enumerate() {
        match first_of_entity.get(&e) {
            Some(&s0) => {
                let (a, b) = (find(&mut parent, s0), find(&mut parent, s as u32));
                if a != b {
                    parent[a as usize] = b;
                }
            }
            None => {
                first_of_entity.insert(e, s as u32);
            }
        }
    }
    let mut dense: HashMap<u32, u32> = HashMap::new();
    let mut comp_sampled = vec![NONE; sampled.len()];
    for (s, &(e, _)) in sampled.iter().enumerate() {
        let r = find(&mut parent, s as u32);
        let next = dense.len() as u32;
        let id = *dense.entry(r).or_insert(next);
        comp_sampled[s] = id;
        comp[e as usize] = id;
    }
    if stride > 1 {
        // Entities without a sampled point join the nearest coherent sampled
        // point within ε of their first point at this level.
        for &e in &levels.present[t] {
            if comp[e as usize] != NONE {
                continue;
            }
            let f = levels.first_point(t, e) as usize;
            let p = pts.pos[f];
            let d = pts.dir[f];
            let (cx, cy, cz) = key(p);
            let mut best: Option<(f32, u32)> = None;
            for dx in -1..=1 {
                for dy in -1..=1 {
                    for dz in -1..=1 {
                        let Some(others) = grid.get(&(cx + dx, cy + dy, cz + dz)) else {
                            continue;
                        };
                        for &o in others {
                            let o = o as usize;
                            let q = pts.pos[sampled[o].1 as usize];
                            let dd = (p[0] - q[0]).powi(2)
                                + (p[1] - q[1]).powi(2)
                                + (p[2] - q[2]).powi(2);
                            if dd <= eps2
                                && dot(d, pts.dir[sampled[o].1 as usize]).abs() >= cos_min
                                && best.map(|(bd, _)| dd < bd).unwrap_or(true)
                            {
                                best = Some((dd, comp_sampled[o]));
                            }
                        }
                    }
                }
            }
            if let Some((_, c)) = best {
                comp[e as usize] = c;
            }
        }
    }
    (comp, dense.len())
}

/// One component at one level of the sweep.
#[derive(Clone, Debug)]
struct Patch {
    /// Position in the sweep order and the level index.
    t: usize,
    level: usize,
    members: Vec<u32>,
    parent: Option<usize>,
    children: Vec<usize>,
    /// Second parents that contributed ≥ δ/2 members (a merge).
    extra_parents: Vec<usize>,
    /// Set on a childless patch whose members continued in another patch.
    merged_into: Option<usize>,
    alive: bool,
    /// Members of alpha-contracted chain patches folded into this split.
    extra_members: Vec<u32>,
    /// Entities of absorbed leaves, credited to the edge ending here.
    absorbed: Vec<u32>,
}

struct Forest {
    patches: Vec<Patch>,
    /// Patches at each sweep position.
    at: Vec<Vec<usize>>,
}

fn build_forest(comp: &[Vec<u32>], n_comp: &[usize], order: &[usize], delta: usize) -> Forest {
    let n_e = comp[order[0]].len();
    let min_link = (delta / 2).max(1);
    let mut patches: Vec<Patch> = Vec::new();
    let mut at: Vec<Vec<usize>> = Vec::with_capacity(order.len());
    let mut owner_prev: Vec<u32> = vec![NONE; n_e];
    for (t, &k) in order.iter().enumerate() {
        let mut members: Vec<Vec<u32>> = vec![Vec::new(); n_comp[k]];
        for (i, &c) in comp[k].iter().enumerate() {
            if c != NONE {
                members[c as usize].push(i as u32);
            }
        }
        let mut here = Vec::new();
        for m in members.into_iter() {
            if m.len() < delta {
                continue;
            }
            let pid = patches.len();
            let mut p = Patch {
                t,
                level: k,
                members: m,
                parent: None,
                children: Vec::new(),
                extra_parents: Vec::new(),
                merged_into: None,
                alive: true,
                extra_members: Vec::new(),
                absorbed: Vec::new(),
            };
            if t > 0 {
                let mut counts: HashMap<u32, usize> = HashMap::new();
                for &i in &p.members {
                    let o = owner_prev[i as usize];
                    if o != NONE {
                        *counts.entry(o).or_insert(0) += 1;
                    }
                }
                let mut cand: Vec<(usize, u32)> = counts
                    .into_iter()
                    .filter(|&(_, c)| c >= min_link)
                    .map(|(o, c)| (c, o))
                    .collect();
                cand.sort_by(|a, b| b.cmp(a));
                if let Some(&(_, o)) = cand.first() {
                    p.parent = Some(o as usize);
                    for &(_, e) in cand.iter().skip(1) {
                        p.extra_parents.push(e as usize);
                    }
                }
            }
            patches.push(p);
            here.push(pid);
        }
        for &pid in &here {
            if let Some(par) = patches[pid].parent {
                patches[par].children.push(pid);
            }
        }
        owner_prev.iter_mut().for_each(|o| *o = NONE);
        for &pid in &here {
            for &i in &patches[pid].members {
                owner_prev[i as usize] = pid as u32;
            }
        }
        at.push(here);
    }
    // Childless patches that are an extra parent of someone merged into it.
    for pid in 0..patches.len() {
        if patches[pid].children.is_empty() {
            let target = patches
                .iter()
                .enumerate()
                .find(|(_, q)| q.extra_parents.contains(&pid))
                .map(|(q, _)| q);
            patches[pid].merged_into = target;
        }
    }
    Forest { patches, at }
}

impl Forest {
    fn is_critical(&self, p: usize) -> bool {
        let q = &self.patches[p];
        q.parent.is_none() || q.children.len() != 1 || !q.extra_parents.is_empty()
    }

    /// Chain of patches after a critical patch through `child_seed` until
    /// (and including) the next critical patch.
    fn chain(&self, child_seed: usize) -> Vec<usize> {
        let mut chain = vec![child_seed];
        let mut cur = child_seed;
        while !self.is_critical(cur) {
            cur = self.patches[cur].children[0];
            chain.push(cur);
        }
        chain
    }

    fn kill_subtree(&mut self, root: usize) {
        let mut stack = vec![root];
        while let Some(p) = stack.pop() {
            if !self.patches[p].alive {
                continue;
            }
            self.patches[p].alive = false;
            stack.extend(self.patches[p].children.iter().copied());
            let dead = p;
            if let Some(par) = self.patches[p].parent {
                self.patches[par].children.retain(|&c| c != dead);
            }
            for q in self.patches.iter_mut() {
                q.extra_parents.retain(|&e| e != dead);
                if q.merged_into == Some(dead) {
                    q.merged_into = None;
                }
            }
        }
    }

    /// Distance sweep: end the envelope (the chain from the largest root)
    /// where a single continuation keeps less than `drop` of its members;
    /// that continuation becomes a birth.
    fn cut_envelope(&mut self, drop: f32) {
        let Some(mut cur) = self.at[0]
            .iter()
            .copied()
            .filter(|&p| self.patches[p].alive)
            .max_by_key(|&p| self.patches[p].members.len())
        else {
            return;
        };
        loop {
            let kids = self.patches[cur].children.clone();
            if kids.len() != 1 {
                return;
            }
            let c = kids[0];
            if (self.patches[c].members.len() as f32)
                < drop * self.patches[cur].members.len() as f32
            {
                self.patches[c].parent = None;
                self.patches[cur].children.clear();
                return;
            }
            cur = c;
        }
    }

    /// Every chain (as (start critical patch, chain patches)) of the live
    /// forest.
    fn chains(&self) -> Vec<(usize, Vec<usize>)> {
        let mut out = Vec::new();
        for p in 0..self.patches.len() {
            if !self.patches[p].alive || !self.is_critical(p) {
                continue;
            }
            for &c in &self.patches[p].children.clone() {
                out.push((p, self.chain(c)));
            }
        }
        out
    }
}

/// Principal direction (largest eigenvector of Σ d dᵀ) of a set of unit
/// directions; (0,0,0) when empty.
fn principal_direction(ds: &[P3]) -> P3 {
    if ds.is_empty() {
        return [0.0; 3];
    }
    let mut m = [[0.0f32; 3]; 3];
    for d in ds {
        for i in 0..3 {
            for j in 0..3 {
                m[i][j] += d[i] * d[j];
            }
        }
    }
    // Power iteration (symmetric PSD 3×3; converges fast for line-like data).
    let mut v: P3 = ds[0];
    for _ in 0..50 {
        let w = [
            m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
            m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
            m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
        ];
        let nv = normalize(w);
        if nv == [0.0; 3] {
            break;
        }
        v = nv;
    }
    v
}

struct Sweep<'a> {
    forest: Forest,
    pts: &'a Points,
    levels: &'a Levels,
    n_sl: usize,
    n_alpha: usize,
    n_contracted: usize,
    n_absorbed: usize,
    pruned: Vec<(usize, Vec<usize>)>,
    /// Distance sweep: the envelope's own death is critical even when short.
    protect_envelope: bool,
}

impl Sweep<'_> {
    /// Largest live root patch.
    fn largest_root(&self) -> Option<usize> {
        self.forest.at[0]
            .iter()
            .copied()
            .filter(|&p| self.forest.patches[p].alive)
            .max_by_key(|&p| self.forest.patches[p].members.len())
    }

    /// The envelope: patches from the largest root while it has a single
    /// child, ending at its first split (or death), plus that split's largest
    /// child. Returns (envelope patches, split patch, protected child).
    fn envelope(&self) -> (Vec<usize>, Option<usize>, Option<usize>) {
        let mut path = Vec::new();
        let Some(mut cur) = self.largest_root() else {
            return (path, None, None);
        };
        loop {
            path.push(cur);
            let kids = &self.forest.patches[cur].children;
            if kids.len() == 1 {
                cur = kids[0];
            } else {
                let prot = kids
                    .iter()
                    .copied()
                    .max_by_key(|&c| self.forest.patches[c].members.len());
                let split = if kids.len() >= 2 { Some(cur) } else { None };
                return (path, split, prot);
            }
        }
    }

    fn chain_length(&self, start: usize, chain: &[usize]) -> f32 {
        let a = self.levels.value[self.forest.patches[start].level];
        let b = self.levels.value[self.forest.patches[*chain.last().unwrap()].level];
        (b - a).abs()
    }

    /// Entities of a chain (members, contracted members, absorbed entities).
    fn chain_members(&self, chain: &[usize]) -> Vec<u32> {
        let mut m: Vec<u32> = Vec::new();
        for &p in chain {
            m.extend_from_slice(&self.forest.patches[p].members);
            m.extend_from_slice(&self.forest.patches[p].extra_members);
            m.extend_from_slice(&self.forest.patches[p].absorbed);
        }
        m.sort_unstable();
        m.dedup();
        m
    }

    /// Distinct streamlines of a set of entities.
    fn streamlines_of(&self, entities: &[u32]) -> Vec<u32> {
        let mut s: Vec<u32> = entities
            .iter()
            .map(|&e| self.levels.entity_sl[e as usize])
            .collect();
        s.sort_unstable();
        s.dedup();
        s
    }

    fn chain_axis(&self, chain: &[usize]) -> P3 {
        let mut ds = Vec::new();
        for &p in chain {
            let q = &self.forest.patches[p];
            for &e in &q.members {
                let f = self.levels.first_point(q.level, e);
                if f != NONE {
                    ds.push(self.pts.dir[f as usize]);
                }
            }
        }
        principal_direction(&ds)
    }

    /// One α-persistence step: fold the shortest offending chain. Returns
    /// true when something changed.
    fn prune_alpha_once(&mut self, alpha: f32) -> bool {
        // Childless births (a component that appeared and vanished at once).
        for p in 0..self.forest.patches.len() {
            let q = &self.forest.patches[p];
            if q.alive && q.t > 0 && q.parent.is_none() && q.children.is_empty() {
                self.forest.kill_subtree(p);
                self.n_alpha += 1;
                return true;
            }
        }
        let chains = self.forest.chains();
        let (_, env_split, env_child) = if self.protect_envelope {
            self.envelope()
        } else {
            (Vec::new(), None, None)
        };
        let root = if self.protect_envelope {
            self.largest_root()
        } else {
            None
        };
        // Terminal chains shorter than α.
        let mut worst: Option<(f32, usize)> = None;
        for (start, chain) in &chains {
            if (Some(*start) == env_split && Some(chain[0]) == env_child) || Some(*start) == root {
                continue; // the envelope and its own death stay critical
            }
            let end = *chain.last().unwrap();
            let q = &self.forest.patches[end];
            let ends = q.children.is_empty();
            let len = self.chain_length(*start, chain);
            if ends && len < alpha && worst.map(|(l, _)| len < l).unwrap_or(true) {
                worst = Some((len, chain[0]));
            }
        }
        if let Some((_, seed)) = worst {
            let (start, chain) = chains
                .iter()
                .find(|(_, c)| c[0] == seed)
                .map(|(s, c)| (*s, c.clone()))
                .unwrap();
            self.pruned.push((start, chain));
            self.forest.kill_subtree(seed);
            self.n_alpha += 1;
            return true;
        }
        // Internal split→split chains shorter than α: contract.
        for (start, chain) in &chains {
            let end = *chain.last().unwrap();
            let sp = &self.forest.patches[*start];
            let ep = &self.forest.patches[end];
            if sp.children.len() >= 2
                && ep.children.len() >= 2
                && self.chain_length(*start, chain) < alpha
            {
                let start = *start;
                let kids = ep.children.clone();
                let mut extra: Vec<u32> = Vec::new();
                for &p in chain {
                    extra.extend_from_slice(&self.forest.patches[p].members);
                    extra.extend_from_slice(&self.forest.patches[p].extra_members);
                    self.forest.patches[p].alive = false;
                }
                self.forest.patches[start]
                    .children
                    .retain(|&c| c != chain[0]);
                for &c in &kids {
                    self.forest.patches[c].parent = Some(start);
                    self.forest.patches[start].children.push(c);
                }
                self.forest.patches[start].extra_members.extend(extra);
                self.n_contracted += 1;
                return true;
            }
        }
        false
    }

    /// One absorption step (edge_merge rule). Returns true when a leaf was
    /// absorbed.
    fn absorb_once(&mut self, cos_absorb: f32, max_share: f32) -> bool {
        let chains = self.forest.chains();
        let mut info: Vec<(usize, Vec<usize>, usize, P3, bool)> = Vec::new(); // start, chain, size, axis, leaf
        for (start, chain) in &chains {
            let end = *chain.last().unwrap();
            let leaf = self.forest.patches[end].children.is_empty();
            let size = self.chain_members(chain).len();
            info.push((*start, chain.clone(), size, self.chain_axis(chain), leaf));
        }
        let max_size = (max_share * self.n_sl as f32) as usize;
        let mut order: Vec<usize> = (0..info.len()).collect();
        order.sort_by_key(|&i| info[i].2);
        for &ei in &order {
            let (start, ref chain, size, axis, leaf) = info[ei];
            if !leaf || size >= max_size {
                continue;
            }
            // Adjacent larger chains: the parent chain (ending at `start`) and
            // siblings (starting at `start`).
            let mut best: Option<(f32, usize)> = None;
            for (fi, f) in info.iter().enumerate() {
                if fi == ei || f.2 <= size {
                    continue;
                }
                let adjacent = *f.1.last().unwrap() == start || f.0 == start;
                if !adjacent {
                    continue;
                }
                let al = dot(axis, f.3).abs();
                if best.map(|(b, _)| al > b).unwrap_or(true) {
                    best = Some((al, fi));
                }
            }
            if let Some((al, fi)) = best {
                if al >= cos_absorb {
                    let members = self.chain_members(chain);
                    let target = *info[fi].1.last().unwrap();
                    self.forest.kill_subtree(chain[0]);
                    self.forest.patches[target].absorbed.extend(members);
                    self.n_absorbed += 1;
                    return true;
                }
            }
        }
        false
    }

    fn simplify(&mut self, opts: &ReebOptions) {
        let cos_absorb = opts.theta_absorb_deg.to_radians().cos();
        for _ in 0..10_000 {
            if self.prune_alpha_once(opts.alpha_mm) {
                continue;
            }
            if self.absorb_once(cos_absorb, opts.absorb_max_share) {
                continue;
            }
            break;
        }
    }

    fn patch_position(&self, p: usize) -> P3 {
        let q = &self.forest.patches[p];
        let pts: Vec<P3> = q
            .members
            .iter()
            .filter_map(|&e| {
                let f = self.levels.first_point(q.level, e);
                (f != NONE).then(|| self.pts.pos[f as usize])
            })
            .collect();
        mean(&pts)
    }

    /// Median template node of a patch's member points.
    fn patch_node(&self, p: usize) -> usize {
        let q = &self.forest.patches[p];
        let mut ks: Vec<u32> = q
            .members
            .iter()
            .filter_map(|&e| {
                let f = self.levels.first_point(q.level, e);
                (f != NONE).then(|| self.pts.node[f as usize])
            })
            .collect();
        if ks.is_empty() {
            return 0;
        }
        ks.sort_unstable();
        ks[ks.len() / 2] as usize
    }
}

/// Slice raster of one edge at one level, before thresholding.
struct SliceRaster {
    centre: P3,
    axis: P3,
    u: P3,
    v: P3,
    n_points: usize,
    img: Vec<f32>,
    /// Blurred density sampled at (a subsample of) the points, for the robust peak.
    at_points: Vec<f32>,
    tensor_axis: bool,
}

#[allow(clippy::too_many_arguments)]
fn slice_raster(
    grid: &SliceGrid,
    pts: &Points,
    levels: &Levels,
    t: usize,
    members: &[u32],
    tangent: Option<P3>,
    prev_u: Option<P3>,
    opts: &ReebOptions,
) -> SliceRaster {
    let mut ps: Vec<P3> = Vec::new();
    let mut ds: Vec<P3> = Vec::new();
    for &e in members {
        for f in levels.points_of(t, e) {
            ps.push(pts.pos[f as usize]);
            ds.push(pts.dir[f as usize]);
        }
    }
    let centre = if ps.is_empty() {
        [f32::NAN; 3]
    } else {
        mean(&ps)
    };
    let mut axis = principal_direction(&ds);
    let mut tensor_axis = false;
    match tangent {
        Some(tg) => {
            if axis == [0.0; 3] {
                axis = tg;
            } else {
                if dot(axis, tg) < 0.0 {
                    axis = scale(axis, -1.0);
                }
                if dot(axis, tg).clamp(-1.0, 1.0).acos().to_degrees() < opts.tensor_max_deg {
                    tensor_axis = true;
                } else {
                    axis = tg;
                }
            }
        }
        None => {
            if axis == [0.0; 3] {
                axis = [0.0, 0.0, 1.0];
            } else {
                tensor_axis = true;
            }
        }
    }
    let u = match prev_u {
        Some(pu) => {
            let w = sub(pu, scale(axis, dot(pu, axis)));
            let nw = normalize(w);
            if nw == [0.0; 3] {
                perpendicular_frame(axis).0
            } else {
                nw
            }
        }
        None => perpendicular_frame(axis).0,
    };
    let v = normalize(cross(axis, u));
    let proj: Vec<[f32; 2]> = ps
        .iter()
        .map(|&p| {
            let d = sub(p, centre);
            [dot(d, u), dot(d, v)]
        })
        .collect();
    let raw = grid.rasterize(&proj);
    let img = grid.blur(&raw, opts.sigma_mm);
    let stride = proj.len().div_ceil(2000).max(1);
    let at_points: Vec<f32> = proj
        .iter()
        .step_by(stride)
        .map(|&p| grid.sample(&img, p))
        .collect();
    SliceRaster {
        centre,
        axis,
        u,
        v,
        n_points: ps.len(),
        img,
        at_points,
        tensor_axis,
    }
}

fn percentile(values: &mut [f32], q: f32) -> f32 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let pos = (q * (values.len() - 1) as f32).round() as usize;
    values[pos.min(values.len() - 1)]
}

fn side_of_zone(
    body_node: usize,
    n_nodes: usize,
    end_zone: usize,
    morse: MorseFunction,
    sweep_side: &'static str,
) -> &'static str {
    match morse {
        MorseFunction::Node => sweep_side,
        MorseFunction::Distance => {
            if body_node < end_zone {
                "start"
            } else if body_node >= n_nodes - end_zone {
                "end"
            } else {
                "body"
            }
        }
    }
}

/// Build the Reeb graph of a bundle (resampled and assigned to the centroid).
pub fn build_reeb_graph(
    resampled: &[Vec<P3>],
    assigned: &[Vec<u32>],
    centroid: &Centroid,
    opts: &ReebOptions,
) -> ReebGraph {
    let n_nodes = centroid.n_nodes();
    let n_sl = resampled.len();
    let mid = n_nodes / 2;
    let delta = ((opts.min_fraction * n_sl as f32).ceil() as usize).max(1);
    let node_mm = centroid.length_mm / (n_nodes.max(2) - 1) as f32;
    let pts = flatten(resampled, assigned);
    let levels = match opts.morse {
        MorseFunction::Node => node_levels(&pts, centroid, assigned),
        MorseFunction::Distance => distance_levels(&pts, centroid, opts.bin_mm).0,
    };
    let n_levels = levels.n_levels();
    let per_level: Vec<(Vec<u32>, usize)> = (0..n_levels)
        .into_par_iter()
        .map(|t| components_at_level(&pts, &levels, t, opts))
        .collect();
    let comp: Vec<Vec<u32>> = per_level.iter().map(|x| x.0.clone()).collect();
    let n_comp: Vec<usize> = per_level.iter().map(|x| x.1).collect();
    let end_zone = ((opts.end_zone * n_nodes as f32).round() as usize).clamp(1, n_nodes / 2);

    // Sweeps: the node sweep runs from the midpoint toward each end; the
    // distance sweep runs outward from the centroid once.
    let sweeps: Vec<(&'static str, Vec<usize>)> = match opts.morse {
        MorseFunction::Node => vec![
            ("start", (0..=mid).rev().collect()),
            ("end", (mid..n_nodes).collect()),
        ],
        MorseFunction::Distance => vec![("all", (0..n_levels).collect())],
    };

    let grid = SliceGrid::new(opts.slice_half_mm, opts.slice_px_mm);
    let mut nodes: Vec<ReebNode> = Vec::new();
    let mut edges: Vec<ReebEdge> = Vec::new();
    let mut rasters: Vec<Vec<SliceRaster>> = Vec::new();
    let mut n_alpha = 0;
    let mut n_contracted = 0;
    let mut n_absorbed = 0;
    let mut pruned: Vec<PrunedChain> = Vec::new();
    // Root nodes at the first level are shared between the two node sweeps.
    let mut root_node_of_comp: HashMap<u32, usize> = HashMap::new();

    for (sweep_side, order) in &sweeps {
        let mut forest = build_forest(&comp, &n_comp, order, delta);
        if opts.morse == MorseFunction::Distance {
            forest.cut_envelope(opts.envelope_drop);
        }
        let mut sw = Sweep {
            forest,
            pts: &pts,
            levels: &levels,
            n_sl,
            n_alpha: 0,
            n_contracted: 0,
            n_absorbed: 0,
            pruned: Vec::new(),
            protect_envelope: opts.morse == MorseFunction::Distance,
        };
        sw.simplify(opts);
        for (start, chain) in &sw.pruned {
            let ents = sw.chain_members(chain);
            let last = *chain.last().unwrap();
            let body_node = match levels.node_of_level[sw.forest.patches[chain[0]].level] {
                Some(k) => k,
                None => sw.patch_node(chain[0]),
            };
            pruned.push(PrunedChain {
                side: side_of_zone(body_node, n_nodes, end_zone, opts.morse, sweep_side).into(),
                body_node,
                level_from_mm: levels.value[sw.forest.patches[*start].level],
                level_to_mm: levels.value[sw.forest.patches[last].level],
                n_streamlines: sw.streamlines_of(&ents).len(),
                position: sw.patch_position(chain[0]),
            });
        }
        n_alpha += sw.n_alpha;
        n_contracted += sw.n_contracted;
        n_absorbed += sw.n_absorbed;
        let largest_root = sw.forest.at[0]
            .iter()
            .copied()
            .filter(|&p| sw.forest.patches[p].alive)
            .max_by_key(|&p| sw.forest.patches[p].members.len());
        // Trunk patches. Node sweep: from the largest root, the largest child
        // at every split. Distance sweep: the envelope up to its first split,
        // plus the protected child's chain when it dies (the envelope's death).
        let mut trunk_patches: std::collections::HashSet<usize> = std::collections::HashSet::new();
        match opts.morse {
            MorseFunction::Node => {
                if let Some(r) = largest_root {
                    let mut cur = r;
                    loop {
                        trunk_patches.insert(cur);
                        let kids = &sw.forest.patches[cur].children;
                        match kids
                            .iter()
                            .copied()
                            .max_by_key(|&c| sw.forest.patches[c].members.len())
                        {
                            Some(c) => cur = c,
                            None => break,
                        }
                    }
                }
            }
            MorseFunction::Distance => {
                let (path, _split, prot) = sw.envelope();
                trunk_patches.extend(path);
                if let (Some(c), Some(split)) = (prot, _split) {
                    // The protected child is the envelope's own death only when
                    // it dies within α; a long one is a fan like its siblings.
                    let chain = sw.forest.chain(c);
                    let last = *chain.last().unwrap();
                    if sw.forest.patches[last].children.is_empty()
                        && sw.chain_length(split, &chain) < opts.alpha_mm
                    {
                        trunk_patches.extend(chain);
                    }
                }
            }
        }
        let side_of = |body_node: usize| -> &'static str {
            side_of_zone(body_node, n_nodes, end_zone, opts.morse, sweep_side)
        };
        // Nodes for every live critical patch.
        let mut node_of_patch: HashMap<usize, usize> = HashMap::new();
        for p in 0..sw.forest.patches.len() {
            let q = &sw.forest.patches[p];
            if !q.alive || !sw.forest.is_critical(p) {
                continue;
            }
            if q.children.is_empty() && q.merged_into.is_some() {
                continue; // its chain ends at the merge node of the target
            }
            let is_root = q.t == 0;
            let comp_id = comp[q.level][q.members[0] as usize];
            if is_root {
                if let Some(&nid) = root_node_of_comp.get(&comp_id) {
                    node_of_patch.insert(p, nid);
                    continue;
                }
            }
            let event = if is_root {
                "root"
            } else if q.parent.is_none() {
                "birth"
            } else if !q.extra_parents.is_empty() {
                "merge"
            } else if q.children.len() >= 2 {
                "split"
            } else {
                "death"
            };
            let body_node = match levels.node_of_level[q.level] {
                Some(k) => k,
                None => sw.patch_node(p),
            };
            let nid = nodes.len();
            nodes.push(ReebNode {
                id: nid,
                event: event.into(),
                side: if is_root {
                    "mid".into()
                } else {
                    side_of(body_node).into()
                },
                node: body_node,
                arc_mm: centroid.arc_mm[body_node],
                level_mm: levels.value[q.level],
                position: sw.patch_position(p),
                n_streamlines: sw.streamlines_of(&q.members).len(),
            });
            node_of_patch.insert(p, nid);
            if is_root {
                root_node_of_comp.insert(comp_id, nid);
            }
        }
        for (start, chain) in sw.forest.chains() {
            let end = *chain.last().unwrap();
            let end_node_patch = match sw.forest.patches[end].merged_into {
                Some(t) if sw.forest.patches[end].children.is_empty() => t,
                _ => end,
            };
            let (Some(&from), Some(&to)) = (
                node_of_patch.get(&start),
                node_of_patch.get(&end_node_patch),
            ) else {
                continue;
            };
            let entities = sw.chain_members(&chain);
            let members = sw.streamlines_of(&entities);
            let lv: Vec<usize> = chain.iter().map(|&p| sw.forest.patches[p].level).collect();
            let lo = *lv.iter().min().unwrap();
            let hi = *lv.iter().max().unwrap();
            let mut n_term = 0;
            let mut term_pts: Vec<P3> = Vec::new();
            let mut term_nodes: Vec<u32> = Vec::new();
            for &e in &entities {
                for &(tl, p, k) in &levels.term[e as usize] {
                    if tl >= lo && tl <= hi {
                        n_term += 1;
                        term_pts.push(p);
                        term_nodes.push(k);
                    }
                }
            }
            term_nodes.sort_unstable();
            let end_node = term_nodes.get(term_nodes.len() / 2).map(|&k| k as usize);
            let endp = &sw.forest.patches[end];
            let terminal = endp.children.is_empty();
            // Trunk: node sweep: the chain leaving the largest root; distance
            // sweep: the envelope and its own death.
            let kind = match opts.morse {
                MorseFunction::Node => {
                    if Some(start) == largest_root && trunk_patches.contains(&chain[0]) {
                        "trunk"
                    } else {
                        "branch"
                    }
                }
                MorseFunction::Distance => {
                    if trunk_patches.contains(&chain[0]) {
                        "trunk"
                    } else {
                        "branch"
                    }
                }
            };
            let n_abs: usize = chain
                .iter()
                .map(|&p| sw.forest.patches[p].absorbed.len())
                .sum();
            // Where the edge leaves the body: the node of its first patch.
            let body_node = match levels.node_of_level[lv[0]] {
                Some(_) => nodes[from].node,
                None => sw.patch_node(chain[0]),
            };
            // Cross-section rasters along the chain.
            let mut rs: Vec<SliceRaster> = Vec::with_capacity(chain.len());
            let mut prev_u: Option<P3> = None;
            for &p in &chain {
                let q = &sw.forest.patches[p];
                let tangent = levels.node_of_level[q.level].map(|k| centroid.tangents[k]);
                let r = slice_raster(
                    &grid, &pts, &levels, q.level, &q.members, tangent, prev_u, opts,
                );
                prev_u = Some(r.u);
                rs.push(r);
            }
            let axis = sw.chain_axis(&chain);
            let side_node = match opts.morse {
                MorseFunction::Node => body_node,
                MorseFunction::Distance => end_node.unwrap_or(body_node),
            };
            edges.push(ReebEdge {
                id: edges.len(),
                from,
                to,
                side: side_of(side_node).into(),
                kind: kind.into(),
                terminal,
                node_from: nodes[from].node,
                node_to: nodes[to].node,
                body_node,
                level_from_mm: levels.value[sw.forest.patches[start].level],
                level_to_mm: levels.value[sw.forest.patches[end].level],
                length_mm: (levels.value[sw.forest.patches[end].level]
                    - levels.value[sw.forest.patches[start].level])
                    .abs(),
                n_streamlines: members.len(),
                share: members.len() as f32 / n_sl as f32,
                n_terminating: n_term,
                endpoint_centroid: mean(&term_pts),
                axis,
                n_absorbed: n_abs,
                streamlines: members,
                profile: EdgeProfile {
                    node: chain
                        .iter()
                        .map(|&p| {
                            levels.node_of_level[sw.forest.patches[p].level].unwrap_or(body_node)
                        })
                        .collect(),
                    arc_mm: lv.iter().map(|&l| levels.value[l]).collect(),
                    ..Default::default()
                },
            });
            rasters.push(rs);
        }
    }

    // Robust peak of the slice density (per slice, edge or bundle), then fit
    // every slice.
    let mut at_points: Vec<f32> = rasters
        .iter()
        .flat_map(|rs| rs.iter().flat_map(|r| r.at_points.iter().copied()))
        .collect();
    let thr = opts.threshold_fraction * percentile(&mut at_points, 0.99);
    let thresholds: Vec<Vec<f32>> = rasters
        .iter()
        .map(|rs| match opts.threshold_scope {
            ThresholdScope::Bundle => vec![thr; rs.len()],
            ThresholdScope::Edge => {
                let mut v: Vec<f32> = rs
                    .iter()
                    .flat_map(|r| r.at_points.iter().copied())
                    .collect();
                vec![opts.threshold_fraction * percentile(&mut v, 0.99); rs.len()]
            }
            ThresholdScope::Slice => rs
                .iter()
                .map(|r| {
                    let mut v = r.at_points.clone();
                    opts.threshold_fraction * percentile(&mut v, 0.99)
                })
                .collect(),
        })
        .collect();
    let fits: Vec<Vec<Option<crate::superellipse::SuperellipseFit>>> = rasters
        .par_iter()
        .zip(thresholds.par_iter())
        .map(|(rs, th)| {
            rs.iter()
                .zip(th)
                .map(|(r, &t)| fit_superellipse(&grid, &r.img, t))
                .collect()
        })
        .collect();
    for (((e, rs), fs), th) in edges
        .iter_mut()
        .zip(rasters.iter())
        .zip(fits.iter())
        .zip(thresholds.iter())
    {
        e.profile.threshold = th.clone();
        let p = &mut e.profile;
        let n = rs.len();
        p.centre = rs.iter().map(|r| r.centre).collect();
        p.axis = rs.iter().map(|r| r.axis).collect();
        p.frame_u = rs.iter().map(|r| r.u).collect();
        p.frame_v = rs.iter().map(|r| r.v).collect();
        p.n_points = rs.iter().map(|r| r.n_points).collect();
        p.frac_tensor_axis = rs.iter().filter(|r| r.tensor_axis).count() as f32 / n.max(1) as f32;
        let get = |f: &dyn Fn(&crate::superellipse::SuperellipseFit) -> f32| -> Vec<f32> {
            fs.iter()
                .map(|o| o.map(|v| f(&v)).unwrap_or(f32::NAN))
                .collect()
        };
        p.a = get(&|f| f.a);
        p.b = get(&|f| f.b);
        p.theta = get(&|f| f.theta);
        p.n = get(&|f| f.n);
        p.iou = get(&|f| f.iou);
        p.area_mm2 = get(&|f| f.area);
        let x = &p.arc_mm;
        p.a_s = savgol(x, &p.a, opts.sg_window, opts.sg_order);
        p.b_s = savgol(x, &p.b, opts.sg_window, opts.sg_order);
        p.n_s = savgol(x, &p.n, opts.sg_window, opts.sg_order);
        p.theta_s = savgol(x, &unwrap_pi(&p.theta), opts.sg_window, opts.sg_order);
    }

    ReebGraph {
        method: "reeb".into(),
        morse: opts.morse,
        options: *opts,
        n_streamlines: n_sl,
        n_nodes,
        mid_node: mid,
        node_mm,
        delta,
        slice_threshold: thr,
        nodes,
        edges,
        n_alpha_pruned: n_alpha,
        n_contracted,
        n_absorbed,
        pruned,
    }
}

/// Is this edge a tuft: terminal, ending in a death (not swallowed by a
/// merge), and — for the distance sweep — not the trunk envelope itself.
pub fn is_tuft_edge(g: &ReebGraph, e: &ReebEdge) -> bool {
    e.terminal
        && g.nodes[e.to].event != "merge"
        && !(g.morse == MorseFunction::Distance && e.kind == "trunk")
}

/// Tuft report from the graph: one tuft per tuft edge per side ("body" tufts
/// of the distance sweep go to `body`).
pub fn tufts_from_graph(g: &ReebGraph, centroid: &Centroid, min_fraction: f32) -> TuftReport {
    let n_nodes = centroid.n_nodes();
    let mid = g.mid_node;
    let mut reports = Vec::new();
    for (side, terminal) in [("start", 0usize), ("end", n_nodes - 1), ("body", mid)] {
        let mut leaves: Vec<&ReebEdge> = g
            .edges
            .iter()
            .filter(|e| is_tuft_edge(g, e) && e.side == side && e.share >= min_fraction)
            .collect();
        leaves.sort_by_key(|e| std::cmp::Reverse(e.n_streamlines));
        let n_end: usize = g
            .edges
            .iter()
            .filter(|e| e.side == side)
            .map(|e| e.n_terminating)
            .sum();
        let mut tufts = Vec::new();
        let mut covered = 0usize;
        for (rank, e) in leaves.iter().enumerate() {
            let from = &g.nodes[e.from];
            let (branch, separates) = if g.morse == MorseFunction::Node && from.event == "root" {
                (terminal, false)
            } else {
                (e.body_node, true)
            };
            covered += e.n_terminating;
            tufts.push(Tuft {
                end: side.into(),
                cluster: rank,
                n_streamlines: e.n_streamlines,
                fraction: e.share,
                endpoint_centroid: e.endpoint_centroid,
                branch_node: branch,
                branch_arc_mm: centroid.arc_mm[branch],
                separates,
                terminal_separation_mm: f32::NAN,
                members: e.streamlines.iter().map(|&i| i as usize).collect(),
            });
        }
        reports.push(EndReport {
            end: side.into(),
            terminal_node: terminal,
            n_endpoints: g.n_streamlines,
            n_clusters_total: g
                .edges
                .iter()
                .filter(|e| is_tuft_edge(g, e) && e.side == side)
                .count(),
            n_tufts: tufts.len(),
            tuft_coverage: if n_end == 0 {
                0.0
            } else {
                covered as f32 / n_end as f32
            },
            tufts,
        });
    }
    let body = reports.pop().unwrap();
    let end = reports.pop().unwrap();
    let start = reports.pop().unwrap();
    TuftReport {
        n_streamlines: g.n_streamlines,
        trunk_mid_node: mid,
        method: TuftMethod::Reeb,
        scale_mm: g.options.epsilon_mm,
        density_threshold: f32::NAN,
        min_prominence: f32::NAN,
        min_fraction,
        branch_threshold_mm: f32::NAN,
        start,
        end,
        body: if g.morse == MorseFunction::Distance {
            Some(body)
        } else {
            None
        },
        detail: None,
    }
}

fn xml_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

fn join_f32(v: &[f32]) -> String {
    v.iter()
        .map(|x| {
            if x.is_finite() {
                format!("{x:.4}")
            } else {
                "nan".into()
            }
        })
        .collect::<Vec<_>>()
        .join(",")
}

/// GraphML export: nodes carry x, y, z, node, arc_mm, event, side, size;
/// edges carry weight (streamlines), share, side, kind, terminal, node_from,
/// node_to, length_mm, n_terminating and the smoothed a/b/theta/n profiles
/// as comma-separated strings.
pub fn write_graphml(g: &ReebGraph, path: &std::path::Path) -> std::io::Result<()> {
    use std::io::Write;
    let mut f = std::fs::File::create(path)?;
    writeln!(f, "<?xml version=\"1.0\" encoding=\"UTF-8\"?>")?;
    writeln!(
        f,
        "<graphml xmlns=\"http://graphml.graphdrawing.org/xmlns\">"
    )?;
    for (id, ty) in [
        ("x", "double"),
        ("y", "double"),
        ("z", "double"),
        ("node", "int"),
        ("arc_mm", "double"),
        ("event", "string"),
        ("side", "string"),
        ("size", "int"),
        ("level_mm", "double"),
    ] {
        writeln!(
            f,
            "  <key id=\"{id}\" for=\"node\" attr.name=\"{id}\" attr.type=\"{ty}\"/>"
        )?;
    }
    for (id, ty) in [
        ("weight", "int"),
        ("share", "double"),
        ("eside", "string"),
        ("kind", "string"),
        ("terminal", "boolean"),
        ("node_from", "int"),
        ("node_to", "int"),
        ("body_node", "int"),
        ("level_from_mm", "double"),
        ("level_to_mm", "double"),
        ("length_mm", "double"),
        ("n_terminating", "int"),
        ("profile_nodes", "string"),
        ("a_s", "string"),
        ("b_s", "string"),
        ("theta_s", "string"),
        ("n_s", "string"),
    ] {
        writeln!(
            f,
            "  <key id=\"{id}\" for=\"edge\" attr.name=\"{id}\" attr.type=\"{ty}\"/>"
        )?;
    }
    writeln!(f, "  <graph id=\"reeb\" edgedefault=\"directed\">")?;
    for n in &g.nodes {
        writeln!(f, "    <node id=\"n{}\">", n.id)?;
        writeln!(f, "      <data key=\"x\">{}</data>", n.position[0])?;
        writeln!(f, "      <data key=\"y\">{}</data>", n.position[1])?;
        writeln!(f, "      <data key=\"z\">{}</data>", n.position[2])?;
        writeln!(f, "      <data key=\"node\">{}</data>", n.node)?;
        writeln!(f, "      <data key=\"arc_mm\">{}</data>", n.arc_mm)?;
        writeln!(
            f,
            "      <data key=\"event\">{}</data>",
            xml_escape(&n.event)
        )?;
        writeln!(f, "      <data key=\"side\">{}</data>", xml_escape(&n.side))?;
        writeln!(f, "      <data key=\"size\">{}</data>", n.n_streamlines)?;
        writeln!(f, "      <data key=\"level_mm\">{}</data>", n.level_mm)?;
        writeln!(f, "    </node>")?;
    }
    for e in &g.edges {
        writeln!(
            f,
            "    <edge id=\"e{}\" source=\"n{}\" target=\"n{}\">",
            e.id, e.from, e.to
        )?;
        writeln!(f, "      <data key=\"weight\">{}</data>", e.n_streamlines)?;
        writeln!(f, "      <data key=\"share\">{}</data>", e.share)?;
        writeln!(
            f,
            "      <data key=\"eside\">{}</data>",
            xml_escape(&e.side)
        )?;
        writeln!(f, "      <data key=\"kind\">{}</data>", xml_escape(&e.kind))?;
        writeln!(f, "      <data key=\"terminal\">{}</data>", e.terminal)?;
        writeln!(f, "      <data key=\"node_from\">{}</data>", e.node_from)?;
        writeln!(f, "      <data key=\"node_to\">{}</data>", e.node_to)?;
        writeln!(f, "      <data key=\"body_node\">{}</data>", e.body_node)?;
        writeln!(
            f,
            "      <data key=\"level_from_mm\">{}</data>",
            e.level_from_mm
        )?;
        writeln!(
            f,
            "      <data key=\"level_to_mm\">{}</data>",
            e.level_to_mm
        )?;
        writeln!(f, "      <data key=\"length_mm\">{}</data>", e.length_mm)?;
        writeln!(
            f,
            "      <data key=\"n_terminating\">{}</data>",
            e.n_terminating
        )?;
        writeln!(
            f,
            "      <data key=\"profile_nodes\">{}</data>",
            e.profile
                .node
                .iter()
                .map(|n| n.to_string())
                .collect::<Vec<_>>()
                .join(",")
        )?;
        writeln!(
            f,
            "      <data key=\"a_s\">{}</data>",
            join_f32(&e.profile.a_s)
        )?;
        writeln!(
            f,
            "      <data key=\"b_s\">{}</data>",
            join_f32(&e.profile.b_s)
        )?;
        writeln!(
            f,
            "      <data key=\"theta_s\">{}</data>",
            join_f32(&e.profile.theta_s)
        )?;
        writeln!(
            f,
            "      <data key=\"n_s\">{}</data>",
            join_f32(&e.profile.n_s)
        )?;
        writeln!(f, "    </edge>")?;
    }
    writeln!(f, "  </graph>")?;
    writeln!(f, "</graphml>")?;
    Ok(())
}

/// Distance helper kept public for tests.
pub fn node_distance(a: &ReebNode, b: &ReebNode) -> f32 {
    dist(a.position, b.position)
}
