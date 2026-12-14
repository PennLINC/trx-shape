//! Representative centroid of a bundle with a fixed node count and a fixed
//! orientation.

use serde::{Deserialize, Serialize};

use crate::geometry::{cumulative_arc, dist, mdf, mean, resample, tangents, P3};
use crate::io::Mask;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CentroidMethod {
    /// Mean of the oriented, resampled streamlines after dropping outliers
    /// (QuickBundles single-cluster centroid).
    Mean,
    /// The streamline minimising the summed MDF distance to all others.
    Medoid,
}

#[derive(Debug)]
pub struct CentroidOptions {
    pub n_nodes: usize,
    pub method: CentroidMethod,
    /// Streamlines with MDF to the provisional mean above this (mm) are
    /// excluded from the final mean / medoid. `None` keeps everything.
    pub outlier_mdf_mm: Option<f32>,
    /// Flip the final centroid so node 0 is closer to this point.
    pub start_point: Option<P3>,
    /// Flip the final centroid so node 0 lies in `start_mask` (and/or the last
    /// node in `end_mask`).
    pub start_mask: Option<Mask>,
    pub end_mask: Option<Mask>,
}

impl Default for CentroidOptions {
    fn default() -> Self {
        Self {
            n_nodes: 100,
            method: CentroidMethod::Mean,
            outlier_mdf_mm: Some(20.0),
            start_point: None,
            start_mask: None,
            end_mask: None,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Centroid {
    pub nodes: Vec<P3>,
    /// Cumulative arc length at each node, mm.
    pub arc_mm: Vec<f32>,
    pub tangents: Vec<P3>,
    pub length_mm: f32,
    pub method: CentroidMethod,
    pub n_input_streamlines: usize,
    pub n_used_streamlines: usize,
    /// Mean MDF (mm) of the used streamlines to the centroid.
    pub mean_mdf_mm: f32,
    /// How node 0 was chosen: "reference", "start-point", "masks", "flipped-by-mean".
    pub orientation: String,
}

impl Centroid {
    pub fn from_nodes(nodes: Vec<P3>) -> Self {
        let arc = cumulative_arc(&nodes);
        let length = *arc.last().unwrap_or(&0.0);
        Self {
            tangents: tangents(&nodes),
            arc_mm: arc,
            length_mm: length,
            nodes,
            method: CentroidMethod::Mean,
            n_input_streamlines: 0,
            n_used_streamlines: 0,
            mean_mdf_mm: 0.0,
            orientation: "as-given".into(),
        }
    }

    pub fn n_nodes(&self) -> usize {
        self.nodes.len()
    }

    pub fn reverse(&mut self) {
        self.nodes.reverse();
        self.arc_mm = cumulative_arc(&self.nodes);
        self.tangents = tangents(&self.nodes);
    }
}

/// Flip streamlines (already resampled) so each minimises MDF to `reference`.
fn orient_to(streamlines: &mut [Vec<P3>], reference: &[P3]) -> usize {
    let mut flipped = 0;
    for s in streamlines.iter_mut() {
        let (_, f) = mdf(s, reference);
        if f {
            s.reverse();
            flipped += 1;
        }
    }
    flipped
}

/// Compute a centroid. `reference` (optional) fixes the orientation: all
/// streamlines are flipped to match it; otherwise the first streamline seeds
/// the orientation and the mean is refined iteratively.
pub fn compute_centroid(
    streamlines: &[Vec<P3>],
    reference: Option<&[P3]>,
    opts: &CentroidOptions,
) -> Option<Centroid> {
    if streamlines.is_empty() {
        return None;
    }
    let n = opts.n_nodes.max(2);
    let mut rs: Vec<Vec<P3>> = streamlines.iter().map(|s| resample(s, n)).collect();

    let mut orientation = String::from("reference");
    let mut reference_nodes: Vec<P3> = match reference {
        Some(r) => resample(r, n),
        None => {
            orientation = "first-streamline".into();
            rs[0].clone()
        }
    };
    // Iterate: orient to the current reference, replace reference by mean.
    for _ in 0..3 {
        orient_to(&mut rs, &reference_nodes);
        reference_nodes = mean_streamline(&rs);
    }
    let provisional = reference_nodes;

    // Outlier rejection by MDF to the provisional mean.
    let keep: Vec<usize> = (0..rs.len())
        .filter(|&i| match opts.outlier_mdf_mm {
            Some(t) => mdf(&rs[i], &provisional).0 <= t,
            None => true,
        })
        .collect();
    let keep = if keep.is_empty() {
        (0..rs.len()).collect()
    } else {
        keep
    };
    let used: Vec<&Vec<P3>> = keep.iter().map(|&i| &rs[i]).collect();

    let nodes: Vec<P3> = match opts.method {
        CentroidMethod::Mean => {
            let m = mean_streamline_refs(&used);
            // Re-parametrize to equal arc spacing (the mean of resampled
            // streamlines is not necessarily evenly spaced).
            resample(&m, n)
        }
        CentroidMethod::Medoid => {
            let mut best = (f32::INFINITY, 0usize);
            for (i, a) in used.iter().enumerate() {
                let s: f32 = used.iter().map(|b| mdf(a, b).0).sum();
                if s < best.0 {
                    best = (s, i);
                }
            }
            used[best.1].clone()
        }
    };
    let mean_mdf = used.iter().map(|s| mdf(s, &nodes).0).sum::<f32>() / used.len() as f32;

    let mut c = Centroid::from_nodes(nodes);
    c.method = opts.method;
    c.n_input_streamlines = streamlines.len();
    c.n_used_streamlines = used.len();
    c.mean_mdf_mm = mean_mdf;
    c.orientation = orientation;

    // Optional absolute orientation.
    if let Some(sp) = opts.start_point {
        let d0 = dist(c.nodes[0], sp);
        let d1 = dist(*c.nodes.last().unwrap(), sp);
        if d1 < d0 {
            c.reverse();
        }
        c.orientation = "start-point".into();
    }
    if opts.start_mask.is_some() || opts.end_mask.is_some() {
        let score = |nodes: &[P3]| -> i32 {
            let mut s = 0;
            if let Some(m) = &opts.start_mask {
                if first_in_mask(nodes, m) {
                    s += 1;
                }
                if first_in_mask(&nodes.iter().rev().copied().collect::<Vec<_>>(), m) {
                    s -= 1;
                }
            }
            if let Some(m) = &opts.end_mask {
                if first_in_mask(&nodes.iter().rev().copied().collect::<Vec<_>>(), m) {
                    s += 1;
                }
                if first_in_mask(nodes, m) {
                    s -= 1;
                }
            }
            s
        };
        if score(&c.nodes) < 0 {
            c.reverse();
        }
        c.orientation = "masks".into();
    }
    Some(c)
}

/// True if any of the first 10% of nodes falls inside the mask.
fn first_in_mask(nodes: &[P3], m: &Mask) -> bool {
    let k = (nodes.len() / 10).max(1);
    nodes.iter().take(k).any(|&p| m.contains(p))
}

fn mean_streamline(rs: &[Vec<P3>]) -> Vec<P3> {
    let refs: Vec<&Vec<P3>> = rs.iter().collect();
    mean_streamline_refs(&refs)
}

fn mean_streamline_refs(rs: &[&Vec<P3>]) -> Vec<P3> {
    let n = rs[0].len();
    (0..n)
        .map(|i| {
            let col: Vec<P3> = rs.iter().map(|s| s[i]).collect();
            mean(&col)
        })
        .collect()
}
