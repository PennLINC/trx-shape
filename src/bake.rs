//! Population template "baking": from many sessions' bundles in one template
//! space, label every streamline by its (start atlas tuft, end atlas tuft)
//! pair, keep the pairs that are prevalent across subjects, and pick a
//! sparse set of representative streamlines (greedy k-medoids under MDF)
//! per pair, in numbers proportional to the pair's mean share. The result is
//! a new template bundle whose branching structure is a majority vote across
//! subjects rather than a streamline-count vote.

use std::collections::{BTreeMap, HashMap};

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::assign::NodeAssigner;
use crate::atlas::TuftAtlas;
use crate::centroid::Centroid;
use crate::geometry::{mdf, resample, resample_step, P3};
use crate::tufts::split_endpoints;

#[derive(Clone, Copy, Debug)]
pub struct BakeOptions {
    /// A pair counts for a subject when its share is >= this in every session.
    pub min_share: f32,
    /// Keep pairs present in at least this fraction of subjects.
    pub min_prevalence: f32,
    /// Total streamlines in the baked template.
    pub n_streamlines: usize,
    /// Streamlines sampled (evenly) per input file into the medoid pool.
    pub per_file: usize,
    /// Cap on the pool size per pair before k-medoids.
    pub max_pool: usize,
    /// Points per streamline for MDF.
    pub mdf_points: usize,
}

impl Default for BakeOptions {
    fn default() -> Self {
        Self {
            min_share: 0.02,
            min_prevalence: 0.5,
            n_streamlines: 500,
            per_file: 2000,
            max_pool: 3000,
            mdf_points: 50,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PairRecord {
    pub start_tuft: usize,
    pub end_tuft: usize,
    /// Fraction of subjects where the pair holds >= min_share in every session.
    pub prevalence: f32,
    pub mean_share: f32,
    pub n_files_with_pair: usize,
    pub kept: bool,
    pub n_selected: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BakeManifest {
    pub n_files: usize,
    pub n_subjects: usize,
    pub min_share: f32,
    pub min_prevalence: f32,
    pub n_streamlines_requested: usize,
    pub n_streamlines_selected: usize,
    pub pairs: Vec<PairRecord>,
}

pub struct BakeResult {
    pub manifest: BakeManifest,
    /// Selected streamlines (0.5 mm resampled) with their pair group name.
    pub streamlines: Vec<(String, Vec<P3>)>,
}

struct Labeled {
    file: usize,
    pair: (usize, usize),
    points: Vec<P3>,
    mdf_pts: Vec<P3>,
}

/// Greedy k-medoids (facility location): first the medoid, then repeatedly
/// the candidate that most reduces the summed distance of all pool members
/// to their nearest selected streamline.
fn greedy_medoids(d: &[f32], n: usize, k: usize) -> Vec<usize> {
    if n == 0 || k == 0 {
        return Vec::new();
    }
    let k = k.min(n);
    let mut selected = Vec::with_capacity(k);
    let mut nearest = vec![f32::INFINITY; n];
    for _ in 0..k {
        let best = (0..n)
            .into_par_iter()
            .filter(|i| !selected.contains(i))
            .map(|c| {
                let gain: f32 = (0..n).map(|j| (nearest[j] - d[c * n + j]).max(0.0)).sum();
                (gain, c)
            })
            .reduce(
                || (f32::NEG_INFINITY, usize::MAX),
                |a, b| {
                    if b.0 > a.0 || (b.0 == a.0 && b.1 < a.1) {
                        b
                    } else {
                        a
                    }
                },
            );
        if best.1 == usize::MAX {
            break;
        }
        selected.push(best.1);
        for j in 0..n {
            nearest[j] = nearest[j].min(d[best.1 * n + j]);
        }
    }
    selected
}

/// `subject_of[i]` gives the subject id of `bundles[i]`.
pub fn bake(
    bundles: &[Vec<Vec<P3>>],
    subject_of: &[String],
    centroid: &Centroid,
    atlas: &TuftAtlas,
    opts: &BakeOptions,
) -> BakeResult {
    let assigner = NodeAssigner::new(&centroid.nodes);
    // 1. Label streamlines per file; per-file pair shares; balanced pool.
    type FileData = (HashMap<(usize, usize), f32>, Vec<Labeled>);
    let per_file: Vec<FileData> = bundles
        .par_iter()
        .enumerate()
        .map(|(fi, sl)| {
            let resampled: Vec<Vec<P3>> = sl.iter().map(|s| resample_step(s, 0.5)).collect();
            let assigned = assigner.assign_all(&resampled);
            let (sp, ep) = split_endpoints(&resampled, &assigned);
            let s_lab = atlas
                .start
                .grid
                .assign(&sp.iter().map(|x| x.1).collect::<Vec<_>>(), atlas.scale_mm);
            let e_lab = atlas
                .end
                .grid
                .assign(&ep.iter().map(|x| x.1).collect::<Vec<_>>(), atlas.scale_mm);
            let mut pair_of: Vec<Option<(usize, usize)>> = vec![None; sl.len()];
            for (k, (s, e)) in sp.iter().zip(ep.iter()).enumerate() {
                if let (Some(a), Some(b)) = (s_lab[k], e_lab[k]) {
                    pair_of[s.0] = Some((a, b));
                    debug_assert_eq!(s.0, e.0);
                }
            }
            let mut counts: HashMap<(usize, usize), usize> = HashMap::new();
            for p in pair_of.iter().flatten() {
                *counts.entry(*p).or_insert(0) += 1;
            }
            let shares: HashMap<(usize, usize), f32> = counts
                .into_iter()
                .map(|(p, c)| (p, c as f32 / sl.len().max(1) as f32))
                .collect();
            let stride = (sl.len() / opts.per_file.max(1)).max(1);
            let pool: Vec<Labeled> = (0..sl.len())
                .step_by(stride)
                .filter_map(|i| {
                    pair_of[i].map(|pair| Labeled {
                        file: fi,
                        pair,
                        mdf_pts: resample(&resampled[i], opts.mdf_points),
                        points: resampled[i].clone(),
                    })
                })
                .collect();
            (shares, pool)
        })
        .collect();

    // 2. Prevalence per pair across subjects.
    let mut subjects: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (fi, s) in subject_of.iter().enumerate() {
        subjects.entry(s.clone()).or_default().push(fi);
    }
    let mut all_pairs: BTreeMap<(usize, usize), (usize, f32)> = BTreeMap::new();
    for (shares, _) in &per_file {
        for (p, sh) in shares {
            let e = all_pairs.entry(*p).or_insert((0, 0.0));
            e.0 += 1;
            e.1 += sh;
        }
    }
    let mut records: Vec<PairRecord> = all_pairs
        .iter()
        .map(|(&(a, b), &(nf, sum))| {
            let qualifying = subjects
                .values()
                .filter(|files| {
                    files.iter().all(|&fi| {
                        per_file[fi].0.get(&(a, b)).copied().unwrap_or(0.0) >= opts.min_share
                    })
                })
                .count();
            let prevalence = qualifying as f32 / subjects.len().max(1) as f32;
            PairRecord {
                start_tuft: a,
                end_tuft: b,
                prevalence,
                mean_share: sum / bundles.len().max(1) as f32,
                n_files_with_pair: nf,
                kept: prevalence >= opts.min_prevalence,
                n_selected: 0,
            }
        })
        .collect();
    let kept_share: f32 = records
        .iter()
        .filter(|r| r.kept)
        .map(|r| r.mean_share)
        .sum();

    // 3. Medoids per kept pair.
    let mut out: Vec<(String, Vec<P3>)> = Vec::new();
    for r in records.iter_mut().filter(|r| r.kept) {
        let want = ((opts.n_streamlines as f32 * r.mean_share / kept_share.max(1e-6)).round()
            as usize)
            .max(1);
        let mut pool: Vec<&Labeled> = per_file
            .iter()
            .flat_map(|(_, p)| p.iter())
            .filter(|l| l.pair == (r.start_tuft, r.end_tuft))
            .collect();
        let stride = (pool.len() / opts.max_pool.max(1)).max(1);
        pool = pool.into_iter().step_by(stride).collect();
        let n = pool.len();
        let d: Vec<f32> = (0..n * n)
            .into_par_iter()
            .map(|ij| {
                let (i, j) = (ij / n, ij % n);
                if i == j {
                    0.0
                } else {
                    mdf(&pool[i].mdf_pts, &pool[j].mdf_pts).0
                }
            })
            .collect();
        let sel = greedy_medoids(&d, n, want);
        r.n_selected = sel.len();
        let name = format!("pair_s{}_e{}", r.start_tuft, r.end_tuft);
        for i in sel {
            let _ = pool[i].file;
            out.push((name.clone(), pool[i].points.clone()));
        }
    }
    let n_sel = out.len();
    BakeResult {
        manifest: BakeManifest {
            n_files: bundles.len(),
            n_subjects: subjects.len(),
            min_share: opts.min_share,
            min_prevalence: opts.min_prevalence,
            n_streamlines_requested: opts.n_streamlines,
            n_streamlines_selected: n_sel,
            pairs: records,
        },
        streamlines: out,
    }
}
