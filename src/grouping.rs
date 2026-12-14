//! Tufts from the trajectory grouping structure (Buchin, Buchin, van
//! Kreveld, Speckmann & Staals 2013), the generic Reeb-graph grouping that
//! ReeBundle (Shailja et al. 2023) specialises to streamlines.
//!
//! "Time" is the centroid node index. At node k the entities are the
//! streamlines that have a point assigned to k; two are ε-connected when
//! their points at k lie within `scale_mm` (single linkage). The connected
//! components at each node are tracked from the trunk midpoint outward to
//! each end by streamline-membership overlap; a component with two
//! significant successors is a split, one with two significant predecessors
//! a merge. The result is a Reeb graph whose edges are groups. A tuft at an
//! end is a group in which at least `min_fraction` of the streamlines
//! terminate; its branch node is the node where that group was born by a
//! split. Only two parameters: ε and the minimum group size.

use std::collections::HashMap;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::centroid::Centroid;
use crate::geometry::{mean, P3};
use crate::tufts::{single_linkage, split_endpoints, EndReport, Tuft, TuftMethod, TuftReport};

pub const NONE: u32 = u32::MAX;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ReebEdge {
    pub id: usize,
    /// "start" or "end": which half of the bundle the sweep covered.
    pub end: String,
    /// Parent edges (empty for a root at the midpoint; one for a split
    /// child; two or more for a merge).
    pub parents: Vec<usize>,
    /// "root", "split", "merge" or "birth" (a group appearing from nothing).
    pub kind: String,
    pub birth_node: usize,
    pub death_node: usize,
    /// Largest streamline count the group reached.
    pub max_size: usize,
    /// Streamlines whose terminal point at this end lies in the group.
    pub n_terminating: usize,
    /// Set when this edge was a split that re-merged within `scale` mm and
    /// was folded back into its parent (persistence rule).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub merged_into: Option<usize>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ReebGraphReport {
    pub scale_mm: f32,
    pub min_group: usize,
    pub edges: Vec<ReebEdge>,
}

/// ε-components of the streamlines at every node: `comp[k][i]` is the
/// component id of streamline `i` at node `k`, or `NONE`.
fn components_per_node(
    resampled: &[Vec<P3>],
    assigned: &[Vec<u32>],
    n_nodes: usize,
    scale: f32,
) -> (Vec<Vec<u32>>, Vec<usize>) {
    let n_sl = resampled.len();
    // Gather (point, streamline) per node.
    let mut per_node: Vec<Vec<(P3, u32)>> = vec![Vec::new(); n_nodes];
    for (i, (s, a)) in resampled.iter().zip(assigned.iter()).enumerate() {
        for (p, &k) in s.iter().zip(a.iter()) {
            per_node[k as usize].push((*p, i as u32));
        }
    }
    let results: Vec<(Vec<u32>, usize)> = per_node
        .par_iter()
        .map(|items| {
            let pts: Vec<P3> = items.iter().map(|x| x.0).collect();
            let labels = single_linkage(&pts, scale);
            // Streamlines with several points at this node: union their labels.
            let n_lab = labels.iter().copied().max().map(|m| m + 1).unwrap_or(0);
            let mut parent: Vec<usize> = (0..n_lab).collect();
            fn find(p: &mut [usize], mut i: usize) -> usize {
                while p[i] != i {
                    p[i] = p[p[i]];
                    i = p[i];
                }
                i
            }
            let mut first_label: HashMap<u32, usize> = HashMap::new();
            for (j, &(_, si)) in items.iter().enumerate() {
                match first_label.get(&si) {
                    Some(&l0) => {
                        let (a, b) = (find(&mut parent, l0), find(&mut parent, labels[j]));
                        if a != b {
                            parent[a] = b;
                        }
                    }
                    None => {
                        first_label.insert(si, labels[j]);
                    }
                }
            }
            let mut dense: HashMap<usize, u32> = HashMap::new();
            let mut comp = vec![NONE; n_sl];
            for (j, &(_, si)) in items.iter().enumerate() {
                let r = find(&mut parent, labels[j]);
                let next = dense.len() as u32;
                let id = *dense.entry(r).or_insert(next);
                comp[si as usize] = id;
            }
            (comp, dense.len())
        })
        .collect();
    let mut comp = Vec::with_capacity(n_nodes);
    let mut n_comp = Vec::with_capacity(n_nodes);
    for (c, n) in results {
        comp.push(c);
        n_comp.push(n);
    }
    (comp, n_comp)
}

struct Sweep {
    edges: Vec<ReebEdge>,
    /// edge id of (position in sweep order, component id)
    edge_of: Vec<Vec<usize>>,
}

/// Sweep from the midpoint outward along `order` (a list of node indices).
fn sweep(
    comp: &[Vec<u32>],
    n_comp: &[usize],
    order: &[usize],
    min_link: usize,
    min_persist: usize,
    end: &str,
) -> Sweep {
    let mut edges: Vec<ReebEdge> = Vec::new();
    let mut edge_of: Vec<Vec<usize>> = Vec::with_capacity(order.len());
    let size_of = |k: usize, c: u32| -> usize { comp[k].iter().filter(|&&x| x == c).count() };

    // Root edges at the first node of the sweep.
    let k0 = order[0];
    let mut cur: Vec<usize> = Vec::with_capacity(n_comp[k0]);
    for c in 0..n_comp[k0] {
        let id = edges.len();
        edges.push(ReebEdge {
            id,
            end: end.to_string(),
            parents: Vec::new(),
            kind: "root".into(),
            birth_node: k0,
            death_node: k0,
            max_size: size_of(k0, c as u32),
            n_terminating: 0,
            merged_into: None,
        });
        cur.push(id);
    }
    edge_of.push(cur.clone());

    for w in order.windows(2) {
        let (ka, kb) = (w[0], w[1]);
        // Overlap counts between components at ka and kb.
        let mut overlap: HashMap<(u32, u32), usize> = HashMap::new();
        for (&a, &b) in comp[ka].iter().zip(comp[kb].iter()) {
            if a != NONE && b != NONE {
                *overlap.entry((a, b)).or_insert(0) += 1;
            }
        }
        let mut succ: Vec<Vec<u32>> = vec![Vec::new(); n_comp[ka]];
        let mut pred: Vec<Vec<u32>> = vec![Vec::new(); n_comp[kb]];
        for (&(a, b), &n) in &overlap {
            if n >= min_link {
                succ[a as usize].push(b);
                pred[b as usize].push(a);
            }
        }
        let prev = edge_of.last().unwrap().clone();
        let mut next: Vec<usize> = vec![usize::MAX; n_comp[kb]];
        for b in 0..n_comp[kb] {
            let size_b = size_of(kb, b as u32);
            let p = &pred[b];
            let new_edge = |edges: &mut Vec<ReebEdge>, kind: &str, parents: Vec<usize>| -> usize {
                let id = edges.len();
                edges.push(ReebEdge {
                    id,
                    end: end.to_string(),
                    parents,
                    kind: kind.into(),
                    birth_node: kb,
                    death_node: kb,
                    max_size: size_b,
                    n_terminating: 0,
                    merged_into: None,
                });
                id
            };
            next[b] = match p.len() {
                0 => new_edge(&mut edges, "birth", Vec::new()),
                1 => {
                    let a = p[0] as usize;
                    if succ[a].len() == 1 {
                        let e = prev[a];
                        edges[e].death_node = kb;
                        edges[e].max_size = edges[e].max_size.max(size_b);
                        e
                    } else {
                        new_edge(&mut edges, "split", vec![prev[a]])
                    }
                }
                _ => {
                    let mut parents: Vec<usize> = p.iter().map(|&a| prev[a as usize]).collect();
                    parents.sort_unstable();
                    parents.dedup();
                    new_edge(&mut edges, "merge", parents)
                }
            };
        }
        edge_of.push(next);
    }
    collapse_flicker(&mut edges, &mut edge_of, min_persist);
    Sweep { edges, edge_of }
}

/// Persistence rule (the δ of the grouping structure, here fixed to the
/// spatial scale): a split whose children all merge back into one group
/// within `min_persist` nodes is not a real split. The children and the
/// merge edge are folded into the parent, which then continues through.
fn collapse_flicker(edges: &mut [ReebEdge], edge_of: &mut [Vec<usize>], min_persist: usize) {
    let n = edges.len();
    let mut rep: Vec<usize> = (0..n).collect();
    fn resolve(rep: &mut [usize], mut i: usize) -> usize {
        while rep[i] != i {
            rep[i] = rep[rep[i]];
            i = rep[i];
        }
        i
    }
    loop {
        let mut changed = false;
        for m in 0..n {
            if edges[m].kind != "merge" || rep[m] != m {
                continue;
            }
            let parents: Vec<usize> = edges[m]
                .parents
                .iter()
                .map(|&p| resolve(&mut rep, p))
                .collect();
            let mut ps = parents.clone();
            ps.sort_unstable();
            ps.dedup();
            if ps.len() < 2
                || ps
                    .iter()
                    .any(|&p| edges[p].kind != "split" || edges[p].parents.len() != 1)
            {
                continue;
            }
            let g = resolve(&mut rep, edges[ps[0]].parents[0]);
            if ps
                .iter()
                .any(|&p| resolve(&mut rep, edges[p].parents[0]) != g)
            {
                continue;
            }
            // Every live child of g must take part in the merge.
            let mut children: Vec<usize> = Vec::new();
            for e in 0..n {
                if rep[e] == e && edges[e].kind == "split" && edges[e].parents.len() == 1 {
                    let pe = edges[e].parents[0];
                    if resolve(&mut rep, pe) == g {
                        children.push(e);
                    }
                }
            }
            if children.iter().any(|c| !ps.contains(c)) {
                continue;
            }
            let span = edges[m].birth_node.abs_diff(edges[ps[0]].birth_node);
            if span >= min_persist {
                continue;
            }
            // Fold children and the merge edge into g.
            let mut term = 0;
            let mut max_size = edges[g].max_size;
            for &e in ps.iter().chain(std::iter::once(&m)) {
                term += edges[e].n_terminating;
                max_size = max_size.max(edges[e].max_size);
                edges[e].merged_into = Some(g);
                rep[e] = g;
            }
            edges[g].n_terminating += term;
            edges[g].max_size = max_size;
            edges[g].death_node = edges[m].death_node;
            changed = true;
        }
        if !changed {
            break;
        }
    }
    #[allow(clippy::needless_range_loop)]
    for e in 0..n {
        if resolve(&mut rep, e) != e {
            continue;
        }
        let ps: Vec<usize> = edges[e]
            .parents
            .iter()
            .map(|&p| resolve(&mut rep, p))
            .collect();
        let edge = &mut edges[e];
        edge.parents = ps;
        edge.parents.sort_unstable();
        edge.parents.dedup();
    }
    for row in edge_of.iter_mut() {
        for v in row.iter_mut() {
            *v = resolve(&mut rep, *v);
        }
    }
}

/// Run the grouping structure on both halves and build a tuft report.
pub fn find_tufts_grouping(
    resampled: &[Vec<P3>],
    assigned: &[Vec<u32>],
    centroid: &Centroid,
    scale_mm: f32,
    min_fraction: f32,
) -> (TuftReport, ReebGraphReport) {
    let n_nodes = centroid.n_nodes();
    let n_sl = resampled.len();
    let mid = n_nodes / 2;
    let min_group = ((min_fraction * n_sl as f32).ceil() as usize).max(1);
    let node_mm = centroid.length_mm / (n_nodes.max(2) - 1) as f32;
    let min_persist = ((scale_mm / node_mm.max(1e-3)).ceil() as usize).max(1);
    let (comp, n_comp) = components_per_node(resampled, assigned, n_nodes, scale_mm);
    let (start_pts, end_pts) = split_endpoints(resampled, assigned);

    let mut all_edges: Vec<ReebEdge> = Vec::new();
    let mut reports = Vec::new();
    for (end_name, order, pts) in [
        ("start", (0..=mid).rev().collect::<Vec<usize>>(), &start_pts),
        ("end", (mid..n_nodes).collect::<Vec<usize>>(), &end_pts),
    ] {
        let mut sw = sweep(&comp, &n_comp, &order, min_group, min_persist, end_name);
        let pos_of_node: HashMap<usize, usize> =
            order.iter().enumerate().map(|(p, &k)| (k, p)).collect();
        // Terminal edge per streamline.
        let mut term_edge: Vec<Option<usize>> = vec![None; n_sl];
        for &(i, _, k) in pts.iter() {
            let c = comp[k as usize][i];
            if c == NONE {
                continue;
            }
            if let Some(&p) = pos_of_node.get(&(k as usize)) {
                let e = sw.edge_of[p][c as usize];
                term_edge[i] = Some(e);
                sw.edges[e].n_terminating += 1;
            }
        }
        // Largest root = the trunk.
        let trunk_root = sw
            .edges
            .iter()
            .filter(|e| e.kind == "root" && e.merged_into.is_none())
            .max_by_key(|e| e.max_size)
            .map(|e| e.id);
        let terminal = order[order.len() - 1];
        let mut leaf_ids: Vec<usize> = sw
            .edges
            .iter()
            .filter(|e| e.merged_into.is_none() && e.n_terminating >= min_group)
            .map(|e| e.id)
            .collect();
        leaf_ids.sort_by_key(|&e| std::cmp::Reverse(sw.edges[e].n_terminating));
        let mut tufts = Vec::new();
        let mut covered = 0usize;
        for (rank, &e) in leaf_ids.iter().enumerate() {
            let members: Vec<usize> = (0..n_sl).filter(|&i| term_edge[i] == Some(e)).collect();
            let ep: Vec<P3> = members
                .iter()
                .map(|&i| pts.iter().find(|x| x.0 == i).map(|x| x.1).unwrap())
                .collect();
            covered += members.len();
            let edge = &sw.edges[e];
            let (branch, separates) = if Some(e) == trunk_root {
                (terminal, false)
            } else if edge.kind == "root" {
                (mid, true)
            } else {
                // Birth node is the first node of the new group; the split
                // vertex sits between it and the previous node.
                (edge.birth_node, true)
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
            n_clusters_total: sw.edges.iter().filter(|e| e.n_terminating > 0).count(),
            n_tufts: tufts.len(),
            tuft_coverage: if pts.is_empty() {
                0.0
            } else {
                covered as f32 / pts.len() as f32
            },
            tufts,
        });
        let offset = all_edges.len();
        for mut e in sw.edges {
            e.id += offset;
            e.parents.iter_mut().for_each(|p| *p += offset);
            all_edges.push(e);
        }
    }
    let end = reports.pop().unwrap();
    let start = reports.pop().unwrap();
    (
        TuftReport {
            n_streamlines: n_sl,
            trunk_mid_node: mid,
            method: TuftMethod::Grouping,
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
        ReebGraphReport {
            scale_mm,
            min_group,
            edges: all_edges,
        },
    )
}
