//! Matching per-session Reeb tuft graphs (in one template space) to a
//! consensus template graph.
//!
//! Template: junctions (split vertices) of all sessions are clustered per
//! side by average linkage at `cluster_mm` on their template-space position
//! combined with their template node index (scaled to mm); clusters present
//! in at least `min_presence` of the sessions become template junctions,
//! parented by the most frequent template junction among their members'
//! parents (closer to the midpoint) or by the root. The leaves hanging from
//! a template junction are clustered the same way on their endpoint
//! centroids; sub-trees under non-template junctions are collapsed into one
//! leaf first.
//!
//! Matching: top-down tree alignment. At every junction the template's
//! children and the session's children are matched as unordered sets by
//! Hungarian assignment on cost = |Δ branch node| × node_mm + |Δ endpoint
//! centroid| + |Δ share| × `share_scale_mm`, pairs above `max_cost_mm`
//! rejected. A template junction matched to a session leaf (the session did
//! not split there) hands that leaf to its best-matching descendant template
//! leaf; a template leaf matched to a session junction takes the session's
//! collapsed sub-tree.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use crate::geometry::{dist, P3};
use crate::reeb::{is_tuft_edge, nanf, MorseFunction, ReebGraph};
use crate::superellipse::resample_profile;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MatchOptions {
    /// Average-linkage cut for junctions and leaves, mm. Default 10.
    pub cluster_mm: f32,
    /// Weight of the template node index (in mm of arc) in the junction
    /// clustering feature. Default 0.5: the same split slides along the
    /// bundle between sessions more than it moves across it.
    pub node_weight: f32,
    /// Minimum fraction of sessions in which a cluster must occur. Default 0.2.
    pub min_presence: f32,
    /// Reject assignments above this cost (mm-equivalent). Default 25.
    pub max_cost_mm: f32,
    /// Weight of a unit share difference, mm. Default 10.
    pub share_scale_mm: f32,
    /// Added to the cost of matching a template junction to a session leaf
    /// or a template leaf to a session junction, so same-type matches win
    /// when both fit. Default 10.
    pub type_penalty_mm: f32,
    /// Samples of the resampled a/b/n profiles. Default 20.
    pub n_samples: usize,
}

impl Default for MatchOptions {
    fn default() -> Self {
        Self {
            cluster_mm: 10.0,
            node_weight: 0.5,
            min_presence: 0.2,
            max_cost_mm: 25.0,
            share_scale_mm: 10.0,
            type_penalty_mm: 10.0,
            n_samples: 20,
        }
    }
}

// ---------------------------------------------------------------- session tree

#[derive(Clone, Debug)]
pub struct SItem {
    pub leaf: bool,
    pub side: String,
    /// Reeb edge ids of the chain (continuations through unary nodes).
    pub edge_ids: Vec<usize>,
    /// Reeb node id of the junction (None for a leaf).
    pub junction_node: Option<usize>,
    /// Branch node (template index) = the from-node of the first edge (where
    /// the item hangs from its parent).
    pub branch_node: usize,
    /// For a junction: the split vertex's template node (= branch_node for a leaf).
    pub split_node: usize,
    /// Position of the split vertex (junction) or of the from-node (leaf).
    pub node_position: P3,
    pub endpoint: P3,
    pub share: f32,
    /// Morse value where the item leaves its parent (distance sweep: mm from the centroid).
    pub level_mm: f32,
    pub children: Vec<usize>,
    pub parent: Option<usize>,
    pub arc_mm: Vec<f32>,
    pub a_s: Vec<f32>,
    pub b_s: Vec<f32>,
    pub n_s: Vec<f32>,
}

pub struct STree {
    pub items: Vec<SItem>,
    /// Children of the root, per side ("start", "end").
    pub roots: HashMap<String, Vec<usize>>,
}

fn finite(p: P3) -> bool {
    p.iter().all(|v| v.is_finite())
}

fn build_item(g: &ReebGraph, edge: usize, parent: Option<usize>, items: &mut Vec<SItem>) -> usize {
    let mut chain = vec![edge];
    let mut cur = edge;
    loop {
        let e = &g.edges[cur];
        if e.terminal {
            break;
        }
        let outs = g.edges_from(e.to);
        if outs.len() == 1 {
            cur = outs[0].id;
            chain.push(cur);
        } else {
            break;
        }
    }
    let last = &g.edges[cur];
    let first = &g.edges[edge];
    let mut arc = Vec::new();
    let (mut a, mut b, mut n) = (Vec::new(), Vec::new(), Vec::new());
    for &eid in &chain {
        let p = &g.edges[eid].profile;
        arc.extend_from_slice(&p.arc_mm);
        a.extend_from_slice(&p.a_s);
        b.extend_from_slice(&p.b_s);
        n.extend_from_slice(&p.n_s);
    }
    let idx = items.len();
    let is_leaf = last.terminal || g.edges_from(last.to).is_empty();
    let endpoint = if finite(last.endpoint_centroid) {
        last.endpoint_centroid
    } else {
        last.profile.centre.last().copied().unwrap_or([f32::NAN; 3])
    };
    items.push(SItem {
        leaf: is_leaf,
        side: first.side.clone(),
        edge_ids: chain.clone(),
        junction_node: if is_leaf { None } else { Some(last.to) },
        branch_node: first.body_node,
        split_node: if is_leaf {
            first.body_node
        } else {
            g.nodes[last.to].node
        },
        level_mm: first.level_from_mm,
        node_position: if is_leaf {
            g.nodes[first.from].position
        } else {
            g.nodes[last.to].position
        },
        endpoint,
        share: first.share,
        children: Vec::new(),
        parent,
        arc_mm: arc,
        a_s: a,
        b_s: b,
        n_s: n,
    });
    if !is_leaf {
        // Edges swallowed by a merge are side loops, not children.
        let kids: Vec<usize> = g
            .edges_from(last.to)
            .iter()
            .filter(|e| !(e.terminal && g.nodes[e.to].event == "merge"))
            .map(|e| e.id)
            .collect();
        let mut child_items = Vec::new();
        for k in kids {
            child_items.push(build_item(g, k, Some(idx), items));
        }
        if child_items.is_empty() {
            // Every child was a side loop: this item is a leaf after all.
            items[idx].leaf = true;
            items[idx].junction_node = None;
            items[idx].node_position = g.nodes[first.from].position;
            items[idx].split_node = g.nodes[first.from].node;
            return idx;
        }
        items[idx].children = child_items.clone();
        // Junction endpoint = share-weighted mean of the descendant leaves.
        let (mut s, mut acc) = (0.0f32, [0.0f32; 3]);
        let mut stack = child_items;
        while let Some(c) = stack.pop() {
            if items[c].leaf {
                if finite(items[c].endpoint) {
                    for (a, e) in acc.iter_mut().zip(items[c].endpoint.iter()) {
                        *a += items[c].share * e;
                    }
                    s += items[c].share;
                }
            } else {
                stack.extend(items[c].children.iter().copied());
            }
        }
        if s > 0.0 {
            items[idx].endpoint = [acc[0] / s, acc[1] / s, acc[2] / s];
        } else {
            items[idx].endpoint = items[idx].node_position;
        }
    }
    idx
}

pub fn session_tree(g: &ReebGraph) -> STree {
    let mut items = Vec::new();
    let mut roots: HashMap<String, Vec<usize>> = HashMap::new();
    if g.morse == MorseFunction::Distance {
        // The distance sweep's nesting (which tuft separated from the
        // envelope first) carries no anatomy: every tuft edge hangs from
        // the root of its side as a leaf.
        for e in g.edges.iter().filter(|e| is_tuft_edge(g, e)) {
            let it = build_item(g, e.id, None, &mut items);
            let c = collapse(
                &STree {
                    items: items.clone(),
                    roots: HashMap::new(),
                },
                it,
            );
            items[it] = c;
            roots.entry(e.side.clone()).or_default().push(it);
        }
        return STree { items, roots };
    }
    for root in g.nodes.iter().filter(|n| n.event == "root") {
        for e in g.edges_from(root.id) {
            if e.terminal && g.nodes[e.to].event == "merge" {
                continue;
            }
            let it = build_item(g, e.id, None, &mut items);
            roots.entry(e.side.clone()).or_default().push(it);
        }
    }
    STree { items, roots }
}

/// Collapse a sub-tree into one virtual leaf (share sum, endpoint mean).
fn collapse(tree: &STree, item: usize) -> SItem {
    let it = &tree.items[item];
    if it.leaf {
        return it.clone();
    }
    let mut out = it.clone();
    out.leaf = true;
    out.children.clear();
    out.junction_node = None;
    // Longest descendant leaf profile continues the chain for the profile.
    let mut best: Option<(f32, usize)> = None;
    let mut stack = it.children.clone();
    while let Some(c) = stack.pop() {
        let ci = &tree.items[c];
        if ci.leaf {
            if best.map(|(s, _)| ci.share > s).unwrap_or(true) {
                best = Some((ci.share, c));
            }
        } else {
            stack.extend(ci.children.iter().copied());
        }
    }
    if let Some((_, c)) = best {
        let ci = &tree.items[c];
        out.arc_mm.extend_from_slice(&ci.arc_mm);
        out.a_s.extend_from_slice(&ci.a_s);
        out.b_s.extend_from_slice(&ci.b_s);
        out.n_s.extend_from_slice(&ci.n_s);
        out.edge_ids.extend_from_slice(&ci.edge_ids);
    }
    out
}

// ---------------------------------------------------------------- clustering & assignment

/// Average-linkage clustering of points in R^d with a distance cut; returns
/// a cluster id per point.
pub fn average_linkage(points: &[Vec<f32>], cut: f32) -> Vec<usize> {
    let n = points.len();
    if n == 0 {
        return Vec::new();
    }
    let d = |i: usize, j: usize| -> f32 {
        points[i]
            .iter()
            .zip(&points[j])
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f32>()
            .sqrt()
    };
    let dm: Vec<Vec<f32>> = (0..n).map(|i| (0..n).map(|j| d(i, j)).collect()).collect();
    let mut clusters: Vec<Vec<usize>> = (0..n).map(|i| vec![i]).collect();
    loop {
        let m = clusters.len();
        if m < 2 {
            break;
        }
        let mut best: Option<(f32, usize, usize)> = None;
        for a in 0..m {
            for b in a + 1..m {
                let mut s = 0.0f32;
                for &i in &clusters[a] {
                    for &j in &clusters[b] {
                        s += dm[i][j];
                    }
                }
                let avg = s / (clusters[a].len() * clusters[b].len()) as f32;
                if best.map(|(v, _, _)| avg < v).unwrap_or(true) {
                    best = Some((avg, a, b));
                }
            }
        }
        let Some((v, a, b)) = best else { break };
        if v > cut {
            break;
        }
        let cb = clusters.remove(b);
        clusters[a].extend(cb);
    }
    let mut id = vec![0usize; n];
    for (c, members) in clusters.iter().enumerate() {
        for &i in members {
            id[i] = c;
        }
    }
    id
}

/// Hungarian assignment on a rectangular cost matrix (rows × cols). Returns
/// the column assigned to each row (None when unassigned).
pub fn hungarian(cost: &[Vec<f64>]) -> Vec<Option<usize>> {
    let r = cost.len();
    if r == 0 {
        return Vec::new();
    }
    let c = cost[0].len();
    let n = r.max(c);
    let big = 1e9;
    let a = |i: usize, j: usize| -> f64 {
        if i < r && j < c {
            cost[i][j]
        } else {
            big
        }
    };
    // Standard O(n³) Hungarian (potentials), 1-based internals.
    let mut u = vec![0.0f64; n + 1];
    let mut v = vec![0.0f64; n + 1];
    let mut p = vec![0usize; n + 1];
    let mut way = vec![0usize; n + 1];
    for i in 1..=n {
        p[0] = i;
        let mut j0 = 0usize;
        let mut minv = vec![f64::INFINITY; n + 1];
        let mut used = vec![false; n + 1];
        loop {
            used[j0] = true;
            let i0 = p[j0];
            let mut delta = f64::INFINITY;
            let mut j1 = 0usize;
            for j in 1..=n {
                if used[j] {
                    continue;
                }
                let cur = a(i0 - 1, j - 1) - u[i0] - v[j];
                if cur < minv[j] {
                    minv[j] = cur;
                    way[j] = j0;
                }
                if minv[j] < delta {
                    delta = minv[j];
                    j1 = j;
                }
            }
            for j in 0..=n {
                if used[j] {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
            if p[j0] == 0 {
                break;
            }
        }
        loop {
            let j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
            if j0 == 0 {
                break;
            }
        }
    }
    let mut out = vec![None; r];
    for j in 1..=n {
        let i = p[j];
        if i >= 1 && i <= r && j <= c && cost[i - 1][j - 1] < big / 2.0 {
            out[i - 1] = Some(j - 1);
        }
    }
    out
}

// ---------------------------------------------------------------- template

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TemplateJunction {
    pub id: usize,
    pub side: String,
    #[serde(deserialize_with = "nanf::p3")]
    pub position: P3,
    /// Mean template node index of the split.
    pub node: f32,
    pub presence: usize,
    /// Parent template junction (None = root).
    pub parent: Option<usize>,
    /// Share-weighted mean endpoint of the template leaves below.
    #[serde(deserialize_with = "nanf::p3")]
    pub endpoint: P3,
    pub share: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TemplateLeaf {
    pub id: usize,
    pub side: String,
    /// Parent template junction (None = hangs from the root).
    pub parent: Option<usize>,
    #[serde(deserialize_with = "nanf::p3")]
    pub endpoint: P3,
    pub node: f32,
    pub share: f32,
    pub presence: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Template {
    pub n_sessions: usize,
    pub node_mm: f32,
    pub mid_node: usize,
    #[serde(default)]
    pub morse: MorseFunction,
    pub options: MatchOptions,
    pub junctions: Vec<TemplateJunction>,
    pub leaves: Vec<TemplateLeaf>,
}

impl Template {
    fn child_junctions(&self, parent: Option<usize>, side: &str) -> Vec<usize> {
        self.junctions
            .iter()
            .filter(|j| j.parent == parent && j.side == side)
            .map(|j| j.id)
            .collect()
    }
    fn child_leaves(&self, parent: Option<usize>, side: &str) -> Vec<usize> {
        self.leaves
            .iter()
            .filter(|l| l.parent == parent && l.side == side)
            .map(|l| l.id)
            .collect()
    }
    fn descendant_leaves(&self, junction: usize) -> Vec<usize> {
        let side = self.junctions[junction].side.clone();
        let mut out = self.child_leaves(Some(junction), &side);
        for j in self.child_junctions(Some(junction), &side) {
            out.extend(self.descendant_leaves(j));
        }
        out
    }
}

fn mean_p3(ps: &[P3]) -> P3 {
    let ps: Vec<P3> = ps.iter().copied().filter(|p| finite(*p)).collect();
    if ps.is_empty() {
        return [f32::NAN; 3];
    }
    let mut s = [0.0f32; 3];
    for p in &ps {
        for d in 0..3 {
            s[d] += p[d];
        }
    }
    [
        s[0] / ps.len() as f32,
        s[1] / ps.len() as f32,
        s[2] / ps.len() as f32,
    ]
}

/// Build the consensus template from session trees.
pub fn build_template(
    trees: &[STree],
    node_mm: f32,
    mid_node: usize,
    opts: &MatchOptions,
    morse: MorseFunction,
) -> Template {
    let n_sessions = trees.len();
    let sides: &[&str] = if morse == MorseFunction::Distance {
        &["start", "end", "body"]
    } else {
        &["start", "end"]
    };
    let min_pres = ((opts.min_presence * n_sessions as f32).ceil() as usize).max(1);
    let closer =
        |a: f32, b: f32| -> bool { (a - mid_node as f32).abs() < (b - mid_node as f32).abs() };

    // 1. Cluster junctions per side; keep clusters present in enough sessions.
    let mut junctions: Vec<TemplateJunction> = Vec::new();
    // Template junction id per (session, item); updated as junctions are dropped.
    let mut tj_of: Vec<HashMap<usize, usize>> = vec![HashMap::new(); n_sessions];
    for &side in sides {
        let mut refs: Vec<(usize, usize)> = Vec::new();
        let mut feats: Vec<Vec<f32>> = Vec::new();
        for (s, t) in trees.iter().enumerate() {
            for (i, it) in t.items.iter().enumerate() {
                if !it.leaf && it.side == side && finite(it.node_position) {
                    refs.push((s, i));
                    let p = it.node_position;
                    feats.push(vec![
                        p[0],
                        p[1],
                        p[2],
                        it.split_node as f32 * node_mm * opts.node_weight,
                    ]);
                }
            }
        }
        let cl = average_linkage(&feats, opts.cluster_mm);
        let n_cl = cl.iter().copied().max().map(|m| m + 1).unwrap_or(0);
        let mut members: Vec<Vec<usize>> = vec![Vec::new(); n_cl];
        for (k, &c) in cl.iter().enumerate() {
            members[c].push(k);
        }
        let mut order: Vec<usize> = (0..n_cl).collect();
        order.sort_by_key(|&c| std::cmp::Reverse(members[c].len()));
        for c in order {
            let mut sessions: Vec<usize> = members[c].iter().map(|&k| refs[k].0).collect();
            sessions.sort_unstable();
            sessions.dedup();
            if sessions.len() < min_pres {
                continue;
            }
            let items: Vec<&SItem> = members[c]
                .iter()
                .map(|&k| &trees[refs[k].0].items[refs[k].1])
                .collect();
            let id = junctions.len();
            junctions.push(TemplateJunction {
                id,
                side: side.into(),
                position: mean_p3(&items.iter().map(|it| it.node_position).collect::<Vec<_>>()),
                node: items.iter().map(|it| it.split_node as f32).sum::<f32>() / items.len() as f32,
                presence: sessions.len(),
                parent: None,
                endpoint: [f32::NAN; 3],
                share: items.iter().map(|it| it.share).sum::<f32>() / items.len() as f32,
            });
            for &k in &members[c] {
                tj_of[refs[k].0].insert(refs[k].1, id);
            }
        }
    }

    // 2. Parents, leaves; drop junctions left without any template child and
    //    repeat, so their sub-trees collapse into the parent's leaves.
    let mut leaves: Vec<TemplateLeaf> = Vec::new();
    loop {
        // Parent = mode of the members' nearest template-junction ancestors
        // that lie closer to the midpoint.
        let n_j = junctions.len();
        let mut parent_of: Vec<Option<usize>> = vec![None; n_j];
        for (id, pj) in parent_of.iter_mut().enumerate() {
            let mut votes: HashMap<Option<usize>, usize> = HashMap::new();
            for (s, t) in trees.iter().enumerate() {
                for (i, _) in t.items.iter().enumerate() {
                    if tj_of[s].get(&i) != Some(&id) {
                        continue;
                    }
                    let mut anc = t.items[i].parent;
                    let mut found: Option<usize> = None;
                    while let Some(a) = anc {
                        if let Some(&tj) = tj_of[s].get(&a) {
                            if tj != id && closer(junctions[tj].node, junctions[id].node) {
                                found = Some(tj);
                                break;
                            }
                        }
                        anc = t.items[a].parent;
                    }
                    *votes.entry(found).or_insert(0) += 1;
                }
            }
            *pj = votes
                .into_iter()
                .max_by_key(|&(p, n)| (n, p.map(|x| usize::MAX - x)))
                .and_then(|(p, _)| p);
        }
        for (j, p) in parent_of.iter().enumerate() {
            junctions[j].parent = *p;
        }
        // Leaves under every template junction and under the root, per side.
        leaves.clear();
        for &side in sides {
            let parents: Vec<Option<usize>> = std::iter::once(None)
                .chain(
                    junctions
                        .iter()
                        .filter(|j| j.side == side)
                        .map(|j| Some(j.id)),
                )
                .collect();
            for parent in parents {
                let mut lrefs: Vec<(usize, SItem)> = Vec::new();
                for (s, t) in trees.iter().enumerate() {
                    let kids: Vec<usize> = match parent {
                        None => t.roots.get(side).cloned().unwrap_or_default(),
                        Some(pj) => (0..t.items.len())
                            .filter(|i| tj_of[s].get(i) == Some(&pj))
                            .flat_map(|i| t.items[i].children.clone())
                            .collect(),
                    };
                    for k in kids {
                        let it = &t.items[k];
                        // A session junction that stands for a template junction
                        // parented here is a junction child, not a leaf; one that
                        // stands for a template junction parented elsewhere, or
                        // for none, is collapsed into a leaf.
                        if !it.leaf {
                            if let Some(&tj) = tj_of[s].get(&k) {
                                if junctions[tj].parent == parent {
                                    continue;
                                }
                            }
                        }
                        let col = collapse(t, k);
                        if finite(col.endpoint) {
                            lrefs.push((s, col));
                        }
                    }
                }
                if lrefs.is_empty() {
                    continue;
                }
                let feats: Vec<Vec<f32>> =
                    lrefs.iter().map(|(_, it)| it.endpoint.to_vec()).collect();
                // Leaves hanging from the root are the unsplit side itself (one
                // per side and session when the midpoint holds one component):
                // they form one template leaf regardless of how far their
                // endpoint centroids wobble.
                let cut = if parent.is_none() && morse == MorseFunction::Node {
                    f32::INFINITY
                } else {
                    opts.cluster_mm
                };
                let cl = average_linkage(&feats, cut);
                let n_cl = cl.iter().copied().max().map(|m| m + 1).unwrap_or(0);
                let mut members: Vec<Vec<usize>> = vec![Vec::new(); n_cl];
                for (k, &c) in cl.iter().enumerate() {
                    members[c].push(k);
                }
                let mut order: Vec<usize> = (0..n_cl).collect();
                order.sort_by_key(|&c| std::cmp::Reverse(members[c].len()));
                for c in order {
                    let mut sessions: Vec<usize> = members[c].iter().map(|&k| lrefs[k].0).collect();
                    sessions.sort_unstable();
                    sessions.dedup();
                    if sessions.len() < min_pres {
                        continue;
                    }
                    let id = leaves.len();
                    leaves.push(TemplateLeaf {
                        id,
                        side: side.into(),
                        parent,
                        endpoint: mean_p3(
                            &members[c]
                                .iter()
                                .map(|&k| lrefs[k].1.endpoint)
                                .collect::<Vec<_>>(),
                        ),
                        node: members[c]
                            .iter()
                            .map(|&k| lrefs[k].1.branch_node as f32)
                            .sum::<f32>()
                            / members[c].len() as f32,
                        share: members[c].iter().map(|&k| lrefs[k].1.share).sum::<f32>()
                            / members[c].len() as f32,
                        presence: sessions.len(),
                    });
                }
            }
        }
        // Junctions without template children are dropped.
        let childless: Vec<usize> = (0..n_j)
            .filter(|&j| {
                !leaves.iter().any(|l| l.parent == Some(j))
                    && !junctions.iter().any(|k| k.parent == Some(j))
            })
            .collect();
        if childless.is_empty() {
            break;
        }
        let mut remap: Vec<Option<usize>> = vec![None; n_j];
        let mut kept: Vec<TemplateJunction> = Vec::new();
        for j in 0..n_j {
            if childless.contains(&j) {
                continue;
            }
            remap[j] = Some(kept.len());
            let mut tj = junctions[j].clone();
            tj.id = kept.len();
            kept.push(tj);
        }
        for tj in kept.iter_mut() {
            tj.parent = tj.parent.and_then(|p| remap[p]);
        }
        junctions = kept;
        for m in tj_of.iter_mut() {
            *m = m
                .iter()
                .filter_map(|(&i, &j)| remap[j].map(|n| (i, n)))
                .collect();
        }
    }

    // Junction endpoints from their descendant leaves.
    let mut t = Template {
        n_sessions,
        node_mm,
        mid_node,
        morse,
        options: opts.clone(),
        junctions,
        leaves,
    };
    for j in 0..t.junctions.len() {
        let ls = t.descendant_leaves(j);
        let (mut s, mut acc) = (0.0f32, [0.0f32; 3]);
        for l in ls {
            let lf = &t.leaves[l];
            if finite(lf.endpoint) {
                for (a, e) in acc.iter_mut().zip(lf.endpoint.iter()) {
                    *a += lf.share * e;
                }
                s += lf.share;
            }
        }
        t.junctions[j].endpoint = if s > 0.0 {
            [acc[0] / s, acc[1] / s, acc[2] / s]
        } else {
            t.junctions[j].position
        };
    }
    t
}

// ---------------------------------------------------------------- matching

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LeafMatch {
    pub template_leaf: usize,
    pub side: String,
    pub present: bool,
    pub share: f32,
    pub branch_node: Option<usize>,
    /// Distance sweep: mm from the centroid where the tuft separates.
    pub level_mm: Option<f32>,
    pub session_edge_ids: Vec<usize>,
    pub cost: Option<f32>,
    #[serde(deserialize_with = "nanf::opt_p3")]
    pub endpoint: Option<P3>,
    /// Smoothed a, b, n resampled to `n_samples` along the leaf (empty when absent).
    #[serde(deserialize_with = "nanf::vec")]
    pub a: Vec<f32>,
    #[serde(deserialize_with = "nanf::vec")]
    pub b: Vec<f32>,
    #[serde(deserialize_with = "nanf::vec")]
    pub n: Vec<f32>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct JunctionMatch {
    pub template_junction: usize,
    pub side: String,
    pub present: bool,
    pub node: Option<usize>,
    #[serde(deserialize_with = "nanf::opt_p3")]
    pub position: Option<P3>,
    pub session_node_id: Option<usize>,
    pub cost: Option<f32>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct UnmatchedItem {
    pub side: String,
    pub leaf: bool,
    pub share: f32,
    pub branch_node: usize,
    #[serde(deserialize_with = "nanf::p3")]
    pub endpoint: P3,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SessionMatch {
    pub file: String,
    pub subject: String,
    pub session: String,
    pub n_leaves: usize,
    pub n_junctions: usize,
    pub n_leaves_start: usize,
    pub n_leaves_end: usize,
    #[serde(default)]
    pub n_leaves_body: usize,
    pub junctions: Vec<JunctionMatch>,
    pub leaves: Vec<LeafMatch>,
    pub unmatched: Vec<UnmatchedItem>,
}

enum TChild {
    Junction(usize),
    Leaf(usize),
}

struct Matcher<'a> {
    t: &'a Template,
    tree: &'a STree,
    opts: &'a MatchOptions,
    leaves: Vec<LeafMatch>,
    junctions: Vec<JunctionMatch>,
    unmatched: Vec<UnmatchedItem>,
}

impl Matcher<'_> {
    fn cost(&self, node: f32, endpoint: P3, share: f32, it: &SItem) -> f64 {
        let dn = (node - it.branch_node as f32).abs() * self.t.node_mm;
        self.cost_dn(dn, endpoint, share, it)
    }

    fn cost_dn(&self, dn: f32, endpoint: P3, share: f32, it: &SItem) -> f64 {
        let de = if finite(endpoint) && finite(it.endpoint) {
            dist(endpoint, it.endpoint)
        } else {
            self.opts.max_cost_mm
        };
        let ds = (share - it.share).abs() * self.opts.share_scale_mm;
        (dn + de + ds) as f64
    }

    /// (base cost, cost with the cross-type penalty). The gate applies to
    /// the base cost, the assignment uses the penalised one.
    fn tcost(&self, c: &TChild, it: &SItem) -> (f64, f64) {
        let penalty = self.opts.type_penalty_mm as f64;
        match *c {
            TChild::Junction(j) => {
                let tj = &self.t.junctions[j];
                // A session junction is compared by its split vertex (node and
                // position, as in the clustering); a session leaf (the split
                // was not found) by where it hangs and where it ends.
                let dn = (tj.node - it.split_node as f32).abs() * self.t.node_mm;
                if it.leaf {
                    let base = self.cost_dn(dn, tj.endpoint, tj.share, it);
                    (base, base + penalty)
                } else {
                    let dp = if finite(tj.position) && finite(it.node_position) {
                        dist(tj.position, it.node_position)
                    } else {
                        self.opts.max_cost_mm
                    };
                    let ds = (tj.share - it.share).abs() * self.opts.share_scale_mm;
                    let base = (dn + dp + ds) as f64;
                    (base, base)
                }
            }
            TChild::Leaf(l) => {
                let tl = &self.t.leaves[l];
                let base = self.cost(tl.node, tl.endpoint, tl.share, it);
                (base, base + if it.leaf { 0.0 } else { penalty })
            }
        }
    }

    fn set_leaf(&mut self, l: usize, it: &SItem, cost: f64) {
        let k = self.opts.n_samples;
        let m = &mut self.leaves[l];
        m.present = true;
        m.share = it.share;
        m.branch_node = Some(it.branch_node);
        m.level_mm = if it.level_mm.is_finite() {
            Some(it.level_mm)
        } else {
            None
        };
        m.session_edge_ids = it.edge_ids.clone();
        m.cost = Some(cost as f32);
        m.endpoint = Some(it.endpoint);
        if it.arc_mm.len() >= 2 {
            m.a = resample_profile(&it.arc_mm, &it.a_s, k);
            m.b = resample_profile(&it.arc_mm, &it.b_s, k);
            m.n = resample_profile(&it.arc_mm, &it.n_s, k);
        }
    }

    fn set_junction(&mut self, j: usize, it: &SItem, cost: f64) {
        let m = &mut self.junctions[j];
        m.present = true;
        m.node = Some(it.split_node);
        m.position = Some(it.node_position);
        m.session_node_id = it.junction_node;
        m.cost = Some(cost as f32);
    }

    fn unmatched_item(&mut self, item: usize) {
        let it = &self.tree.items[item];
        let col = collapse(self.tree, item);
        self.unmatched.push(UnmatchedItem {
            side: it.side.clone(),
            leaf: it.leaf,
            share: it.share,
            branch_node: it.branch_node,
            endpoint: col.endpoint,
        });
    }

    /// Align template children (of `parent`, on `side`) with session items.
    fn align(&mut self, parent: Option<usize>, side: &str, items: &[usize]) {
        let mut tc: Vec<TChild> = self
            .t
            .child_junctions(parent, side)
            .into_iter()
            .map(TChild::Junction)
            .collect();
        tc.extend(
            self.t
                .child_leaves(parent, side)
                .into_iter()
                .map(TChild::Leaf),
        );
        if tc.is_empty() {
            for &i in items {
                self.unmatched_item(i);
            }
            return;
        }
        let both: Vec<Vec<(f64, f64)>> = tc
            .iter()
            .map(|c| {
                items
                    .iter()
                    .map(|&i| self.tcost(c, &self.tree.items[i]))
                    .collect()
            })
            .collect();
        let cost: Vec<Vec<f64>> = both
            .iter()
            .map(|r| r.iter().map(|x| x.0).collect())
            .collect();
        let penalised: Vec<Vec<f64>> = both
            .iter()
            .map(|r| r.iter().map(|x| x.1).collect())
            .collect();
        let assign = if items.is_empty() {
            vec![None; tc.len()]
        } else {
            hungarian(&penalised)
        };
        let mut used = vec![false; items.len()];
        for (ti, c) in tc.iter().enumerate() {
            let hit = assign[ti].filter(|&si| cost[ti][si] <= self.opts.max_cost_mm as f64);
            match (c, hit) {
                (TChild::Leaf(l), Some(si)) => {
                    used[si] = true;
                    let it = collapse(self.tree, items[si]);
                    self.set_leaf(*l, &it, cost[ti][si]);
                }
                (TChild::Junction(j), Some(si)) => {
                    used[si] = true;
                    let item = items[si];
                    let it = self.tree.items[item].clone();
                    if it.leaf {
                        // The session did not split here: hand the leaf to the
                        // best descendant template leaf.
                        let ls = self.t.descendant_leaves(*j);
                        let best = ls
                            .iter()
                            .map(|&l| {
                                let tl = &self.t.leaves[l];
                                (l, self.cost(tl.node, tl.endpoint, tl.share, &it))
                            })
                            .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
                        if let Some((l, c)) = best {
                            self.set_leaf(l, &it, c);
                        }
                    } else {
                        self.set_junction(*j, &it, cost[ti][si]);
                        let kids = it.children.clone();
                        self.align(Some(*j), side, &kids);
                    }
                }
                (_, None) => {}
            }
        }
        for (si, &i) in items.iter().enumerate() {
            if !used[si] {
                self.unmatched_item(i);
            }
        }
    }
}

/// Match one session's graph to the template.
pub fn match_session(
    t: &Template,
    g: &ReebGraph,
    file: &str,
    subject: &str,
    session: &str,
    opts: &MatchOptions,
) -> SessionMatch {
    let tree = session_tree(g);
    let mut m = Matcher {
        t,
        tree: &tree,
        opts,
        leaves: t
            .leaves
            .iter()
            .map(|l| LeafMatch {
                template_leaf: l.id,
                side: l.side.clone(),
                present: false,
                share: 0.0,
                branch_node: None,
                level_mm: None,
                session_edge_ids: Vec::new(),
                cost: None,
                endpoint: None,
                a: Vec::new(),
                b: Vec::new(),
                n: Vec::new(),
            })
            .collect(),
        junctions: t
            .junctions
            .iter()
            .map(|j| JunctionMatch {
                template_junction: j.id,
                side: j.side.clone(),
                present: false,
                node: None,
                position: None,
                session_node_id: None,
                cost: None,
            })
            .collect(),
        unmatched: Vec::new(),
    };
    for side in ["start", "end", "body"] {
        let items = tree.roots.get(side).cloned().unwrap_or_default();
        m.align(None, side, &items);
    }
    let n_leaves_start = tree
        .items
        .iter()
        .filter(|i| i.leaf && i.side == "start")
        .count();
    let n_leaves_end = tree
        .items
        .iter()
        .filter(|i| i.leaf && i.side == "end")
        .count();
    let n_leaves_body = tree
        .items
        .iter()
        .filter(|i| i.leaf && i.side == "body")
        .count();
    SessionMatch {
        file: file.into(),
        subject: subject.into(),
        session: session.into(),
        n_leaves: n_leaves_start + n_leaves_end + n_leaves_body,
        n_junctions: tree.items.iter().filter(|i| !i.leaf).count(),
        n_leaves_start,
        n_leaves_end,
        n_leaves_body,
        junctions: m.junctions,
        leaves: m.leaves,
        unmatched: m.unmatched,
    }
}

/// CSV rows: one per session per template leaf.
pub fn match_csv_header(n_samples: usize) -> String {
    let mut h =
        String::from("file,subject,session,side,template_leaf,present,share,branch_node,cost");
    for k in ["a", "b", "n"] {
        for i in 0..n_samples {
            h.push_str(&format!(",{k}_{i}"));
        }
    }
    h
}

pub fn match_csv_rows(m: &SessionMatch, n_samples: usize) -> Vec<String> {
    m.leaves
        .iter()
        .map(|l| {
            let mut row = format!(
                "{},{},{},{},{},{},{:.5},{},{}",
                m.file,
                m.subject,
                m.session,
                l.side,
                l.template_leaf,
                l.present as u8,
                l.share,
                l.branch_node.map(|v| v.to_string()).unwrap_or_default(),
                l.cost.map(|v| format!("{v:.3}")).unwrap_or_default()
            );
            for v in [&l.a, &l.b, &l.n] {
                for i in 0..n_samples {
                    match v.get(i) {
                        Some(x) if x.is_finite() => row.push_str(&format!(",{x:.4}")),
                        _ => row.push(','),
                    }
                }
            }
            row
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hungarian_picks_the_diagonal() {
        let c = vec![
            vec![1.0, 5.0, 9.0],
            vec![6.0, 2.0, 8.0],
            vec![7.0, 4.0, 3.0],
        ];
        assert_eq!(hungarian(&c), vec![Some(0), Some(1), Some(2)]);
        let r = vec![vec![1.0, 9.0], vec![9.0, 1.0], vec![5.0, 5.0]];
        let a = hungarian(&r);
        assert_eq!(a[0], Some(0));
        assert_eq!(a[1], Some(1));
        assert_eq!(a[2], None);
    }

    #[test]
    fn average_linkage_splits_far_groups() {
        let pts: Vec<Vec<f32>> = vec![vec![0.0], vec![1.0], vec![2.0], vec![30.0], vec![31.0]];
        let id = average_linkage(&pts, 5.0);
        assert_eq!(id[0], id[1]);
        assert_eq!(id[1], id[2]);
        assert_eq!(id[3], id[4]);
        assert_ne!(id[0], id[3]);
    }
}
