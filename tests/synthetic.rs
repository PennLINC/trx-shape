//! Synthetic-bundle tests: a cylinder of known radius, a fork with two tufts,
//! and grid / point-density stability of the volumetric estimator.

use trx_shape::centroid::{compute_centroid, CentroidOptions};
use trx_shape::geometry::{dist, resample_step, P3};
use trx_shape::io::Bundle;
use trx_shape::mesh::{build_bundle_mesh, MeshParams};
use trx_shape::profile::{profile_bundle, ProfileOptions};
use trx_shape::shape::{shape_measures, ShapeOptions};
use trx_shape::synthetic::{
    cylinder, cylinder_with_side_tuft, fork, sheet_two_modes, sheet_with_gap,
};
use trx_shape::tufts::{find_tufts, TuftOptions};

const PI: f32 = std::f32::consts::PI;

fn straight_centroid(length: f32, n: usize) -> trx_shape::Centroid {
    let nodes: Vec<P3> = (0..n)
        .map(|i| [length * i as f32 / (n - 1) as f32, 0.0, 0.0])
        .collect();
    trx_shape::Centroid::from_nodes(nodes)
}

#[test]
fn cylinder_profile_diameter_within_10_percent_and_spacing_independent() {
    let radius = 5.0f32;
    let length = 100.0f32;
    let truth = 2.0 * radius;
    let centroid = straight_centroid(length, 100);
    let mut diameters = Vec::new();
    for spacing in [0.25f32, 0.5, 1.0, 2.5] {
        let bundle = Bundle::from_streamlines(cylinder(radius, length, 4000, spacing, 7));
        let prof = profile_bundle(&bundle, &centroid, &ProfileOptions::default());
        // Interior nodes only (end nodes own half a slab).
        let d: Vec<f32> = prof[10..90].iter().map(|p| p.equiv_diameter_mm).collect();
        let med = {
            let mut s = d.clone();
            s.sort_by(|a, b| a.partial_cmp(b).unwrap());
            s[s.len() / 2]
        };
        eprintln!("spacing {spacing}: median equiv diameter {med:.2} (truth {truth})");
        assert!(
            (med - truth).abs() / truth < 0.10,
            "spacing {spacing}: diameter {med} not within 10% of {truth}"
        );
        // Hull diameter is also a sane estimate.
        let hull = prof[50].hull_diameter_mm;
        assert!((hull - truth).abs() / truth < 0.10, "hull diameter {hull}");
        diameters.push(med);
    }
    let (mn, mx) = diameters
        .iter()
        .fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), &d| {
            (a.min(d), b.max(d))
        });
    assert!(
        (mx - mn) / truth < 0.05,
        "diameter varies with point spacing: {diameters:?}"
    );
}

#[test]
fn fork_yields_two_tufts_with_branch_node_near_fork() {
    let radius = 3.0f32;
    let trunk = 60.0f32;
    let branch = 40.0f32;
    let angle = 50.0f32;
    let streamlines = fork(radius, trunk, branch, angle, 2000, 0.5, 11);
    let bundle = Bundle::from_streamlines(streamlines.clone());
    // Centroid from the bundle itself, oriented from the trunk start.
    let opts = CentroidOptions {
        n_nodes: 100,
        start_point: Some([0.0, 0.0, 0.0]),
        ..Default::default()
    };
    let centroid = compute_centroid(&bundle.streamlines, None, &opts).unwrap();
    // Expected branch node: the centroid node nearest the fork point.
    let fork_pt: P3 = [trunk, 0.0, 0.0];
    let expected = centroid
        .nodes
        .iter()
        .enumerate()
        .min_by(|a, b| {
            dist(*a.1, fork_pt)
                .partial_cmp(&dist(*b.1, fork_pt))
                .unwrap()
        })
        .map(|(i, _)| i)
        .unwrap();
    use trx_shape::tufts::TuftMethod::*;
    for method in [Grouping, Traclus, Density, Linkage, Reeb] {
        let topts = TuftOptions {
            method,
            branch_threshold_mm: 2.0,
            ..Default::default()
        };
        let report = find_tufts(&bundle, &centroid, &topts);
        eprintln!(
            "{method:?}: start tufts {} end tufts {} (expected branch node {expected}): {:?}",
            report.start.n_tufts,
            report.end.n_tufts,
            report
                .end
                .tufts
                .iter()
                .map(|t| (t.n_streamlines, t.branch_node, t.separates))
                .collect::<Vec<_>>()
        );
        eprintln!(
            "{method:?}: start tufts {:?} detail {}",
            report
                .start
                .tufts
                .iter()
                .map(|t| (t.n_streamlines, t.branch_node, t.separates))
                .collect::<Vec<_>>(),
            report
                .detail
                .as_ref()
                .map(|d| d.to_string())
                .unwrap_or_default()
        );
        assert_eq!(
            report.start.n_tufts, 1,
            "{method:?}: trunk end should be one tuft"
        );
        assert_eq!(
            report.end.n_tufts, 2,
            "{method:?}: forked end should be two tufts"
        );
        // ε-connectivity (grouping) and density reachability (traclus) split
        // the branches only once the gap between the two point clouds exceeds
        // ε = scale: that happens (scale + 2·radius) / (2 sin θ) mm past the
        // fork along a branch, i.e. that times cos θ along the straight
        // centroid. The peeling methods lag by their own 2 mm threshold.
        let node_mm = centroid.length_mm / (centroid.n_nodes() - 1) as f32;
        let lag_nodes = match method {
            Grouping | Traclus => {
                let a = angle.to_radians();
                ((topts.scale_mm + 2.0 * radius) / (2.0 * a.sin()) * a.cos() / node_mm).ceil()
                    as i64
            }
            _ => 0,
        };
        for t in &report.end.tufts {
            assert!(
                t.separates,
                "{method:?}: tuft should separate from the rest"
            );
            let off = t.branch_node as i64 - expected as i64;
            assert!(
                off >= -3 && off <= lag_nodes + 3,
                "{method:?}: branch node {} not within [-3, {}] of {expected}",
                t.branch_node,
                lag_nodes + 3
            );
            assert!((t.fraction - 0.5).abs() < 0.05);
        }
    }
    // The trunk tuft at the start end must not "branch" from a tiny complement.
    for method in [Grouping, Traclus, Density, Reeb] {
        let report = find_tufts(
            &bundle,
            &centroid,
            &TuftOptions {
                method,
                ..Default::default()
            },
        );
        assert!(!report.start.tufts[0].separates, "{method:?}");
    }
}

#[test]
fn cylinder_volume_stable_across_point_density_and_grid() {
    let radius = 5.0f32;
    let length = 60.0f32;
    let truth = PI * radius * radius * length;
    let mut volumes = Vec::new();
    for spacing in [0.25f32, 1.0, 3.0] {
        for voxel in [1.0f32, 0.5] {
            let streamlines = cylinder(radius, length, 3000, spacing, 3);
            // Same fixed-step resampling `shape` applies.
            let pts: Vec<P3> = streamlines
                .iter()
                .flat_map(|s| resample_step(s, 0.5))
                .collect();
            let params = MeshParams {
                voxel_size: voxel,
                ..Default::default()
            };
            let m = build_bundle_mesh(&pts, &params).expect("mesh");
            eprintln!(
                "spacing {spacing} voxel {voxel}: volume {:.0} (truth {truth:.0}, ratio {:.3}), area {:.0}, comps {}",
                m.volume_mm3,
                m.volume_mm3 / truth,
                m.surface_area_mm2,
                m.n_components_kept
            );
            assert_eq!(m.n_components_kept, 1);
            volumes.push(m.volume_mm3);
        }
    }
    let (mn, mx) = volumes
        .iter()
        .fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), &v| {
            (a.min(v), b.max(v))
        });
    assert!(
        (mx - mn) / mn < 0.05,
        "volume not stable within 5%: {volumes:?}"
    );
    // The blurred iso-surface sits outside a sharp edge by roughly
    // sigma * z(0.1) ≈ 1.3 mm, so the ratio is bounded but not 1.
    for v in &volumes {
        assert!(
            v / truth > 0.9 && v / truth < 1.8,
            "volume {v} vs truth {truth}"
        );
    }
}

#[test]
fn cylinder_shape_measures_are_sane() {
    let radius = 4.0f32;
    let length = 80.0f32;
    let bundle = Bundle::from_streamlines(cylinder(radius, length, 2000, 0.5, 5));
    let centroid = straight_centroid(length, 100);
    let r = shape_measures(&bundle, &centroid, &ShapeOptions::default());
    let m = &r.measures;
    assert!((m.mean_length_mm - length).abs() < 0.01);
    assert!((m.span_mm - length).abs() < 0.5);
    assert!((m.curl - 1.0).abs() < 0.01);
    assert!((m.elongation - length / m.diameter_mm).abs() < 1e-3);
    // Quarters of a uniform cylinder are equal within 5%.
    let q = m.quarter_volumes_mm3;
    let mean_q = q.iter().sum::<f32>() / 4.0;
    for v in q {
        assert!((v - mean_q).abs() / mean_q < 0.05, "quarters {q:?}");
    }
    assert!((m.trunk_volume_mm3 - (q[1] + q[2])).abs() < 1e-3);
    // End regions: raster area of a disc of radius 4 (~50 mm²) within 30%.
    for e in &m.end_regions {
        let disc = PI * radius * radius;
        assert!(
            (e.area_mm2 - disc).abs() / disc < 0.3,
            "end area {}",
            e.area_mm2
        );
        assert!(e.irregularity > 0.5 && e.irregularity < 3.0);
    }
    // Irregularity of a cylinder (no end caps in the ideal formula): near 1.
    assert!(
        m.irregularity > 0.8 && m.irregularity < 1.5,
        "irregularity {}",
        m.irregularity
    );
}

#[test]
fn centroid_orientation_follows_start_point() {
    let bundle = cylinder(2.0, 50.0, 200, 1.0, 9);
    let a = compute_centroid(
        &bundle,
        None,
        &CentroidOptions {
            start_point: Some([0.0, 0.0, 0.0]),
            ..Default::default()
        },
    )
    .unwrap();
    let b = compute_centroid(
        &bundle,
        None,
        &CentroidOptions {
            start_point: Some([50.0, 0.0, 0.0]),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(a.nodes[0][0] < 1.0 && b.nodes[0][0] > 49.0);
    assert!((a.length_mm - 50.0).abs() < 0.1);
}

#[test]
fn traclus_distance_sanity() {
    use trx_shape::traclus::{seg_distance, Seg};
    let a = Seg {
        s: [0.0, 0.0, 0.0],
        e: [10.0, 0.0, 0.0],
        streamline: 0,
        node_s: 0,
        node_e: 0,
    };
    let b = Seg {
        s: [0.0, 2.0, 0.0],
        e: [10.0, 2.0, 0.0],
        streamline: 1,
        node_s: 0,
        node_e: 0,
    };
    let c = Seg {
        s: [10.0, 2.0, 0.0],
        e: [0.0, 2.0, 0.0],
        streamline: 1,
        node_s: 0,
        node_e: 0,
    };
    let d = Seg {
        s: [20.0, 0.0, 0.0],
        e: [30.0, 0.0, 0.0],
        streamline: 2,
        node_s: 0,
        node_e: 0,
    };
    eprintln!(
        "parallel {} antiparallel {} collinear-gap {}",
        seg_distance(&a, &b),
        seg_distance(&a, &c),
        seg_distance(&a, &d)
    );
    assert!((seg_distance(&a, &b) - 2.0).abs() < 1e-4);
    assert!((seg_distance(&a, &d) - 10.0).abs() < 1e-4);
}

fn reeb_graph_of(
    streamlines: Vec<P3Vec>,
    centroid: &trx_shape::Centroid,
) -> trx_shape::reeb::ReebGraph {
    use trx_shape::assign::NodeAssigner;
    let resampled: Vec<Vec<P3>> = streamlines.iter().map(|s| resample_step(s, 0.5)).collect();
    let assigned = NodeAssigner::new(&centroid.nodes).assign_all(&resampled);
    trx_shape::reeb::build_reeb_graph(
        &resampled,
        &assigned,
        centroid,
        &trx_shape::reeb::ReebOptions::default(),
    )
}
type P3Vec = Vec<P3>;

fn describe(g: &trx_shape::reeb::ReebGraph) -> String {
    g.edges
        .iter()
        .map(|e| {
            format!(
                "e{} {}->{} {} {} nodes {}-{} share {:.2}{}",
                e.id,
                e.from,
                e.to,
                e.side,
                e.kind,
                e.node_from,
                e.node_to,
                e.share,
                if e.terminal { " leaf" } else { "" }
            )
        })
        .collect::<Vec<_>>()
        .join("; ")
}

#[test]
fn reeb_fork_gives_two_leaves_at_the_fork() {
    let streamlines = fork(3.0, 60.0, 40.0, 50.0, 2000, 0.5, 11);
    let opts = CentroidOptions {
        n_nodes: 100,
        start_point: Some([0.0, 0.0, 0.0]),
        ..Default::default()
    };
    let centroid = compute_centroid(&streamlines, None, &opts).unwrap();
    let fork_pt: P3 = [60.0, 0.0, 0.0];
    let expected = (0..centroid.n_nodes())
        .min_by(|&a, &b| {
            dist(centroid.nodes[a], fork_pt)
                .partial_cmp(&dist(centroid.nodes[b], fork_pt))
                .unwrap()
        })
        .unwrap();
    let g = reeb_graph_of(streamlines, &centroid);
    eprintln!("fork: {}", describe(&g));
    let end_leaves: Vec<_> = g.leaf_edges().filter(|e| e.side == "end").collect();
    let start_leaves: Vec<_> = g.leaf_edges().filter(|e| e.side == "start").collect();
    assert_eq!(
        end_leaves.len(),
        2,
        "forked end should have exactly 2 leaf edges"
    );
    assert_eq!(start_leaves.len(), 1, "trunk end should have 1 leaf edge");
    for e in &end_leaves {
        let split = &g.nodes[e.from];
        assert_eq!(split.event, "split");
        assert!(
            (split.node as i64 - expected as i64).abs() <= 3,
            "branch node {} vs fork {expected}",
            split.node
        );
        assert!((e.share - 0.5).abs() < 0.05, "share {}", e.share);
        let a: Vec<f32> = e
            .profile
            .a_s
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .collect();
        assert!(!a.is_empty(), "leaf edge has a profile");
        // A radius-3 disc at 10 % of its own peak: a between 2 and 5 mm.
        let med = {
            let mut s = a.clone();
            s.sort_by(|x, y| x.partial_cmp(y).unwrap());
            s[s.len() / 2]
        };
        assert!(med > 2.0 && med < 5.0, "median a {med}");
    }
}

#[test]
fn reeb_two_density_modes_without_gap_is_one_edge() {
    let streamlines = sheet_two_modes(20.0, 4.0, 100.0, 3000, 0.5, 21);
    let centroid = straight_centroid(100.0, 100);
    let g = reeb_graph_of(streamlines, &centroid);
    eprintln!("sheet: {}", describe(&g));
    assert_eq!(g.leaf_edges().filter(|e| e.side == "end").count(), 1);
    assert_eq!(g.leaf_edges().filter(|e| e.side == "start").count(), 1);
    assert!(
        g.nodes.iter().all(|n| n.event != "split"),
        "no split expected: {}",
        describe(&g)
    );
}

#[test]
fn reeb_three_mm_gap_is_two_edges() {
    let streamlines = sheet_with_gap(20.0, 4.0, 60.0, 40.0, 3.0, 6.0, 3000, 0.5, 23);
    let centroid = straight_centroid(100.0, 100);
    let g = reeb_graph_of(streamlines, &centroid);
    eprintln!("gap: {}", describe(&g));
    let end_leaves: Vec<_> = g.leaf_edges().filter(|e| e.side == "end").collect();
    assert_eq!(end_leaves.len(), 2, "{}", describe(&g));
    assert_eq!(g.leaf_edges().filter(|e| e.side == "start").count(), 1);
    for e in &end_leaves {
        let split = &g.nodes[e.from];
        assert_eq!(split.event, "split");
        // The gap reaches ε = 2 mm four mm into the 6 mm ramp.
        assert!(
            split.node >= 58 && split.node <= 68,
            "split at node {}",
            split.node
        );
        assert!((e.share - 0.5).abs() < 0.08, "share {}", e.share);
    }
}

#[test]
fn distance_sweep_finds_a_perpendicular_side_tuft_the_node_sweep_cannot() {
    use trx_shape::assign::NodeAssigner;
    use trx_shape::reeb::{build_reeb_graph, is_tuft_edge, MorseFunction, ReebOptions};
    // 10 % of the streamlines leave the body at x = 50 and run 20 mm into +y.
    let streamlines = cylinder_with_side_tuft(5.0, 100.0, 50.0, 20.0, 0.10, 3000, 0.5, 31);
    let centroid = straight_centroid(100.0, 100);
    let resampled: Vec<Vec<P3>> = streamlines.iter().map(|s| resample_step(s, 0.5)).collect();
    let assigned = NodeAssigner::new(&centroid.nodes).assign_all(&resampled);
    let node = build_reeb_graph(&resampled, &assigned, &centroid, &ReebOptions::default());
    let dist = build_reeb_graph(
        &resampled,
        &assigned,
        &centroid,
        &ReebOptions {
            morse: MorseFunction::Distance,
            ..Default::default()
        },
    );
    eprintln!("node sweep: {}", describe(&node));
    eprintln!("distance sweep: {}", describe(&dist));
    // The node sweep sees one unsplit edge per side: the exit is chained to
    // the body at its own node and spans too little arc to persist.
    assert_eq!(
        node.leaf_edges().filter(|e| is_tuft_edge(&node, e)).count(),
        2,
        "{}",
        describe(&node)
    );
    // The distance sweep finds exactly one body tuft, at the exit node, with
    // the right share and 20 mm of outward persistence.
    let body: Vec<_> = dist
        .edges
        .iter()
        .filter(|e| is_tuft_edge(&dist, e) && e.side == "body")
        .collect();
    assert_eq!(body.len(), 1, "{}", describe(&dist));
    let t = body[0];
    assert!(
        (t.body_node as i64 - 50).abs() <= 4,
        "exit node {}",
        t.body_node
    );
    assert!((t.share - 0.10).abs() < 0.02, "share {}", t.share);
    assert!(
        t.level_to_mm - t.level_from_mm >= 12.0,
        "persistence {} -> {}",
        t.level_from_mm,
        t.level_to_mm
    );
    assert!(
        dist.edges
            .iter()
            .filter(|e| is_tuft_edge(&dist, e) && e.side != "body")
            .count()
            <= 2
    );
}
