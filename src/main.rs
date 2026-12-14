//! trx-shape: bundle shape measures from TRX / TCK files.

use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::{anyhow, Context, Result};
use clap::{Args, Parser, Subcommand};

use trx_shape::centroid::{CentroidMethod, CentroidOptions};
use trx_shape::geometry::P3;
use trx_shape::io::{list_groups, load_bundle, write_trx, Bundle, Mask};
use trx_shape::mesh::MeshParams;
use trx_shape::profile::{profile_bundle, profile_csv_header, profile_csv_row, ProfileOptions};
use trx_shape::shape::{shape_measures, ShapeOptions};
use trx_shape::tufts::{find_tufts_with_assignments, tuft_segments, TuftMethod, TuftOptions};
use trx_shape::{compute_centroid, Centroid};

#[derive(Parser)]
#[command(
    name = "trx-shape",
    version,
    about = "Resolution-independent bundle shape measures"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// List the group names of a TRX file.
    Groups { trx: PathBuf },
    /// Compute an oriented, N-node centroid of a (template) bundle.
    Centroid(CentroidArgs),
    /// Per-node cross-section profile of a bundle along a centroid.
    Profile(ProfileArgs),
    /// Whole-bundle shape measures.
    Shape(ShapeArgs),
    /// Endpoint tufts and their branch nodes.
    Tufts(TuftArgs),
    /// Warp a TRX (e.g. a centroid) through an ITK/ANTs transform.
    Warp(WarpArgs),
    /// Build a group endpoint-tuft atlas from many bundles in one template space.
    TuftAtlas(TuftAtlasArgs),
    /// Shares of one bundle's streamlines across the atlas tufts.
    TuftShares(TuftSharesArgs),
    /// Bake a population template bundle from many sessions' bundles.
    Bake(BakeArgs),
    /// Match per-session `tufts --method reeb` graphs (one template space)
    /// to a consensus template graph.
    TuftsMatch(TuftsMatchArgs),
}

#[derive(Args)]
struct TuftsMatchArgs {
    /// Per-session JSON files written by `tufts --method reeb --out-json`.
    graphs: Vec<PathBuf>,
    /// Regexes that extract subject and session ids from a file name.
    #[arg(long, default_value = "sub-[A-Za-z0-9]+")]
    subject_regex: String,
    #[arg(long, default_value = "ses-[A-Za-z0-9]+")]
    session_regex: String,
    /// Reuse an existing template instead of building one.
    #[arg(long)]
    template: Option<PathBuf>,
    /// Average-linkage cut for junction and leaf clusters, mm.
    #[arg(long, default_value_t = 10.0)]
    cluster_mm: f32,
    /// Weight of the template node index (mm of arc) in the junction clustering.
    #[arg(long, default_value_t = 0.5)]
    node_weight: f32,
    /// Fraction of sessions a cluster must occur in to enter the template.
    #[arg(long, default_value_t = 0.2)]
    min_presence: f32,
    /// Reject matches above this cost (mm-equivalent).
    #[arg(long, default_value_t = 25.0)]
    max_cost: f32,
    /// Weight of a unit share difference in the matching cost, mm.
    #[arg(long, default_value_t = 10.0)]
    share_scale: f32,
    /// Cost penalty for matching a junction to a leaf (either way), mm.
    #[arg(long, default_value_t = 10.0)]
    type_penalty: f32,
    /// Samples of the a/b/n profiles per matched leaf.
    #[arg(long, default_value_t = 20)]
    n_samples: usize,
    #[arg(long)]
    out_template: Option<PathBuf>,
    /// Per-session match results (JSON array).
    #[arg(long)]
    out_json: Option<PathBuf>,
    /// One row per session per template leaf.
    #[arg(long)]
    out_csv: Option<PathBuf>,
}

#[derive(Args)]
struct BakeArgs {
    /// Bundles in the template space, one per session.
    bundles: Vec<PathBuf>,
    #[arg(long)]
    centroid: PathBuf,
    #[arg(long)]
    atlas: PathBuf,
    /// Regex that extracts the subject id from a file name.
    #[arg(long, default_value = "sub-[A-Za-z0-9]+")]
    subject_regex: String,
    #[arg(long, default_value_t = 0.02)]
    min_share: f32,
    #[arg(long, default_value_t = 0.5)]
    min_prevalence: f32,
    #[arg(long, default_value_t = 500)]
    n_streamlines: usize,
    #[arg(long)]
    out_trx: Option<PathBuf>,
    #[arg(long)]
    out_tck: Option<PathBuf>,
    #[arg(long)]
    out_json: Option<PathBuf>,
}

#[derive(Args)]
struct TuftAtlasArgs {
    /// Bundles in the template space (TRX or tck), one per session.
    bundles: Vec<PathBuf>,
    /// Template centroid (JSON or TRX) in the same space.
    #[arg(long)]
    centroid: PathBuf,
    #[arg(long, default_value_t = 5.0)]
    scale: f32,
    #[arg(long, default_value_t = 0.02)]
    min_fraction: f32,
    /// Endpoints drawn from each bundle (evenly) before pooling.
    #[arg(long, default_value_t = 2000)]
    per_bundle: usize,
    #[arg(long)]
    out: PathBuf,
}

#[derive(Args)]
struct TuftSharesArgs {
    bundle: PathBuf,
    #[arg(long)]
    group: Option<String>,
    #[arg(long)]
    centroid: PathBuf,
    #[arg(long)]
    atlas: PathBuf,
    #[arg(long, default_value_t = 4.0, hide = true)]
    branch_threshold: f32,
    #[arg(long)]
    out_json: Option<PathBuf>,
}

#[derive(Args)]
struct CentroidArgs {
    /// Template bundle (TRX or tck).
    bundle: PathBuf,
    /// Group name inside a multi-bundle TRX.
    #[arg(long)]
    group: Option<String>,
    /// Number of centroid nodes.
    #[arg(long, default_value_t = 100)]
    nodes: usize,
    /// mean (QuickBundles-style) or medoid.
    #[arg(long, default_value = "mean")]
    method: String,
    /// MDF outlier cut-off in mm (0 disables).
    #[arg(long, default_value_t = 20.0)]
    outlier_mdf: f32,
    /// Reference streamline TRX/tck (first streamline) that fixes orientation.
    #[arg(long)]
    reference: Option<PathBuf>,
    /// Orient so node 0 is nearest this world point, "x,y,z".
    #[arg(long)]
    start_point: Option<String>,
    /// NIfTI mask containing the start end.
    #[arg(long)]
    start_mask: Option<PathBuf>,
    /// NIfTI mask containing the far end.
    #[arg(long)]
    end_mask: Option<PathBuf>,
    /// Output TRX (one streamline).
    #[arg(long)]
    out_trx: Option<PathBuf>,
    /// Output JSON (nodes, arc lengths, tangents, provenance).
    #[arg(long)]
    out_json: Option<PathBuf>,
}

#[derive(Args)]
struct CommonArgs {
    /// Subject bundle (TRX or tck).
    bundle: PathBuf,
    /// Group name inside a multi-bundle TRX.
    #[arg(long)]
    group: Option<String>,
    /// Centroid (JSON from `centroid`, or a TRX whose first streamline is the
    /// centroid) already in the bundle's space. If omitted, a centroid is
    /// computed from the bundle itself (orientation then follows the first
    /// streamline unless --start-point is given).
    #[arg(long)]
    centroid: Option<PathBuf>,
    /// Number of nodes when the centroid is computed from the bundle.
    #[arg(long, default_value_t = 100)]
    nodes: usize,
    /// Orient a self-computed centroid so node 0 is nearest "x,y,z".
    #[arg(long)]
    start_point: Option<String>,
    /// Resampling step in mm before assignment / voxelization.
    #[arg(long, default_value_t = 0.5)]
    step: f32,
    /// Keep only every k-th streamline (for count-robustness checks).
    #[arg(long, default_value_t = 1)]
    subsample: usize,
}

#[derive(Args)]
struct ProfileArgs {
    #[command(flatten)]
    common: CommonArgs,
    /// Edge of the fixed 2-D raster cell, mm.
    #[arg(long, default_value_t = 1.0)]
    cell: f32,
    #[arg(long)]
    out_csv: Option<PathBuf>,
    #[arg(long)]
    out_json: Option<PathBuf>,
}

#[derive(Args)]
struct MeshArgs {
    /// Isotropic voxel size of the world-aligned density grid, mm.
    #[arg(long, default_value_t = 1.0)]
    voxel: f32,
    /// Gaussian sigma of the density field, in mm.
    #[arg(long, default_value_t = 1.0)]
    sigma: f32,
    /// Iso-level as a fraction of the robust (99th percentile) peak density.
    #[arg(long, default_value_t = 0.1)]
    threshold: f32,
    /// Drop closed mesh components smaller than this, mm³.
    #[arg(long, default_value_t = 10.0)]
    min_component: f32,
}

impl MeshArgs {
    fn params(&self) -> MeshParams {
        MeshParams {
            voxel_size: self.voxel,
            sigma_mm: self.sigma,
            threshold_fraction: self.threshold,
            min_component_volume: self.min_component,
        }
    }
}

#[derive(Args)]
struct ShapeArgs {
    #[command(flatten)]
    common: CommonArgs,
    #[command(flatten)]
    mesh: MeshArgs,
    /// Cell edge for the end-region raster, mm.
    #[arg(long, default_value_t = 1.0)]
    end_cell: f32,
    #[arg(long)]
    out_json: Option<PathBuf>,
    /// Also write the per-node profile CSV.
    #[arg(long)]
    out_profile_csv: Option<PathBuf>,
    /// Write the iso-surface as ASCII PLY for inspection.
    #[arg(long)]
    out_ply: Option<PathBuf>,
}

#[derive(Args)]
struct TuftArgs {
    #[command(flatten)]
    common: CommonArgs,
    /// Method: density (endpoint-density watershed + peeling, default),
    /// grouping (Reeb graph of ε-connected streamlines, Buchin 2013 /
    /// ReeBundle), traclus (partition-and-group segment clustering, Lee 2007)
    /// or linkage. See README "Tuft methods compared".
    #[arg(long, default_value = "density")]
    method: String,
    /// Spatial scale, mm: ε for grouping and traclus; single-linkage cut
    /// distance; twice the Gaussian sigma for density.
    #[arg(long, default_value_t = 5.0)]
    scale: f32,
    /// Minimum fraction of the bundle's streamlines for a group to count as
    /// a tuft (also MinLns for traclus and the significant-overlap size for
    /// grouping).
    #[arg(long, default_value_t = 0.02)]
    min_fraction: f32,
    /// density method only: fraction of peak endpoint density below which
    /// voxels are not cluster cores.
    #[arg(long, default_value_t = 0.05, hide = true)]
    density_threshold: f32,
    /// density method only: prominence merge threshold.
    #[arg(long, default_value_t = 0.2, hide = true)]
    min_prominence: f32,
    /// density/linkage methods only: separation (mm) that defines the branch node.
    #[arg(long, default_value_t = 4.0, hide = true)]
    branch_threshold: f32,
    /// reeb: Morse function: node (template node index, end tufts) or
    /// distance (distance from the centroid, side tufts along the body).
    #[arg(long, default_value = "node")]
    morse: trx_shape::reeb::MorseFunction,
    /// reeb --morse distance: shell width, mm.
    #[arg(long, default_value_t = 1.0, hide = true)]
    bin: f32,
    /// reeb --morse distance: fraction of nodes at each end that counts as an end.
    #[arg(long, default_value_t = 0.25, hide = true)]
    end_zone: f32,
    /// reeb: ε of the per-node connectivity, mm.
    #[arg(long, default_value_t = 2.0)]
    epsilon: f32,
    /// reeb: segment directions must agree within this angle (degrees) to link.
    #[arg(long, default_value_t = 30.0)]
    angle: f32,
    /// reeb: α-persistence along the centroid, mm.
    #[arg(long, default_value_t = 5.0)]
    alpha: f32,
    /// reeb: a leaf edge aligned within this angle (degrees) with an adjacent
    /// larger edge is absorbed.
    #[arg(long, default_value_t = 20.0)]
    theta_absorb: f32,
    /// reeb: only leaf edges below this share are absorption candidates.
    #[arg(long, default_value_t = 0.1)]
    absorb_max_share: f32,
    /// reeb: points linked per level (evenly subsampled).
    #[arg(long, default_value_t = 40000, hide = true)]
    max_points: usize,
    /// reeb: robust peak of the slice density taken per slice, edge or bundle.
    #[arg(long, default_value = "slice")]
    threshold_scope: trx_shape::reeb::ThresholdScope,
    /// reeb: write the Reeb graph as GraphML.
    #[arg(long)]
    out_graphml: Option<PathBuf>,
    #[arg(long)]
    out_json: Option<PathBuf>,
    /// Write a TRX of streamline *segments*: each streamline cut into its
    /// trunk piece (group "trunk") and tuft pieces beyond the branch node
    /// (groups start_tuft_<k>, end_tuft_<k>), plus the centroid (group
    /// "centroid"), for viewing in TRXViz.
    #[arg(long)]
    out_trx: Option<PathBuf>,
    /// Write a CSV with one row per streamline: index, start_tuft, end_tuft
    /// (-1 = not in a kept tuft).
    #[arg(long)]
    out_labels: Option<PathBuf>,
}

#[derive(Args)]
struct WarpArgs {
    input: PathBuf,
    output: PathBuf,
    /// ITK composite transform (.h5), .mat or .txt. To move points from
    /// space A to space B pass the file named from-B_to-A (pull semantics,
    /// same as antsApplyTransforms and `trxrs transform`).
    #[arg(long)]
    transform: PathBuf,
    /// Reference NIfTI whose grid becomes the output header (optional).
    #[arg(long)]
    reference: Option<PathBuf>,
}

fn parse_point(s: &str) -> Result<P3> {
    let v: Vec<f32> = s
        .split(',')
        .map(|x| x.trim().parse::<f32>())
        .collect::<std::result::Result<_, _>>()
        .with_context(|| format!("parsing point '{s}'"))?;
    if v.len() != 3 {
        return Err(anyhow!("point needs three comma-separated values"));
    }
    Ok([v[0], v[1], v[2]])
}

fn write_json<T: serde::Serialize>(path: Option<&Path>, value: &T) -> Result<()> {
    let s = serde_json::to_string_pretty(value)?;
    match path {
        Some(p) => std::fs::write(p, s).with_context(|| format!("writing {}", p.display()))?,
        None => println!("{s}"),
    }
    Ok(())
}

/// Load a centroid from JSON (our own format) or from a TRX/tck (first streamline).
fn load_centroid(path: &Path) -> Result<Centroid> {
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
    if name.ends_with(".json") {
        let s =
            std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        let c: Centroid =
            serde_json::from_str(&s).with_context(|| format!("parsing {}", path.display()))?;
        Ok(c)
    } else {
        let b = load_bundle(path, None)?;
        let first = b
            .streamlines
            .first()
            .ok_or_else(|| anyhow!("{} holds no streamlines", path.display()))?;
        let mut c = Centroid::from_nodes(first.clone());
        c.orientation = "as-given".into();
        Ok(c)
    }
}

fn load_common(common: &CommonArgs) -> Result<Bundle> {
    let mut b = load_bundle(&common.bundle, common.group.as_deref())?;
    if common.subsample > 1 {
        let k = common.subsample;
        b.streamlines = b
            .streamlines
            .into_iter()
            .enumerate()
            .filter(|(i, _)| i % k == 0)
            .map(|(_, s)| s)
            .collect();
        b.source = format!("{}[::{}]", b.source, k);
    }
    Ok(b)
}

fn resolve_centroid(common: &CommonArgs, bundle: &Bundle) -> Result<Centroid> {
    match &common.centroid {
        Some(p) => load_centroid(p),
        None => {
            eprintln!("no --centroid given: computing one from the bundle itself");
            let opts = CentroidOptions {
                n_nodes: common.nodes,
                start_point: common.start_point.as_deref().map(parse_point).transpose()?,
                ..Default::default()
            };
            compute_centroid(&bundle.streamlines, None, &opts)
                .ok_or_else(|| anyhow!("bundle is empty"))
        }
    }
}

fn write_ply(path: &Path, mesh: &trx_shape::mesh::TriMesh) -> Result<()> {
    let mut f = File::create(path)?;
    writeln!(
        f,
        "ply\nformat ascii 1.0\nelement vertex {}",
        mesh.vertices.len()
    )?;
    writeln!(f, "property float x\nproperty float y\nproperty float z")?;
    writeln!(
        f,
        "element face {}\nproperty list uchar int vertex_indices\nend_header",
        mesh.n_triangles()
    )?;
    for v in &mesh.vertices {
        writeln!(f, "{} {} {}", v[0], v[1], v[2])?;
    }
    for t in mesh.indices.chunks_exact(3) {
        writeln!(f, "3 {} {} {}", t[0], t[1], t[2])?;
    }
    Ok(())
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Groups { trx } => {
            for g in list_groups(&trx)? {
                println!("{g}");
            }
        }
        Cmd::Centroid(a) => {
            let t0 = std::time::Instant::now();
            let bundle = load_bundle(&a.bundle, a.group.as_deref())?;
            eprintln!(
                "loaded {} streamlines ({} points) in {:.2?}",
                bundle.n_streamlines(),
                bundle.n_points(),
                t0.elapsed()
            );
            let reference: Option<Vec<P3>> = match &a.reference {
                Some(p) => Some(
                    load_bundle(p, None)?
                        .streamlines
                        .into_iter()
                        .next()
                        .ok_or_else(|| anyhow!("reference holds no streamlines"))?,
                ),
                None => None,
            };
            let method = match a.method.as_str() {
                "mean" => CentroidMethod::Mean,
                "medoid" => CentroidMethod::Medoid,
                m => return Err(anyhow!("unknown --method {m}")),
            };
            let opts = CentroidOptions {
                n_nodes: a.nodes,
                method,
                outlier_mdf_mm: if a.outlier_mdf > 0.0 {
                    Some(a.outlier_mdf)
                } else {
                    None
                },
                start_point: a.start_point.as_deref().map(parse_point).transpose()?,
                start_mask: a.start_mask.as_deref().map(Mask::load).transpose()?,
                end_mask: a.end_mask.as_deref().map(Mask::load).transpose()?,
            };
            let c = compute_centroid(&bundle.streamlines, reference.as_deref(), &opts)
                .ok_or_else(|| anyhow!("bundle is empty"))?;
            eprintln!(
                "centroid: {} nodes, length {:.1} mm, used {}/{} streamlines, mean MDF {:.2} mm, orientation {}",
                c.n_nodes(),
                c.length_mm,
                c.n_used_streamlines,
                c.n_input_streamlines,
                c.mean_mdf_mm,
                c.orientation
            );
            if let Some(p) = &a.out_trx {
                write_trx(p, std::slice::from_ref(&c.nodes), &bundle.header)?;
            }
            write_json(a.out_json.as_deref(), &c)?;
        }
        Cmd::Profile(a) => {
            let bundle = load_common(&a.common)?;
            let c = resolve_centroid(&a.common, &bundle)?;
            let prof = profile_bundle(
                &bundle,
                &c,
                &ProfileOptions {
                    step_mm: a.common.step,
                    cell_mm: a.cell,
                },
            );
            if let Some(p) = &a.out_csv {
                let mut f = File::create(p)?;
                writeln!(f, "{}", profile_csv_header())?;
                for r in &prof {
                    writeln!(f, "{}", profile_csv_row(r))?;
                }
            }
            if a.out_json.is_some() || a.out_csv.is_none() {
                write_json(a.out_json.as_deref(), &prof)?;
            }
        }
        Cmd::Shape(a) => {
            let t0 = std::time::Instant::now();
            let bundle = load_common(&a.common)?;
            let c = resolve_centroid(&a.common, &bundle)?;
            let opts = ShapeOptions {
                step_mm: a.common.step,
                mesh: a.mesh.params(),
                end_cell_mm: a.end_cell,
                profile_cell_mm: 1.0,
            };
            let r = shape_measures(&bundle, &c, &opts);
            eprintln!(
                "shape: {} streamlines in {:.2?}",
                bundle.n_streamlines(),
                t0.elapsed()
            );
            if let Some(p) = &a.out_profile_csv {
                let mut f = File::create(p)?;
                writeln!(f, "{}", profile_csv_header())?;
                for row in &r.profile {
                    writeln!(f, "{}", profile_csv_row(row))?;
                }
            }
            if let (Some(p), Some(m)) = (&a.out_ply, &r.mesh) {
                write_ply(p, &m.mesh)?;
            }
            write_json(a.out_json.as_deref(), &r.measures)?;
        }
        Cmd::Tufts(a) => {
            let bundle = load_common(&a.common)?;
            let c = resolve_centroid(&a.common, &bundle)?;
            let (r, resampled, assigned) = find_tufts_with_assignments(
                &bundle,
                &c,
                &TuftOptions {
                    step_mm: a.common.step,
                    method: match a.method.as_str() {
                        "density" => TuftMethod::Density,
                        "linkage" => TuftMethod::Linkage,
                        "grouping" => TuftMethod::Grouping,
                        "traclus" => TuftMethod::Traclus,
                        "reeb" => TuftMethod::Reeb,
                        m => return Err(anyhow!("unknown --method {m}")),
                    },
                    scale_mm: a.scale,
                    density_threshold: a.density_threshold,
                    min_prominence: a.min_prominence,
                    min_fraction: a.min_fraction,
                    branch_threshold_mm: a.branch_threshold,
                    reeb: trx_shape::reeb::ReebOptions {
                        morse: a.morse,
                        bin_mm: a.bin,
                        end_zone: a.end_zone,
                        epsilon_mm: a.epsilon,
                        angle_deg: a.angle,
                        alpha_mm: a.alpha,
                        min_fraction: a.min_fraction,
                        theta_absorb_deg: a.theta_absorb,
                        absorb_max_share: a.absorb_max_share,
                        max_points: a.max_points,
                        threshold_scope: a.threshold_scope,
                        ..Default::default()
                    },
                },
            );
            if let Some(p) = &a.out_graphml {
                let g: trx_shape::reeb::ReebGraph = match &r.detail {
                    Some(d) if r.method == TuftMethod::Reeb => serde_json::from_value(d.clone())?,
                    _ => return Err(anyhow!("--out-graphml needs --method reeb")),
                };
                trx_shape::reeb::write_graphml(&g, p)?;
            }
            if a.out_labels.is_some() || a.out_trx.is_some() {
                let n = bundle.n_streamlines();
                let mut start_lbl = vec![-1i64; n];
                let mut end_lbl = vec![-1i64; n];
                for t in &r.start.tufts {
                    for &i in &t.members {
                        start_lbl[i] = t.cluster as i64;
                    }
                }
                for t in &r.end.tufts {
                    for &i in &t.members {
                        end_lbl[i] = t.cluster as i64;
                    }
                }
                if let Some(p) = &a.out_labels {
                    let mut f = File::create(p)?;
                    writeln!(f, "streamline,start_tuft,end_tuft")?;
                    for i in 0..n {
                        writeln!(f, "{},{},{}", i, start_lbl[i], end_lbl[i])?;
                    }
                }
                if let Some(p) = &a.out_trx {
                    let segments = tuft_segments(&resampled, &assigned, &r);
                    let mut t = trx_rs::Tractogram::with_header(bundle.header.clone());
                    let mut groups: std::collections::BTreeMap<String, Vec<u32>> =
                        Default::default();
                    for (si, seg) in segments.iter().enumerate() {
                        t.push_streamline(&seg.points).map_err(|e| anyhow!("{e}"))?;
                        groups.entry(seg.group.clone()).or_default().push(si as u32);
                    }
                    t.push_streamline(&c.nodes).map_err(|e| anyhow!("{e}"))?;
                    groups.insert("centroid".into(), vec![segments.len() as u32]);
                    for (g, members) in groups {
                        t.insert_group(g, members);
                    }
                    let trx = t
                        .to_trx(trx_rs::DType::Float32)
                        .map_err(|e| anyhow!("materializing TRX: {e}"))?;
                    trx.save(p)
                        .map_err(|e| anyhow!("saving {}: {e}", p.display()))?;
                }
            }
            write_json(a.out_json.as_deref(), &r)?;
        }
        Cmd::TuftAtlas(a) => {
            let c = load_centroid(&a.centroid)?;
            let mut bundles = Vec::new();
            for p in &a.bundles {
                bundles.push(load_bundle(p, None)?.streamlines);
            }
            let atlas =
                trx_shape::atlas::build_atlas(&bundles, &c, a.scale, a.min_fraction, a.per_bundle);
            eprintln!(
                "atlas from {} bundles: start {} tufts, end {} tufts",
                atlas.n_bundles,
                atlas.start.tufts.len(),
                atlas.end.tufts.len()
            );
            write_json(Some(&a.out), &atlas)?;
        }
        Cmd::TuftShares(a) => {
            let bundle = load_bundle(&a.bundle, a.group.as_deref())?;
            let c = load_centroid(&a.centroid)?;
            let s = std::fs::read_to_string(&a.atlas)
                .with_context(|| format!("reading {}", a.atlas.display()))?;
            let atlas: trx_shape::atlas::TuftAtlas = serde_json::from_str(&s)?;
            let r =
                trx_shape::atlas::atlas_shares(&bundle.streamlines, &c, &atlas, a.branch_threshold);
            write_json(a.out_json.as_deref(), &r)?;
        }
        Cmd::Bake(a) => {
            let c = load_centroid(&a.centroid)?;
            let s = std::fs::read_to_string(&a.atlas)
                .with_context(|| format!("reading {}", a.atlas.display()))?;
            let atlas: trx_shape::atlas::TuftAtlas = serde_json::from_str(&s)?;
            let re = regex_lite::Regex::new(&a.subject_regex)
                .map_err(|e| anyhow!("bad --subject-regex: {e}"))?;
            let mut bundles = Vec::new();
            let mut subjects = Vec::new();
            let mut header = None;
            for p in &a.bundles {
                let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
                let sub = re
                    .find(name)
                    .map(|m| m.as_str().to_string())
                    .unwrap_or_else(|| name.to_string());
                let b = load_bundle(p, None)?;
                if header.is_none() {
                    header = Some(b.header.clone());
                }
                bundles.push(b.streamlines);
                subjects.push(sub);
            }
            let opts = trx_shape::bake::BakeOptions {
                min_share: a.min_share,
                min_prevalence: a.min_prevalence,
                n_streamlines: a.n_streamlines,
                ..Default::default()
            };
            let r = trx_shape::bake::bake(&bundles, &subjects, &c, &atlas, &opts);
            eprintln!(
                "baked {} streamlines from {} files / {} subjects; {} of {} pairs kept",
                r.manifest.n_streamlines_selected,
                r.manifest.n_files,
                r.manifest.n_subjects,
                r.manifest.pairs.iter().filter(|p| p.kept).count(),
                r.manifest.pairs.len()
            );
            let header = header.unwrap_or_else(Bundle::identity_header);
            if a.out_trx.is_some() || a.out_tck.is_some() {
                let mut t = trx_rs::Tractogram::with_header(header.clone());
                let mut groups: std::collections::BTreeMap<String, Vec<u32>> = Default::default();
                for (i, (g, s)) in r.streamlines.iter().enumerate() {
                    t.push_streamline(s).map_err(|e| anyhow!("{e}"))?;
                    groups.entry(g.clone()).or_default().push(i as u32);
                }
                for (g, m) in groups {
                    t.insert_group(g, m);
                }
                if let Some(p) = &a.out_trx {
                    t.to_trx(trx_rs::DType::Float32)
                        .map_err(|e| anyhow!("{e}"))?
                        .save(p)
                        .map_err(|e| anyhow!("saving {}: {e}", p.display()))?;
                }
                if let Some(p) = &a.out_tck {
                    trx_rs::formats::tck::write_tck(p, &t)
                        .map_err(|e| anyhow!("writing tck {}: {e}", p.display()))?;
                }
            }
            write_json(a.out_json.as_deref(), &r.manifest)?;
        }
        Cmd::TuftsMatch(a) => {
            use trx_shape::reeb_match::{
                build_template, match_csv_header, match_csv_rows, match_session, session_tree,
                MatchOptions, Template,
            };
            let sub_re = regex_lite::Regex::new(&a.subject_regex)
                .map_err(|e| anyhow!("bad --subject-regex: {e}"))?;
            let ses_re = regex_lite::Regex::new(&a.session_regex)
                .map_err(|e| anyhow!("bad --session-regex: {e}"))?;
            let opts = MatchOptions {
                cluster_mm: a.cluster_mm,
                node_weight: a.node_weight,
                min_presence: a.min_presence,
                max_cost_mm: a.max_cost,
                share_scale_mm: a.share_scale,
                type_penalty_mm: a.type_penalty,
                n_samples: a.n_samples,
            };
            let mut graphs: Vec<(String, String, String, trx_shape::reeb::ReebGraph)> = Vec::new();
            for p in &a.graphs {
                let s = std::fs::read_to_string(p)
                    .with_context(|| format!("reading {}", p.display()))?;
                let v: serde_json::Value = serde_json::from_str(&s)?;
                // Accept either the raw graph or a tufts report carrying it in `detail`.
                let g: trx_shape::reeb::ReebGraph = match v.get("detail") {
                    Some(d) if v.get("method").and_then(|m| m.as_str()) == Some("reeb") => {
                        serde_json::from_value(d.clone())?
                    }
                    _ => serde_json::from_value(v)?,
                };
                let name = p
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("")
                    .to_string();
                let sub = sub_re
                    .find(&name)
                    .map(|m| m.as_str().to_string())
                    .unwrap_or_else(|| name.clone());
                let ses = ses_re
                    .find(&name)
                    .map(|m| m.as_str().to_string())
                    .unwrap_or_default();
                graphs.push((name, sub, ses, g));
            }
            if graphs.is_empty() {
                return Err(anyhow!("no graphs given"));
            }
            let template: Template = match &a.template {
                Some(p) => {
                    let s = std::fs::read_to_string(p)
                        .with_context(|| format!("reading {}", p.display()))?;
                    serde_json::from_str(&s)?
                }
                None => {
                    let trees: Vec<_> = graphs.iter().map(|g| session_tree(&g.3)).collect();
                    let t = build_template(
                        &trees,
                        graphs[0].3.node_mm,
                        graphs[0].3.mid_node,
                        &opts,
                        graphs[0].3.morse,
                    );
                    eprintln!(
                        "template from {} sessions: {} junctions, {} leaves",
                        trees.len(),
                        t.junctions.len(),
                        t.leaves.len()
                    );
                    t
                }
            };
            let results: Vec<_> = graphs
                .iter()
                .map(|(name, sub, ses, g)| match_session(&template, g, name, sub, ses, &opts))
                .collect();
            if let Some(p) = &a.out_template {
                write_json(Some(p), &template)?;
            }
            if let Some(p) = &a.out_csv {
                let mut f = File::create(p)?;
                writeln!(f, "{}", match_csv_header(opts.n_samples))?;
                for r in &results {
                    for row in match_csv_rows(r, opts.n_samples) {
                        writeln!(f, "{row}")?;
                    }
                }
            }
            write_json(a.out_json.as_deref(), &results)?;
        }
        Cmd::Warp(a) => {
            let chain = itk_transforms_rs::read_itk(&a.transform)
                .map_err(|e| anyhow!("reading transform {}: {e}", a.transform.display()))?;
            let bundle = load_bundle(&a.input, None)?;
            let mut t = trx_rs::Tractogram::with_header(bundle.header.clone());
            for s in &bundle.streamlines {
                t.push_streamline(s).map_err(|e| anyhow!("{e}"))?;
            }
            trx_rs::apply_transform_in_place(&mut t, &chain);
            if let Some(r) = &a.reference {
                let h = trx_rs::header_from_reference(r).map_err(|e| anyhow!("{e}"))?;
                t.set_spatial_metadata(h.voxel_to_rasmm, h.dimensions);
            }
            let out: Vec<Vec<P3>> = t.streamlines().map(|s| s.to_vec()).collect();
            write_trx(&a.output, &out, t.header())?;
            eprintln!("warped {} streamlines -> {}", out.len(), a.output.display());
        }
    }
    Ok(())
}
