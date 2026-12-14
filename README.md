# trx-shape

Resolution-independent bundle shape measures from TRX / TCK tractograms.

`trx-shape` implements the bundle shape descriptors of Yeh (2020), *Shape
analysis of the human association, commissural and projection pathways and
their relationship to mental disorders*, NeuroImage 223:117329, from the
paper's definitions. Its estimators do **not** depend on the acquisition
voxel size or on the number of streamlines, and its along-bundle
parametrization takes its orientation from a template centroid. It also
adds a per-node cross-section profile and endpoint "tuft" detectors for
longitudinal questions (trunk thickness along the bundle over age, number of
distinct terminations, emergence of new ones).

Nothing in this crate is derived from DSI Studio source code, and its
numbers differ from DSI Studio's `shape analysis` output **by design**; see
[Differences from DSI Studio and scilpy](#differences-from-dsi-studio-and-scilpy).

License: BSD-2-Clause. The marching-cubes pipeline (`src/mesh.rs`) is ported
from TRXViz `trxviz-core/src/data/bundle_mesh.rs` (same author, BSD-2-Clause).
Two conventions (per-streamline span, end-region radius = 1.5 × mean endpoint
distance) follow scilpy's MIT-licensed `scil_bundle_shape_measures`, to stay
comparable with it.

## Build

```bash
cargo build --release
cargo test --release
```

Dependencies: `trx-rs` (TRX and `.tck`/`.tck.gz` reading, ITK transform
application), `itk-transforms-rs` (ANTs `.h5` / `.mat` / `.txt` transforms),
`kiddo` (kd-tree), `mcubes` + `lin_alg` (marching cubes), `nifti` (ROI masks),
`rayon`, `clap`, `serde`.

## Workflow

```bash
# 1. Template centroid, 100 nodes, oriented (node 0 = frontal end here)
trx-shape centroid reference_bundles.trx --group Association_ArcuateFasciculusL \
    --start-point=-45,20,20 --out-trx afL_centroid_mni.trx --out-json afL_centroid_mni.json

# 2. Warp it into the subject's native space. Pull semantics: to move points
#    from MNI to ACPC pass the *from-ACPC_to-MNI* file (same rule as
#    antsApplyTransforms and `trxrs transform`).
trx-shape warp afL_centroid_mni.trx afL_centroid_acpc.trx --transform xfm/from-ACPC_to-MNI.h5

# 3. Measures in native millimetres
trx-shape profile sub-01_arcuate_L.trx --centroid afL_centroid_acpc.trx --out-csv profile.csv
trx-shape shape   sub-01_arcuate_L.trx --centroid afL_centroid_acpc.trx --out-json shape.json
trx-shape tufts   sub-01_arcuate_L.trx --centroid afL_centroid_acpc.trx --out-json tufts.json
```

`--centroid` accepts the JSON written by `centroid` or any TRX/tck whose
first streamline is the centroid. Without `--centroid`, `profile`, `shape` and
`tufts` compute a centroid from the bundle itself (orientation then follows
the first streamline, or `--start-point`). Inputs may be `.trx` (optionally
`--group NAME` of a multi-bundle file), `.tck` or `.tck.gz`.
`--subsample k` keeps every k-th streamline, for count-robustness checks.

## Measures

All lengths are in mm, areas in mm², volumes in mm³, in the coordinate frame
of the input file. Every estimator that touches a grid uses a **fixed,
world-aligned, isotropic grid** whose samples sit at integer multiples of the
grid spacing, so the grid never moves with the bundle's bounding box and
never depends on the acquisition matrix.

### Preprocessing (shared)

- Streamlines are resampled to a fixed step (`--step`, default **0.5 mm**)
  before any point is counted, so the input point spacing does not matter.
- Every resampled point is assigned to its nearest centroid node (kd-tree).
  Node index runs 0 … N−1 along the centroid; quarters are nodes
  `[0,N/4)`, `[N/4,N/2)`, `[N/2,3N/4)`, `[3N/4,N)`; the trunk is the middle
  half. The ordering is fixed by the centroid's orientation, not by the
  subject's data.
- A streamline's two endpoints are split into the *start* (node-0) end and
  the *end* end by comparing the node indices of its first and last point.

### `centroid`

Streamlines are resampled to `--nodes` points (default 100), flipped to
minimise the minimum-average-direct-flip (MDF) distance to a reference
(`--reference` streamline, or the first streamline, then the running mean,
3 iterations), and streamlines with MDF > `--outlier-mdf` (default 20 mm)
to the provisional mean are dropped. `--method mean` (default) takes the
per-node mean and re-parametrizes it to equal arc-length spacing
(QuickBundles single-cluster centroid); `--method medoid` returns the
streamline with the smallest summed MDF to the others. Orientation can then
be fixed absolutely with `--start-point x,y,z` (node 0 nearest this point)
or `--start-mask`/`--end-mask` NIfTI ROIs. The JSON records nodes, cumulative
arc length, unit tangents, how many streamlines were used, mean MDF and how
the orientation was chosen.

### `profile` (one row per node)

For node *k* with unit tangent *t* (central differences), the assigned points
are projected onto the plane ⟂ *t* through the node, in a deterministic
frame (built from the world axis least aligned with *t*):

| column | definition |
|---|---|
| `n_points`, `n_streamlines` | points / distinct streamlines assigned to the node |
| `raster_area_mm2` | occupied cells of a fixed **1 mm** 2-D grid (`--cell`) × cell area |
| `hull_area_mm2` | convex hull of the projected points |
| `equiv_diameter_mm` | 2·√(raster_area/π) |
| `hull_diameter_mm` | 2·√(hull_area/π) |
| `sigma_major_mm`, `sigma_minor_mm` | square roots of the 2-D covariance eigenvalues |
| `anisotropy` | 1 − σ_minor/σ_major |
| `rms_spread_mm` | RMS in-plane distance to the points' own mean |
| `mean_position`, `offset_mm` | the subject's own centre at this node and its distance to the centroid node |

Because the raster counts *occupied* cells, with few streamlines it
under-fills the cross-section (a lower bound); the hull is an upper bound.
Both are independent of the input point spacing.

### `shape` (whole bundle)

| measure | definition |
|---|---|
| `mean_length_mm`, `median_length_mm`, `sd/min/max` | polyline lengths of the original streamlines |
| `span_mm` | mean over streamlines of the distance between its two endpoints (scilpy convention) |
| `span_centers_mm` | distance between the two end-region centres |
| `curl` | mean_length / span |
| `volume_mm3` | enclosed volume (signed tetrahedra) of the density iso-surface, see below |
| `voxel_volume_mm3` | grid samples at/above the iso-level × voxel volume (≈ `volume_mm3`; this is what the quarters sum to) |
| `occupancy_volume_mm3` | grid voxels containing any point × voxel volume: the Yeh/scilpy-style count, **streamline-count dependent**, reported for reference only |
| `surface_area_mm2` | triangle area of the iso-surface |
| `diameter_mm` | 2·√(volume / (π · mean_length)) — diameter of the cylinder with the same volume and length |
| `elongation` | mean_length / diameter |
| `irregularity` | surface_area / (π · diameter · mean_length) — 1 for that cylinder |
| `quarter_volumes_mm3` | each grid sample at/above the iso-level is assigned to the quarter of its nearest centroid node |
| `trunk_volume_mm3`, `branch_volume_mm3` | quarters 2+3, quarters 1+4 |
| `trunk_diameter_mm` | median `equiv_diameter_mm` of the profile over trunk nodes |
| `end_regions[].area_mm2` | endpoints of that end projected onto the plane ⟂ the terminal node's tangent, occupied 1 mm cells (`--end-cell`) |
| `end_regions[].radius_mm` | 1.5 × mean distance of the endpoints to their centre (for a uniform disc the mean distance is 2R/3; same factor as scilpy) |
| `end_regions[].equiv_radius_mm` | √(area/π) |
| `end_regions[].irregularity` | π · radius² / area (1 for a filled disc; scilpy convention) |
| `total_end_area_mm2`, `total_end_radius_mm` | sums over both ends |

#### The volumetric estimator

1. Resampled points are counted on the fixed grid (`--voxel`, default
   **1.0 mm**).
2. The count field is blurred with a Gaussian of `--sigma` **1.0 mm**
   (converted to voxels internally, so 0.5 mm and 1 mm grids blur by the
   same physical amount).
3. The iso-level is `--threshold` (default **0.1**) × a robust peak, where the
   peak is the 99th percentile of the blurred density *sampled at the
   streamline points*. Sampling at points rather than voxels makes the
   statistic grid-independent; expressing the level as a fraction of the
   peak makes it independent of streamline count, because every count scales
   together.
4. Marching cubes → closed components; components below `--min-component`
   (10 mm³) are dropped. Volume and area are summed over kept components.

These four numbers are part of the measure definition: change them and you
change the measure. Report them with results.

For a sharp-edged object the iso-surface at 10 % of the interior density
sits about 1.3·σ ≈ 1.3 mm outside the true edge, so the volume of a
synthetic cylinder is overestimated, but consistently across point spacings
and grid sizes. Real bundles have no sharp edge; the default level of 0.1
was chosen so that, on an arcuate, `diameter_mm` matches the profile's trunk
equivalent diameter.

### `tufts`

Five detectors share one interface and one output format. The first four
expose **two parameters only**: `--scale` (mm, default 5) and
`--min-fraction` (default 0.02, the smallest share of the bundle's
streamlines a tuft may hold); `reeb` has its own flags (below). A tuft is
the part of each member streamline beyond its *branch node*; the part before
it is the shared trunk. `--out-labels` writes per-streamline tuft ids,
`--out-trx` writes the bundle cut into trunk and tuft segments as TRX groups
(for TRXViz), and `scripts/plot_tufts.py` draws them.

| `--method` | what a tuft is | branch node |
|---|---|---|
| `density` (default) | a mode of the endpoint density: endpoints are counted on a fixed 1 mm grid, blurred with σ = scale/2, voxels under 5 % of the peak dropped, the rest flooded from local maxima (watershed); a basin whose saddle is above 80 % of its own peak merges into its higher neighbour | iterative peeling from the trunk midpoint: at each node the still-attached tuft whose mean position is > 4 mm from the mean of the other still-attached streamlines peels off, and the rest are re-tested at that node; a lone remaining tuft branches where the last one did |
| `grouping` | an edge of the trajectory grouping structure (Buchin et al. 2013; ReeBundle, Shailja et al. 2023): at every node the streamlines with points within ε = scale of each other (single linkage) form a group; groups are tracked from the midpoint outward by membership overlap into a Reeb graph with split and merge vertices; a split that re-merges within `scale` mm of arc is folded back (persistence). A tuft is a group in which ≥ min-fraction of streamlines terminate | the node where the group was born by a split |
| `traclus` | a DBSCAN cluster of streamline *segments* (Lee, Han & Whang 2007): streamlines are cut into chords of arc length `scale`, clustered with the TRACLUS distance d⊥ + d∥ + dθ, ε = scale, MinLns = min-fraction × streamlines (on ≤ 4000 evenly subsampled streamlines; the rest inherit the nearest sampled endpoint's label). A tuft is a cluster in which ≥ min-fraction of streamlines' terminal segments lie | innermost node (5th percentile) the cluster's segments reach; the cluster holding the midpoint is the trunk |
| `linkage` | single-linkage endpoint cluster at cut distance `scale` (chains everything in dense data; kept for comparison) | peeling, as `density` |
| `reeb` | a leaf edge of a Reeb graph built from connectivity and persistence, not density valleys, swept along the centroid (`--morse node`, end tufts) or outward from it (`--morse distance`, side tufts anywhere along the body): see [Reeb tufts](#reeb-tufts-tufts---method-reeb-tufts-match) | the split vertex the leaf hangs from; for the distance sweep the node where it leaves the body |

The three internal constants of `density` (5 % core threshold, 20 %
prominence, 4 mm peeling threshold) are fixed and hidden from the CLI.
TRACLUS segments are fixed-length chords rather than the paper's MDL
partition: MDL costs are in bits per input point, so on densely sampled
streamlines a whole streamline would collapse to one chord.

**Choosing a method.** `grouping` and `traclus` answer "where is there a gap
wider than ε between streamlines". In a dense subject tractogram the
cortical terminations form a continuum without such gaps, so they usually
return one group per end, while in sparse bundles they split on sampling
gaps; their counts therefore depend on streamline density. `density` answers
"how many modes does the endpoint density have at this scale", which is what
"number of distinct tufts" means in a continuum, and its counts are stable
under subsampling; it is the default. The grouping structure remains the
right tool for topological questions (does a sub-bundle rejoin, where do two
physically separate fascicles part); its Reeb graph is written to the JSON
`detail` field. For longitudinal outcomes prefer
[atlas-tuft shares](#atlas-tufts-tuft-atlas-tuft-shares) over per-session
tuft counts.

#### Reeb tufts (`tufts --method reeb`, `tufts-match`)

`--method reeb` detects tufts by connectivity and persistence instead of
density valleys, and describes every branch by a superellipse cross-section
profile along it.

**Morse function.** The template centroid node index, swept outward from
the trunk midpoint toward each end, so every junction is a split in the
sweep direction and node indices (hence branch points) are comparable
across subjects without any registration of the graphs themselves.

**Components per node.** The streamlines with a point assigned to node *k*
are grouped by ε-connectivity (points within `--epsilon`, default 2 mm,
single linkage) with an orientation-coherence term: two points link only
if their segment directions agree within `--angle` (30°). The linkage runs
on ≤ 40 000 evenly sampled points of the node; a streamline unites the
components of its sampled points, and one without any joins the component
of its nearest coherent sampled point. A fan that widens smoothly stays one
component (neighbouring directions differ by a few degrees); it splits
where a gap wider than ε opens or where directions change abruptly.

**Tracking.** δ = `--min-fraction` × streamlines (2 %) is the smallest
component that forms a patch. A patch links to the single previous-node
patch sharing the most streamlines, provided they share ≥ δ/2; a second
patch sharing ≥ δ/2 records a merge. No parent = birth, ≥ 2 children =
split, none = death. α-persistence (`--alpha`, 5 mm of centroid arc): a
chain that dies or merges less than α after its birth or split is folded
back into its parent (shortest first, re-evaluated after every fold); two
splits closer than α are contracted into one vertex.

**Absorption.** A leaf edge holding less than `--absorb-max-share` (10 %) of
the streamlines whose principal segment direction lies within
`--theta-absorb` (20°) of an adjacent larger edge (its parent chain or a
sibling) is absorbed by the best-aligned one.

**Output.** A Reeb graph (JSON in the report's `detail` field; GraphML with
`--out-graphml`) whose nodes are root / birth / split / merge / death
events with template node index, arc length and mm position, and whose
edges carry the streamline ids, the share of the bundle, the number of
members terminating in the edge and their endpoint centroid, and per node a
superellipse fit of the members' 2-D density in the plane ⟂ the local axis
(the members' principal direction when within 30° of the template tangent,
else the tangent; frames parallel-transported along the edge): centre and
orientation θ from the support's second moments, `a0 = 2σ₁`, `b0 = 2σ₂`,
the exponent *n* from a 1-D polar least squares of the boundary radius
(18 bins, n grid 1…20, free scale), `a = a0/S`, `b = b0/S`, and the IoU of
the fitted shape with the support (`src/superellipse.rs`). The support is
the 2-D density (0.5 mm pixels, σ = 1 mm) above 0.1 × a robust peak taken
per **slice** by default (`--threshold-scope`; that node's own peak, so a
thinning fan keeps its support), per edge, or per bundle (one iso-level,
which can empty the sections of a sparse frontal sheet). `a(s)`, `b(s)`,
`θ(s)` (unwrapped) and `n(s)` are smoothed with a Savitzky–Golay filter
(9 samples, cubic). Tufts are the leaf edges; the branch node is the split
vertex they hang from (the terminal node, `separates = false`, when a side
never splits). `--out-trx`, `--out-labels` and `scripts/plot_tufts.py` work
as for the other methods.

**Two Morse functions (`--morse node | distance`).** The node sweep cannot
see a tuft that leaves the body sideways: at the node where it exits, its
points are chained to the body through its own curved root (single linkage
with a per-pair angle cannot cut a smooth curve), and even once separate it
spans one or two nodes of arc, so α folds it. `--morse distance` sweeps the
distance of every point from the template centroid outward in `--bin`
(1 mm) shells instead. Entities are *excursions*: runs of a streamline
between consecutive close approaches to the centroid (local minima of the
5 mm-smoothed distance with ≥ 1 mm prominence), so that a streamline's two
end fans and its body exits are distinct entities. Components per shell use
the same ε plus coherence rule on the shell's points (up to `--max-points`,
40 000, evenly subsampled; an entity unites the components of its points);
tracking, α (now mm of outward travel), δ and absorption are unchanged. The
component at level 0 is the root, its chain up to the first split the trunk
envelope; every other terminal edge is a tuft, labelled `start` / `end`
when its members end within a quarter of the nodes of either end
(`--end-zone`) and `body` otherwise. Each edge records `body_node` (median
node of its first patch: where it leaves the body) and `level_from_mm` /
`level_to_mm`; the tuft report gains a `body` list, and `pruned` lists the
terminal chains α folded (side, exit node, levels, streamlines). For
`tufts-match` a distance graph is a flat set of tufts per side hanging from
the root (the order in which tufts separate from the envelope carries no
anatomy), clustered and matched by exit node, endpoint centroid and share
like any other leaves.

**`tufts-match`** matches per-session graphs computed in one template space
(warp the bundles with `trxrs transform`, or warp the graph's positions with
the same transforms) to a consensus template graph:

```bash
trx-shape tufts --method reeb sub-01_ses-1_AF_L.mni.trx --centroid AF_L.mni.json \
    --out-json sub-01_ses-1.reeb.json --out-graphml sub-01_ses-1.graphml
trx-shape tufts-match *.reeb.json --out-template AF_L.template.json \
    --out-json AF_L.match.json --out-csv AF_L.match.csv     # or --template to reuse one
```

Template: the split vertices of all sessions are clustered per side by
average linkage at `--cluster-mm` (10) on their position combined with
their node index (`--node-weight` × arc, default 0.5 mm per mm: the same
split slides along the bundle between sessions more than it moves across
it); clusters present in ≥ `--min-presence` (20 %) of the sessions become
template junctions, parented by the most frequent template junction among
their members' ancestors (closer to the midpoint) or by the root. The
leaves hanging from each template junction (and from the root) are
clustered the same way on their endpoint centroids (leaves hanging from
the root, i.e. an unsplit side, form one template leaf per side without
clustering); sub-trees under non-template junctions are collapsed into one
leaf first; junctions left without template children are dropped and the
pass repeated.

Matching is a top-down tree alignment: at every junction the template's
children and the session's children are matched as unordered sets by
Hungarian assignment on cost = |Δ branch node| × node spacing + |Δ endpoint
centroid| (|Δ split vertex position| for a junction pair) + |Δ share| ×
`--share-scale` (10 mm), rejected above `--max-cost` (25 mm);
junction-to-leaf pairs carry `--type-penalty` (10 mm) so same-type matches
win when both fit, and still serve as fallback: a template junction matched
to a session leaf (the split was not found) hands that leaf to its
best-matching descendant template leaf, a template leaf matched to a
session junction takes the collapsed sub-tree. Output per session and
template edge: present, share, branch node, the matched session edge ids
and the `a`, `b`, `n` profiles resampled to `--n-samples` (20) from the
branch node to the end; per template junction: present, node, position;
plus the session items without a template counterpart.

#### Atlas tufts (`tuft-atlas`, `tuft-shares`)

A per-session tuft *count* is fragile because the same termination can
fall just above or below the min-fraction cut, or split in two, from one
scan to the next. The longitudinal measure that survives this is the
**share of a bundle's streamlines terminating in each tuft of a fixed group
atlas**:

```bash
# once per bundle, from many sessions warped into one template space
trx-shape tuft-atlas --centroid AF_L.mni.json --scale 5 --out AF_L.atlas.json sub-*_AF_L.mni.trx
# per session (bundle warped into the same space, e.g. with `trxrs transform`)
trx-shape tuft-shares sub-01_ses-1_AF_L.mni.trx --centroid AF_L.mni.json --atlas AF_L.atlas.json
```

`tuft-atlas` draws up to `--per-bundle` (2000) endpoints evenly from each
session so that every session weighs the same, pools them per end, runs the
density watershed once (same σ = scale/2, 5 % core, 20 % prominence as the
`density` method) and keeps basins holding ≥ `--min-fraction` of the pooled
endpoints, largest first. The atlas JSON stores each basin's labelled 1 mm
voxels. `tuft-shares` assigns a session's endpoints to the basin of their
voxel (or the nearest basin voxel within `scale`) and reports, per atlas
tuft, the share of streamlines, whether it is present (share ≥
min-fraction), the session's own endpoint centroid and the branch node from
iterative peeling. Tufts are identified across sessions and subjects by
atlas id, so shares, presence and branch nodes can be followed over time.

#### Population template baking (`bake`)

`bake` turns many sessions' bundles in one template space into a sparse
population template, the way ANTs template construction turns many
registered images into a mean image:

```bash
trx-shape bake --centroid AF_L.mni.json --atlas AF_L.atlas.json \
    --out-tck baked_AF_L.tck --out-trx baked_AF_L.trx --out-json baked_AF_L.manifest.json \
    sub-*_ses-*_AF_L.mni.trx
```

Every streamline is labelled by its (start atlas tuft, end atlas tuft)
pair. A pair's **prevalence** is the fraction of subjects in which it holds
at least `--min-share` (2 %) of the streamlines in every session (subjects
are identified by `--subject-regex`, default `sub-…`). Pairs with
prevalence ≥ `--min-prevalence` (0.5) are kept, and for each kept pair
greedy k-medoids under MDF (facility location on a per-session-balanced
pool) picks representatives, in numbers proportional to the pair's mean
share, `--n-streamlines` (500) in total. Prevalence across subjects rather
than streamline count decides what enters the template, so one subject with
many streamlines or an idiosyncratic branch cannot bias it, and equal
sampling per session keeps dense sessions from dominating the medoids. The
manifest lists every pair with prevalence, mean share and selected count.

To use a baked template with DSI Studio AutoTrack, pack the baked tck files
into a tractography atlas with DSI Studio itself (`dsi_studio --action=ana
--source=<tract/human.fz> --tract=L.tck,R.tck --output=my.tt.gz`, one cluster
per input, plus `my.txt` with one name per line) and pass it with
`--tractography_atlas`. The atlas must contain left/right pairs (names ending
in L and R); DSI Studio's atlas loader fails on an unpaired cluster.

## Differences from DSI Studio and scilpy

DSI Studio's `shape analysis` rasterizes in the image's voxel index space
(upsampled 2×), so its volumes, surface areas and end-region areas change
with the acquisition voxel size; its end-region radius is in voxel units;
and its quarter ordering comes from the dominant cardinal axis of the
bundle, which flips between subjects. Here:

- every grid is 1 mm (or whatever `--voxel` you fix), world-aligned, with
  streamlines resampled to 0.5 mm first;
- volume and area come from a smooth iso-surface whose level is a fraction
  of the bundle's own peak density, so they do not scale with streamline
  count (occupancy counts do);
- quarters, trunk and ends are defined on a template centroid whose
  orientation you fix once;
- `span` follows scilpy (mean per-streamline endpoint distance);
  `span_centers_mm` is also reported;
- end-region irregularity is π·r²/area with r = 1.5 × mean endpoint distance
  (scilpy); with the raster area in the plane ⟂ the terminal tangent.

Measures that are properties of the streamlines alone (lengths, span, curl)
agree with scilpy's `scil_bundle_shape_measures`. Measures that go through a
voxel grid (volume, surface area, diameter, end-region areas) differ from
both tools by design. Expect absolute values to differ from DSI Studio; only
within-tool comparisons are meaningful.

## Library

The binary is a thin wrapper over `trx_shape::{compute_centroid,
profile_bundle, shape_measures, find_tufts, build_bundle_mesh}`; see
`tests/synthetic.rs` for programmatic use and `src/synthetic.rs` for the
cylinder / fork generators.
