//! Fixed-grid density voxelization, Gaussian blur, marching cubes, connected
//! components and closed-mesh volume / surface area.
//!
//! Ported from TRXViz `trxviz-core/src/data/bundle_mesh.rs` (same author,
//! BSD-2-Clause), with the colour / GPU vertex types removed. Marching cubes
//! itself comes from the `mcubes` crate.

use std::collections::HashMap;

use lin_alg::f32::Vec3 as LinVec3;
use mcubes::{MarchingCubes, MeshSide};

use crate::geometry::{cross, dot, norm, sub, P3};

/// Parameters that define the volumetric estimator. They are part of the
/// measure definition: change them and you change the measure.
#[derive(Clone, Copy, Debug)]
pub struct MeshParams {
    /// Isotropic voxel edge of the world-aligned grid, mm. Default 1.0.
    pub voxel_size: f32,
    /// Gaussian smoothing sigma of the density field, in mm (converted to
    /// voxels internally so the blur scale is grid-independent). Default 1.0.
    pub sigma_mm: f32,
    /// Iso-level as a fraction of the robust peak (99th percentile of the
    /// blurred density sampled at the resampled streamline points). Default 0.1.
    pub threshold_fraction: f32,
    /// Drop closed components smaller than this, mm³. Default 10.
    pub min_component_volume: f32,
}

impl Default for MeshParams {
    fn default() -> Self {
        Self {
            voxel_size: 1.0,
            sigma_mm: 1.0,
            threshold_fraction: 0.1,
            min_component_volume: 10.0,
        }
    }
}

/// A world-aligned density grid. Voxel (ix,iy,iz) covers
/// `[origin + i*vs, origin + (i+1)*vs)`; mcubes places its sample at the
/// voxel origin, so we voxelize with an offset of half a voxel to keep the
/// isosurface centred on voxel centres.
#[derive(Clone, Debug)]
pub struct DensityGrid {
    pub origin: P3,
    pub voxel_size: f32,
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    pub density: Vec<f32>,
}

impl DensityGrid {
    #[inline]
    pub fn idx(&self, ix: usize, iy: usize, iz: usize) -> usize {
        ix + iy * self.nx + iz * self.nx * self.ny
    }

    /// World coordinate of the grid sample (ix,iy,iz).
    #[inline]
    pub fn sample_position(&self, ix: usize, iy: usize, iz: usize) -> P3 {
        [
            self.origin[0] + ix as f32 * self.voxel_size,
            self.origin[1] + iy as f32 * self.voxel_size,
            self.origin[2] + iz as f32 * self.voxel_size,
        ]
    }

    /// Voxel index of world point `p` (None when outside the grid).
    #[inline]
    pub fn voxel_of(&self, p: P3) -> Option<(usize, usize, usize)> {
        let vs = self.voxel_size;
        let fx = (p[0] - self.origin[0]) / vs + 0.5;
        let fy = (p[1] - self.origin[1]) / vs + 0.5;
        let fz = (p[2] - self.origin[2]) / vs + 0.5;
        if fx < 0.0 || fy < 0.0 || fz < 0.0 {
            return None;
        }
        let (ix, iy, iz) = (fx as usize, fy as usize, fz as usize);
        if ix >= self.nx || iy >= self.ny || iz >= self.nz {
            return None;
        }
        Some((ix, iy, iz))
    }

    pub fn len(&self) -> usize {
        self.nx * self.ny * self.nz
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Count points per voxel on a world-aligned grid whose sample positions are
/// integer multiples of `voxel_size` (so the grid is anchored to the world
/// origin and does not move with the bundle's bounding box).
pub fn voxelize(points: &[P3], voxel_size: f32, pad_voxels: usize) -> Option<DensityGrid> {
    if points.is_empty() {
        return None;
    }
    let vs = voxel_size.max(0.1);
    let mut mn = [f32::MAX; 3];
    let mut mx = [f32::MIN; 3];
    for p in points {
        for i in 0..3 {
            mn[i] = mn[i].min(p[i]);
            mx[i] = mx[i].max(p[i]);
        }
    }
    // Anchor to the world lattice: samples at k*vs.
    let mut origin = [0.0f32; 3];
    let mut dims = [0usize; 3];
    for i in 0..3 {
        let lo = (mn[i] / vs).floor() as i64 - pad_voxels as i64;
        let hi = (mx[i] / vs).ceil() as i64 + pad_voxels as i64;
        origin[i] = lo as f32 * vs;
        dims[i] = ((hi - lo) as usize + 1).max(3);
    }
    let mut grid = DensityGrid {
        origin,
        voxel_size: vs,
        nx: dims[0],
        ny: dims[1],
        nz: dims[2],
        density: vec![0.0; dims[0] * dims[1] * dims[2]],
    };
    for &p in points {
        if let Some((ix, iy, iz)) = grid.voxel_of(p) {
            let i = grid.idx(ix, iy, iz);
            grid.density[i] += 1.0;
        }
    }
    Some(grid)
}

/// Separable Gaussian blur with edge clamping; `sigma` in voxels. Sigma below
/// 0.5 returns the input unchanged.
pub fn gaussian_blur_3d(data: &[f32], nx: usize, ny: usize, nz: usize, sigma: f32) -> Vec<f32> {
    if sigma < 0.5 {
        return data.to_vec();
    }
    let radius = (3.0 * sigma).ceil() as usize;
    let size = 2 * radius + 1;
    let mut kernel: Vec<f32> = (0..size)
        .map(|i| {
            let x = i as f32 - radius as f32;
            (-0.5 * x * x / (sigma * sigma)).exp()
        })
        .collect();
    let sum: f32 = kernel.iter().sum();
    for k in &mut kernel {
        *k /= sum;
    }

    let mut src = data.to_vec();
    let mut dst = vec![0.0f32; data.len()];

    for iz in 0..nz {
        for iy in 0..ny {
            for ix in 0..nx {
                let mut val = 0.0f32;
                for (ki, &k) in kernel.iter().enumerate() {
                    let sx = (ix as isize + ki as isize - radius as isize).clamp(0, nx as isize - 1)
                        as usize;
                    val += k * src[sx + iy * nx + iz * nx * ny];
                }
                dst[ix + iy * nx + iz * nx * ny] = val;
            }
        }
    }
    std::mem::swap(&mut src, &mut dst);
    for iz in 0..nz {
        for iy in 0..ny {
            for ix in 0..nx {
                let mut val = 0.0f32;
                for (ki, &k) in kernel.iter().enumerate() {
                    let sy = (iy as isize + ki as isize - radius as isize).clamp(0, ny as isize - 1)
                        as usize;
                    val += k * src[ix + sy * nx + iz * nx * ny];
                }
                dst[ix + iy * nx + iz * nx * ny] = val;
            }
        }
    }
    std::mem::swap(&mut src, &mut dst);
    for iz in 0..nz {
        for iy in 0..ny {
            for ix in 0..nx {
                let mut val = 0.0f32;
                for (ki, &k) in kernel.iter().enumerate() {
                    let sz = (iz as isize + ki as isize - radius as isize).clamp(0, nz as isize - 1)
                        as usize;
                    val += k * src[ix + iy * nx + sz * nx * ny];
                }
                dst[ix + iy * nx + iz * nx * ny] = val;
            }
        }
    }
    dst
}

/// Triangle mesh in world mm.
#[derive(Clone, Debug, Default)]
pub struct TriMesh {
    pub vertices: Vec<P3>,
    pub indices: Vec<u32>,
}

impl TriMesh {
    pub fn n_triangles(&self) -> usize {
        self.indices.len() / 3
    }

    /// Enclosed volume by the signed-tetrahedra formula (absolute value).
    pub fn volume(&self) -> f32 {
        let mut v = 0.0f64;
        for t in self.indices.chunks_exact(3) {
            let a = self.vertices[t[0] as usize];
            let b = self.vertices[t[1] as usize];
            let c = self.vertices[t[2] as usize];
            v += dot(a, cross(b, c)) as f64 / 6.0;
        }
        v.abs() as f32
    }

    /// Total triangle area.
    pub fn surface_area(&self) -> f32 {
        let mut a = 0.0f64;
        for t in self.indices.chunks_exact(3) {
            let p = self.vertices[t[0] as usize];
            let q = self.vertices[t[1] as usize];
            let r = self.vertices[t[2] as usize];
            a += 0.5 * norm(cross(sub(q, p), sub(r, p))) as f64;
        }
        a as f32
    }
}

/// Run marching cubes on a (blurred) grid at `iso`. Returns an empty mesh if
/// nothing crosses the iso-level.
pub fn marching_cubes(grid: &DensityGrid, values: Vec<f32>, iso: f32) -> TriMesh {
    let vs = grid.voxel_size;
    let mc = match MarchingCubes::new(
        (grid.nx, grid.ny, grid.nz),
        (vs, vs, vs),
        (1.0, 1.0, 1.0),
        LinVec3::new(grid.origin[0], grid.origin[1], grid.origin[2]),
        values,
        iso,
    ) {
        Ok(mc) => mc,
        Err(_) => return TriMesh::default(),
    };
    let mesh = mc.generate(MeshSide::OutsideOnly);
    TriMesh {
        vertices: mesh
            .vertices
            .iter()
            .map(|v| [v.posit.x, v.posit.y, v.posit.z])
            .collect(),
        indices: mesh.indices.iter().map(|&i| i as u32).collect(),
    }
}

/// One closed component of a mesh.
#[derive(Clone, Debug)]
pub struct Component {
    pub indices: Vec<u32>,
    pub volume_mm3: f32,
    pub area_mm2: f32,
}

/// Partition triangles into connected components by shared (quantized)
/// vertex positions, since mcubes may emit duplicate vertices.
pub fn connected_components(mesh: &TriMesh) -> Vec<Component> {
    let n_tris = mesh.indices.len() / 3;
    if n_tris == 0 {
        return Vec::new();
    }
    const QUANT: f32 = 1e-4;
    let key = |p: P3| {
        (
            (p[0] / QUANT).round() as i32,
            (p[1] / QUANT).round() as i32,
            (p[2] / QUANT).round() as i32,
        )
    };
    let mut pos_tris: HashMap<(i32, i32, i32), Vec<u32>> = HashMap::new();
    for (ti, tri) in mesh.indices.chunks(3).enumerate() {
        for &vi in tri {
            pos_tris
                .entry(key(mesh.vertices[vi as usize]))
                .or_default()
                .push(ti as u32);
        }
    }
    let mut component: Vec<u32> = vec![u32::MAX; n_tris];
    let mut out = Vec::new();
    let mut queue: Vec<usize> = Vec::new();
    for start in 0..n_tris {
        if component[start] != u32::MAX {
            continue;
        }
        let comp_id = out.len() as u32;
        queue.clear();
        queue.push(start);
        component[start] = comp_id;
        let mut head = 0;
        while head < queue.len() {
            let ti = queue[head];
            head += 1;
            for &vi in &mesh.indices[ti * 3..ti * 3 + 3] {
                if let Some(neigh) = pos_tris.get(&key(mesh.vertices[vi as usize])) {
                    for &nti in neigh {
                        let nti = nti as usize;
                        if component[nti] == u32::MAX {
                            component[nti] = comp_id;
                            queue.push(nti);
                        }
                    }
                }
            }
        }
        let indices: Vec<u32> = mesh
            .indices
            .chunks(3)
            .enumerate()
            .filter(|(ti, _)| component[*ti] == comp_id)
            .flat_map(|(_, tri)| tri.iter().copied())
            .collect();
        let sub = TriMesh {
            vertices: mesh.vertices.clone(),
            indices,
        };
        out.push(Component {
            volume_mm3: sub.volume(),
            area_mm2: sub.surface_area(),
            indices: sub.indices,
        });
    }
    out
}

/// Result of the volumetric estimator.
#[derive(Clone, Debug)]
pub struct BundleMesh {
    pub mesh: TriMesh,
    pub grid: DensityGrid,
    /// Blurred density, same layout as `grid.density`.
    pub blurred: Vec<f32>,
    /// Iso-level actually used (absolute, in blurred-count units).
    pub iso: f32,
    /// Robust peak the fraction was applied to.
    pub peak: f32,
    pub n_components: usize,
    pub n_components_kept: usize,
    /// Sum of kept component volumes (closed-mesh, signed tetrahedra), mm³.
    pub volume_mm3: f32,
    /// Sum of kept component areas, mm².
    pub surface_area_mm2: f32,
    /// Number of grid samples with blurred density >= iso, times voxel volume.
    pub voxel_volume_mm3: f32,
    /// Number of grid samples with any raw point, times voxel volume (the
    /// streamline-count-dependent "occupancy" analogue of Yeh 2020 volume).
    pub occupancy_volume_mm3: f32,
}

/// Build the iso-surface of the point density on a fixed world-aligned grid.
/// `points` should already be resampled to a fixed step so that point density
/// per streamline is uniform.
pub fn build_bundle_mesh(points: &[P3], params: &MeshParams) -> Option<BundleMesh> {
    let sigma_voxels = params.sigma_mm / params.voxel_size.max(0.1);
    let pad = ((3.0 * sigma_voxels).ceil() as usize + 2).max(2);
    let grid = voxelize(points, params.voxel_size, pad)?;
    let blurred = gaussian_blur_3d(&grid.density, grid.nx, grid.ny, grid.nz, sigma_voxels);

    // Robust peak: the 99th percentile of the blurred density sampled at
    // the streamline points themselves. Sampling at points (not voxels)
    // makes the statistic independent of the grid spacing, and the
    // percentile makes it robust to a few very dense voxels.
    let occupancy_voxels = grid.density.iter().filter(|d| **d > 0.0).count();
    let mut at_points: Vec<f32> = points
        .iter()
        .filter_map(|&p| {
            grid.voxel_of(p)
                .map(|(ix, iy, iz)| blurred[grid.idx(ix, iy, iz)])
        })
        .collect();
    if at_points.is_empty() {
        return None;
    }
    at_points.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let peak = at_points[((at_points.len() - 1) as f32 * 0.99).round() as usize];
    let iso = params.threshold_fraction * peak;

    let voxel_vol = grid.voxel_size.powi(3);
    let inside = blurred.iter().filter(|v| **v >= iso).count();

    let raw = marching_cubes(&grid, blurred.clone(), iso);
    if raw.indices.is_empty() {
        return None;
    }
    let comps = connected_components(&raw);
    let n_components = comps.len();
    let kept: Vec<&Component> = comps
        .iter()
        .filter(|c| c.volume_mm3 >= params.min_component_volume)
        .collect();
    let mut indices = Vec::new();
    let mut volume = 0.0f32;
    let mut area = 0.0f32;
    for c in &kept {
        indices.extend_from_slice(&c.indices);
        volume += c.volume_mm3;
        area += c.area_mm2;
    }
    Some(BundleMesh {
        mesh: TriMesh {
            vertices: raw.vertices,
            indices,
        },
        grid,
        blurred,
        iso,
        peak,
        n_components,
        n_components_kept: kept.len(),
        volume_mm3: volume,
        surface_area_mm2: area,
        voxel_volume_mm3: inside as f32 * voxel_vol,
        occupancy_volume_mm3: occupancy_voxels as f32 * voxel_vol,
    })
}
