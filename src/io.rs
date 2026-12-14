//! Loading bundles from TRX (optionally one group) or MRtrix .tck/.tck.gz,
//! writing TRX, and reading NIfTI masks used for orientation.

use std::path::Path;

use anyhow::{anyhow, Context, Result};
use nalgebra::Matrix4;
use nifti::{NiftiObject, NiftiVolume, RandomAccessNiftiVolume, ReaderOptions};
use trx_rs::{AnyTrxFile, DType, Header, Tractogram};

use crate::geometry::P3;

/// A bundle: owned streamlines plus the TRX header they came with (identity
/// header for tck inputs).
#[derive(Clone, Debug)]
pub struct Bundle {
    pub streamlines: Vec<Vec<P3>>,
    pub header: Header,
    /// Where the streamlines came from (file path and optional group name).
    pub source: String,
}

impl Bundle {
    pub fn n_streamlines(&self) -> usize {
        self.streamlines.len()
    }
    pub fn n_points(&self) -> usize {
        self.streamlines.iter().map(|s| s.len()).sum()
    }
    pub fn identity_header() -> Header {
        Header {
            voxel_to_rasmm: Header::identity_affine(),
            dimensions: [1, 1, 1],
            nb_streamlines: 0,
            nb_vertices: 0,
            extra: Default::default(),
        }
    }
    pub fn from_streamlines(streamlines: Vec<Vec<P3>>) -> Self {
        Self {
            streamlines,
            header: Self::identity_header(),
            source: "memory".into(),
        }
    }
}

fn is_tck(path: &Path) -> bool {
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
    name.ends_with(".tck") || name.ends_with(".tck.gz")
}

/// List the group names in a TRX file (empty for tck or ungrouped TRX).
pub fn list_groups(path: &Path) -> Result<Vec<String>> {
    if is_tck(path) {
        return Ok(Vec::new());
    }
    let trx = AnyTrxFile::load(path).with_context(|| format!("loading {}", path.display()))?;
    let mut names: Vec<String> = trx.groups_owned().into_iter().map(|(n, _)| n).collect();
    names.sort();
    Ok(names)
}

/// Load a bundle. For TRX, `group` selects one named group (error if it does
/// not exist); without a group the whole file is one bundle. tck inputs ignore
/// `group`.
pub fn load_bundle(path: &Path, group: Option<&str>) -> Result<Bundle> {
    let tractogram: Tractogram = if is_tck(path) {
        trx_rs::formats::tck::read_tck(path, None)
            .map_err(|e| anyhow!("reading tck {}: {e}", path.display()))?
    } else {
        let trx = AnyTrxFile::load(path).with_context(|| format!("loading {}", path.display()))?;
        Tractogram::from_any_trx(&trx)
    };
    let header = tractogram.header().clone();
    let indices: Vec<usize> = match group {
        Some(g) if !is_tck(path) => {
            let members = tractogram
                .group(g)
                .ok_or_else(|| anyhow!("group '{g}' not found in {}", path.display()))?;
            members.iter().map(|&i| i as usize).collect()
        }
        _ => (0..tractogram.nb_streamlines()).collect(),
    };
    let mut streamlines = Vec::with_capacity(indices.len());
    for i in indices {
        let s = tractogram.streamline(i);
        if s.len() >= 2 {
            streamlines.push(s.to_vec());
        }
    }
    let source = match group {
        Some(g) => format!("{}#{}", path.display(), g),
        None => path.display().to_string(),
    };
    Ok(Bundle {
        streamlines,
        header,
        source,
    })
}

/// Write streamlines as a float32 TRX, copying spatial metadata from `header`.
pub fn write_trx(path: &Path, streamlines: &[Vec<P3>], header: &Header) -> Result<()> {
    let mut h = header.clone();
    h.nb_streamlines = 0;
    h.nb_vertices = 0;
    let mut t = Tractogram::with_header(h);
    for s in streamlines {
        t.push_streamline(s)
            .map_err(|e| anyhow!("push_streamline: {e}"))?;
    }
    let trx = t
        .to_trx(DType::Float32)
        .map_err(|e| anyhow!("materializing TRX: {e}"))?;
    trx.save(path)
        .map_err(|e| anyhow!("saving {}: {e}", path.display()))
}

/// A binary NIfTI mask with its world-to-voxel transform.
pub struct Mask {
    dims: [usize; 3],
    vol: nifti::InMemNiftiVolume,
    world_to_voxel: Matrix4<f64>,
}

impl std::fmt::Debug for Mask {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Mask{{dims: {:?}}}", self.dims)
    }
}

impl Mask {
    pub fn load(path: &Path) -> Result<Self> {
        let obj = ReaderOptions::new()
            .read_file(path)
            .with_context(|| format!("reading NIfTI {}", path.display()))?;
        let affine: Matrix4<f64> = obj.header().affine::<f64>();
        let world_to_voxel = affine
            .try_inverse()
            .ok_or_else(|| anyhow!("NIfTI affine of {} is singular", path.display()))?;
        let vol = obj.into_volume();
        let d = vol.dim();
        if d.len() < 3 {
            return Err(anyhow!("mask {} is not 3-D", path.display()));
        }
        let dims = [d[0] as usize, d[1] as usize, d[2] as usize];
        Ok(Self {
            dims,
            vol,
            world_to_voxel,
        })
    }

    /// True if the voxel containing world point `p` is non-zero.
    pub fn contains(&self, p: P3) -> bool {
        let w = self.world_to_voxel
            * nalgebra::Vector4::new(p[0] as f64, p[1] as f64, p[2] as f64, 1.0);
        let i = w[0].round();
        let j = w[1].round();
        let k = w[2].round();
        if i < 0.0 || j < 0.0 || k < 0.0 {
            return false;
        }
        let (i, j, k) = (i as usize, j as usize, k as usize);
        if i >= self.dims[0] || j >= self.dims[1] || k >= self.dims[2] {
            return false;
        }
        self.vol
            .get_f32(&[i as u16, j as u16, k as u16])
            .map(|v| v != 0.0)
            .unwrap_or(false)
    }
}
