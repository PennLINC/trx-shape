//! Synthetic bundles for tests and calibration.

use crate::geometry::{add, scale, P3};

/// Tiny deterministic xorshift RNG so tests need no external crate.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }
    pub fn next_f32(&mut self) -> f32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        (x >> 40) as f32 / (1u64 << 24) as f32
    }
    /// Uniform point in a disc of radius r (rejection sampling).
    pub fn disc(&mut self, r: f32) -> (f32, f32) {
        loop {
            let a = 2.0 * self.next_f32() - 1.0;
            let b = 2.0 * self.next_f32() - 1.0;
            if a * a + b * b <= 1.0 {
                return (a * r, b * r);
            }
        }
    }
}

/// Straight cylinder along +x from x=0 to x=length, uniformly filled disc of
/// radius `radius` in the y–z plane, sampled every `spacing` mm.
pub fn cylinder(radius: f32, length: f32, n: usize, spacing: f32, seed: u64) -> Vec<Vec<P3>> {
    let mut rng = Rng::new(seed);
    let n_pts = ((length / spacing).round() as usize).max(1) + 1;
    (0..n)
        .map(|_| {
            let (y, z) = rng.disc(radius);
            (0..n_pts)
                .map(|i| [length * i as f32 / (n_pts - 1) as f32, y, z])
                .collect()
        })
        .collect()
}

/// Trunk along +x from 0 to `trunk_length`, then each streamline turns by
/// ±`angle_deg` in the x–y plane (alternating) for `branch_length` mm.
pub fn fork(
    radius: f32,
    trunk_length: f32,
    branch_length: f32,
    angle_deg: f32,
    n: usize,
    spacing: f32,
    seed: u64,
) -> Vec<Vec<P3>> {
    let mut rng = Rng::new(seed);
    let a = angle_deg.to_radians();
    (0..n)
        .map(|i| {
            let (y, z) = rng.disc(radius);
            let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
            let dir: P3 = [a.cos(), sign * a.sin(), 0.0];
            let mut pts: Vec<P3> = Vec::new();
            let n_trunk = (trunk_length / spacing).round() as usize;
            for k in 0..=n_trunk {
                pts.push([k as f32 * spacing, y, z]);
            }
            let fork_pt: P3 = [trunk_length, y, z];
            let n_branch = (branch_length / spacing).round() as usize;
            for k in 1..=n_branch {
                pts.push(add(fork_pt, scale(dir, k as f32 * spacing)));
            }
            pts
        })
        .collect()
}

/// Straight sheet along +x (width `width` in y, thickness `thickness` in
/// z) whose fibre density has two modes at y = ±width/4 (40 % each, Gaussian
/// with sigma width/10) on a 20 % uniform background: two density modes,
/// no gap.
pub fn sheet_two_modes(
    width: f32,
    thickness: f32,
    length: f32,
    n: usize,
    spacing: f32,
    seed: u64,
) -> Vec<Vec<P3>> {
    let mut rng = Rng::new(seed);
    let n_pts = ((length / spacing).round() as usize).max(1) + 1;
    (0..n)
        .map(|_| {
            let u = rng.next_f32();
            let y = if u < 0.8 {
                let centre = if u < 0.4 { width / 4.0 } else { -width / 4.0 };
                // Box–Muller.
                let a = rng.next_f32().max(1e-6);
                let b = rng.next_f32();
                let g = (-2.0 * a.ln()).sqrt() * (2.0 * std::f32::consts::PI * b).cos();
                (centre + g * width / 10.0).clamp(-width / 2.0, width / 2.0)
            } else {
                (rng.next_f32() - 0.5) * width
            };
            let z = (rng.next_f32() - 0.5) * thickness;
            (0..n_pts)
                .map(|i| [length * i as f32 / (n_pts - 1) as f32, y, z])
                .collect()
        })
        .collect()
}

/// Uniform sheet along +x that, beyond `trunk_length`, opens a gap of
/// `gap` mm around y = 0: over a `ramp` mm transition every streamline is
/// shifted outward by gap/2 in the direction of its own sign of y, and then
/// continues straight for `branch_length` mm.
#[allow(clippy::too_many_arguments)]
pub fn sheet_with_gap(
    width: f32,
    thickness: f32,
    trunk_length: f32,
    branch_length: f32,
    gap: f32,
    ramp: f32,
    n: usize,
    spacing: f32,
    seed: u64,
) -> Vec<Vec<P3>> {
    let mut rng = Rng::new(seed);
    let total = trunk_length + branch_length;
    let n_pts = ((total / spacing).round() as usize).max(1) + 1;
    (0..n)
        .map(|_| {
            let y0 = (rng.next_f32() - 0.5) * width;
            let z = (rng.next_f32() - 0.5) * thickness;
            let sign = if y0 >= 0.0 { 1.0 } else { -1.0 };
            (0..n_pts)
                .map(|i| {
                    let x = total * i as f32 / (n_pts - 1) as f32;
                    let t = ((x - trunk_length) / ramp).clamp(0.0, 1.0);
                    [x, y0 + sign * t * gap / 2.0, z]
                })
                .collect()
        })
        .collect()
}

/// Straight cylinder (radius `radius`, length `length`) of which a fraction
/// `tuft_fraction` of the streamlines leave the body at x = `exit_x`: they
/// run along the body up to the exit, then turn through a quarter circle of
/// radius 3 mm into +y and continue straight for `tuft_length` mm.
#[allow(clippy::too_many_arguments)]
pub fn cylinder_with_side_tuft(
    radius: f32,
    length: f32,
    exit_x: f32,
    tuft_length: f32,
    tuft_fraction: f32,
    n: usize,
    spacing: f32,
    seed: u64,
) -> Vec<Vec<P3>> {
    let mut rng = Rng::new(seed);
    let n_tuft = (tuft_fraction * n as f32).round() as usize;
    let bend = 3.0f32;
    (0..n)
        .map(|i| {
            let (y, z) = rng.disc(radius);
            if i >= n_tuft {
                let n_pts = ((length / spacing).round() as usize).max(1) + 1;
                return (0..n_pts)
                    .map(|k| [length * k as f32 / (n_pts - 1) as f32, y, z])
                    .collect();
            }
            let mut pts: Vec<P3> = Vec::new();
            let n_body = (exit_x / spacing).round() as usize;
            for k in 0..=n_body {
                pts.push([k as f32 * spacing, y, z]);
            }
            // Quarter circle from +x to +y, centre (exit_x, y + bend, z).
            let n_arc = ((std::f32::consts::FRAC_PI_2 * bend) / spacing)
                .round()
                .max(1.0) as usize;
            for k in 1..=n_arc {
                let a = std::f32::consts::FRAC_PI_2 * k as f32 / n_arc as f32;
                pts.push([exit_x + bend * a.sin(), y + bend - bend * a.cos(), z]);
            }
            let n_out = (tuft_length / spacing).round() as usize;
            for k in 1..=n_out {
                pts.push([exit_x + bend, y + bend + k as f32 * spacing, z]);
            }
            pts
        })
        .collect()
}
