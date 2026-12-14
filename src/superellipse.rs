//! Superellipse fit of a 2-D cross-section and profile smoothing.
//!
//! The supra-threshold support of a blurred 2-D density slice gives centre
//! and orientation from its second moments, the ellipse semi-axes
//! `a0 = 2σ₁`, `b0 = 2σ₂`, and the exponent `n` of
//! `|x/a|^n + |y/b|^n = 1` from a 1-D least squares of the support's boundary
//! radius in normalised polar coordinates, `r(φ) ≈ S·(|cos φ|^n + |sin φ|^n)^(-1/n)`,
//! over 18 angular bins with a free global scale `S` (n grid 1…20,
//! log-spaced); then `a = a0/S`, `b = b0/S`. Fit quality is the IoU of the
//! fitted superellipse with the support.

use std::f32::consts::PI;

/// A square pixel grid centred on the slice origin: pixel `(i, j)` sits at
/// `(-half + i·px, -half + j·px)`.
#[derive(Clone, Copy, Debug)]
pub struct SliceGrid {
    pub half_mm: f32,
    pub px_mm: f32,
    /// Pixels per side.
    pub m: usize,
}

impl SliceGrid {
    pub fn new(half_mm: f32, px_mm: f32) -> Self {
        let m = ((2.0 * half_mm / px_mm).round() as usize) + 1;
        Self { half_mm, px_mm, m }
    }

    #[inline]
    pub fn coord(&self, i: usize) -> f32 {
        -self.half_mm + i as f32 * self.px_mm
    }

    #[inline]
    pub fn pixel_of(&self, p: [f32; 2]) -> Option<(usize, usize)> {
        let fi = ((p[0] + self.half_mm) / self.px_mm).round();
        let fj = ((p[1] + self.half_mm) / self.px_mm).round();
        if fi < 0.0 || fj < 0.0 || fi >= self.m as f32 || fj >= self.m as f32 {
            return None;
        }
        Some((fi as usize, fj as usize))
    }

    #[inline]
    pub fn idx(&self, i: usize, j: usize) -> usize {
        i * self.m + j
    }

    /// Count points per pixel.
    pub fn rasterize(&self, pts: &[[f32; 2]]) -> Vec<f32> {
        let mut img = vec![0.0f32; self.m * self.m];
        for &p in pts {
            if let Some((i, j)) = self.pixel_of(p) {
                img[self.idx(i, j)] += 1.0;
            }
        }
        img
    }

    /// Separable Gaussian blur with `sigma_mm`, "nearest" edge handling.
    pub fn blur(&self, img: &[f32], sigma_mm: f32) -> Vec<f32> {
        let m = self.m;
        let s = sigma_mm / self.px_mm;
        if s <= 1e-6 {
            return img.to_vec();
        }
        let r = (3.0 * s).ceil() as i64;
        let kernel: Vec<f32> = (-r..=r)
            .map(|k| (-(k * k) as f32 / (2.0 * s * s)).exp())
            .collect();
        let ksum: f32 = kernel.iter().sum();
        let kernel: Vec<f32> = kernel.iter().map(|v| v / ksum).collect();
        let mut tmp = vec![0.0f32; m * m];
        for i in 0..m {
            for j in 0..m {
                let mut acc = 0.0;
                for (ki, kv) in kernel.iter().enumerate() {
                    let jj = (j as i64 + ki as i64 - r).clamp(0, m as i64 - 1) as usize;
                    acc += kv * img[i * m + jj];
                }
                tmp[i * m + j] = acc;
            }
        }
        let mut out = vec![0.0f32; m * m];
        for i in 0..m {
            for j in 0..m {
                let mut acc = 0.0;
                for (ki, kv) in kernel.iter().enumerate() {
                    let ii = (i as i64 + ki as i64 - r).clamp(0, m as i64 - 1) as usize;
                    acc += kv * tmp[ii * m + j];
                }
                out[i * m + j] = acc;
            }
        }
        out
    }

    /// Value of the nearest pixel at an in-plane point (0 outside the grid).
    pub fn sample(&self, img: &[f32], p: [f32; 2]) -> f32 {
        self.pixel_of(p)
            .map(|(i, j)| img[self.idx(i, j)])
            .unwrap_or(0.0)
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct SuperellipseFit {
    /// Centre of the support in the slice frame, mm.
    pub cx: f32,
    pub cy: f32,
    /// Semi-axes, mm (a ≥ b).
    pub a: f32,
    pub b: f32,
    /// Orientation of the major axis in the slice frame, radians in [0, π).
    pub theta: f32,
    /// Superellipse exponent (2 = ellipse, → ∞ rectangle).
    pub n: f32,
    /// Support area, mm².
    pub area: f32,
    /// Intersection over union of the fitted shape with the support.
    pub iou: f32,
    /// RMS residual of the normalised radial fit.
    pub radial_rms: f32,
}

const N_BINS: usize = 18;
const N_GRID: usize = 80;

fn r_model(phi: f32, n: f32) -> f32 {
    (phi.cos().abs().powf(n) + phi.sin().abs().powf(n)).powf(-1.0 / n)
}

/// 8-connected component of the supra-threshold pixels containing `seed`.
fn flood(grid: &SliceGrid, sup: &[bool], seed: (usize, usize)) -> Vec<bool> {
    let m = grid.m;
    let mut reg = vec![false; m * m];
    let mut stack = vec![seed];
    reg[grid.idx(seed.0, seed.1)] = true;
    while let Some((i, j)) = stack.pop() {
        for di in -1i64..=1 {
            for dj in -1i64..=1 {
                if di == 0 && dj == 0 {
                    continue;
                }
                let (ii, jj) = (i as i64 + di, j as i64 + dj);
                if ii < 0 || jj < 0 || ii >= m as i64 || jj >= m as i64 {
                    continue;
                }
                let k = grid.idx(ii as usize, jj as usize);
                if sup[k] && !reg[k] {
                    reg[k] = true;
                    stack.push((ii as usize, jj as usize));
                }
            }
        }
    }
    reg
}

/// Fit the supra-threshold component of `img` (blurred density on `grid`)
/// that contains the slice centre (or the nearest support pixel within
/// 3 mm). `None` when the support is empty or too small.
pub fn fit_superellipse(grid: &SliceGrid, img: &[f32], thr: f32) -> Option<SuperellipseFit> {
    let m = grid.m;
    let sup: Vec<bool> = img.iter().map(|&v| v >= thr).collect();
    if !sup.iter().any(|&s| s) {
        return None;
    }
    let c = (m - 1) / 2;
    let seed = if sup[grid.idx(c, c)] {
        (c, c)
    } else {
        let mut best: Option<(f32, (usize, usize))> = None;
        for i in 0..m {
            for j in 0..m {
                if sup[grid.idx(i, j)] {
                    let d = grid.coord(i).hypot(grid.coord(j));
                    if best.map(|(bd, _)| d < bd).unwrap_or(true) {
                        best = Some((d, (i, j)));
                    }
                }
            }
        }
        let (d, s) = best?;
        if d > 3.0 {
            return None;
        }
        s
    };
    let reg = flood(grid, &sup, seed);
    let px = grid.px_mm;
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    for i in 0..m {
        for j in 0..m {
            if reg[grid.idx(i, j)] {
                xs.push(grid.coord(i));
                ys.push(grid.coord(j));
            }
        }
    }
    let np = xs.len();
    if np < 4 {
        return None;
    }
    let area = np as f32 * px * px;
    let cx = xs.iter().sum::<f32>() / np as f32;
    let cy = ys.iter().sum::<f32>() / np as f32;
    let (mut sxx, mut sxy, mut syy) = (0.0f64, 0.0f64, 0.0f64);
    for k in 0..np {
        let dx = (xs[k] - cx) as f64;
        let dy = (ys[k] - cy) as f64;
        sxx += dx * dx;
        sxy += dx * dy;
        syy += dy * dy;
    }
    sxx /= np as f64;
    sxy /= np as f64;
    syy /= np as f64;
    let tr = sxx + syy;
    let det = sxx * syy - sxy * sxy;
    let disc = (tr * tr / 4.0 - det).max(0.0).sqrt();
    let mu1 = (tr / 2.0 + disc).max(1e-6);
    let mu2 = (tr / 2.0 - disc).max(1e-6);
    // Major eigenvector.
    let (ex, ey) = if sxy.abs() > 1e-12 {
        (mu1 - syy, sxy)
    } else if sxx >= syy {
        (1.0, 0.0)
    } else {
        (0.0, 1.0)
    };
    let theta = ((ey.atan2(ex) as f32) % PI + PI) % PI;
    let a0 = 2.0 * (mu1 as f32).sqrt();
    let b0 = 2.0 * (mu2 as f32).sqrt();
    let (ct, st) = (theta.cos(), theta.sin());
    let mut rmeas = [0.0f32; N_BINS];
    for k in 0..np {
        let dx = xs[k] - cx;
        let dy = ys[k] - cy;
        let u = (dx * ct + dy * st) / a0;
        let v = (-dx * st + dy * ct) / b0;
        let phi = v.abs().atan2(u.abs());
        let corr = 0.5 * px * ((phi.cos() / a0).powi(2) + (phi.sin() / b0).powi(2)).sqrt();
        let rho = u.hypot(v) + corr;
        let bin = ((phi / (PI / 2.0) * N_BINS as f32) as usize).min(N_BINS - 1);
        if rho > rmeas[bin] {
            rmeas[bin] = rho;
        }
    }
    let ok: Vec<usize> = (0..N_BINS).filter(|&b| rmeas[b] > 0.0).collect();
    if ok.len() < 6 {
        return None;
    }
    let phic: Vec<f32> = ok
        .iter()
        .map(|&b| (b as f32 + 0.5) * (PI / 2.0) / N_BINS as f32)
        .collect();
    let rm_meas: Vec<f32> = ok.iter().map(|&b| rmeas[b]).collect();
    let sum_r2: f32 = rm_meas.iter().map(|r| r * r).sum();
    let mut best: Option<(f32, f32, f32)> = None;
    for g in 0..N_GRID {
        let n = (20.0f32).ln() * g as f32 / (N_GRID - 1) as f32;
        let n = n.exp();
        let rm: Vec<f32> = phic.iter().map(|&p| r_model(p, n)).collect();
        let s = rm_meas.iter().zip(&rm).map(|(r, m)| r * m).sum::<f32>() / sum_r2;
        let res: f32 = rm_meas
            .iter()
            .zip(&rm)
            .map(|(r, m)| (s * r - m).powi(2))
            .sum();
        if best.map(|(br, _, _)| res < br).unwrap_or(true) {
            best = Some((res, n, s));
        }
    }
    let (res, n, s) = best?;
    let a = a0 / s;
    let b = b0 / s;
    // IoU of the fitted superellipse with the support.
    let mut inter = 0usize;
    let mut union = 0usize;
    for i in 0..m {
        let x = grid.coord(i) - cx;
        for j in 0..m {
            let y = grid.coord(j) - cy;
            let u = (x * ct + y * st) / a;
            let v = (-x * st + y * ct) / b;
            let inside = u.abs().powf(n) + v.abs().powf(n) <= 1.0;
            let r = reg[grid.idx(i, j)];
            if inside && r {
                inter += 1;
            }
            if inside || r {
                union += 1;
            }
        }
    }
    Some(SuperellipseFit {
        cx,
        cy,
        a,
        b,
        theta,
        n,
        area,
        iou: inter as f32 / union.max(1) as f32,
        radial_rms: (res / ok.len() as f32).sqrt(),
    })
}

/// Fill NaNs by linear interpolation in `x` (constant extrapolation).
pub fn fill_nan(x: &[f32], y: &[f32]) -> Vec<f32> {
    let idx: Vec<usize> = (0..y.len()).filter(|&i| y[i].is_finite()).collect();
    if idx.is_empty() {
        return y.to_vec();
    }
    let mut out = y.to_vec();
    for i in 0..y.len() {
        if y[i].is_finite() {
            continue;
        }
        let pos = idx.partition_point(|&k| k < i);
        out[i] = if pos == 0 {
            y[idx[0]]
        } else if pos == idx.len() {
            y[idx[idx.len() - 1]]
        } else {
            let (k0, k1) = (idx[pos - 1], idx[pos]);
            let t = if x[k1] > x[k0] {
                (x[i] - x[k0]) / (x[k1] - x[k0])
            } else {
                0.5
            };
            y[k0] + t * (y[k1] - y[k0])
        };
    }
    out
}

/// Unwrap an axis angle with period π so consecutive values differ by < π/2.
pub fn unwrap_pi(theta: &[f32]) -> Vec<f32> {
    let mut out = theta.to_vec();
    let mut last: Option<f32> = None;
    for v in out.iter_mut() {
        if !v.is_finite() {
            continue;
        }
        if let Some(l) = last {
            let d = *v - l;
            *v -= PI * (d / PI).round();
        }
        last = Some(*v);
    }
    out
}

/// Solve a small dense linear system by Gaussian elimination with partial
/// pivoting. Returns None when singular.
fn solve(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let n = b.len();
    for c in 0..n {
        let p = (c..n).max_by(|&i, &j| a[i][c].abs().partial_cmp(&a[j][c].abs()).unwrap())?;
        if a[p][c].abs() < 1e-12 {
            return None;
        }
        a.swap(c, p);
        b.swap(c, p);
        for r in c + 1..n {
            let f = a[r][c] / a[c][c];
            let (top, rest) = a.split_at_mut(c + 1);
            let pivot = &top[c];
            for (x, y) in rest[r - c - 1].iter_mut().zip(pivot.iter()).skip(c) {
                *x -= f * y;
            }
            b[r] -= f * b[c];
        }
    }
    let mut x = vec![0.0; n];
    for c in (0..n).rev() {
        let mut s = b[c];
        for k in c + 1..n {
            s -= a[c][k] * x[k];
        }
        x[c] = s / a[c][c];
    }
    Some(x)
}

/// Savitzky–Golay smoothing on an irregular abscissa: at every sample a
/// polynomial of degree `order` is fitted by least squares to the `window`
/// nearest samples (the window is shifted, not truncated, at the ends) and
/// evaluated at the sample. NaNs are interpolated first. Series shorter
/// than 4 are returned as they are.
pub fn savgol(x: &[f32], y: &[f32], window: usize, order: usize) -> Vec<f32> {
    let n = y.len();
    let y = fill_nan(x, y);
    if n < 4 {
        return y;
    }
    let window = window.max(order + 2).min(n);
    let order = order.min(window - 1);
    let mut out = vec![0.0f32; n];
    for i in 0..n {
        let lo = (i as i64 - (window / 2) as i64).clamp(0, (n - window) as i64) as usize;
        let hi = lo + window;
        let xi = x[i] as f64;
        // Normal equations for a polynomial in (x - xi); the value at xi is c0.
        let mut ata = vec![vec![0.0f64; order + 1]; order + 1];
        let mut atb = vec![0.0f64; order + 1];
        for k in lo..hi {
            let dx = x[k] as f64 - xi;
            let mut pw = vec![1.0f64; order + 1];
            for p in 1..=order {
                pw[p] = pw[p - 1] * dx;
            }
            for p in 0..=order {
                for q in 0..=order {
                    ata[p][q] += pw[p] * pw[q];
                }
                atb[p] += pw[p] * y[k] as f64;
            }
        }
        out[i] = match solve(ata, atb) {
            Some(c) => c[0] as f32,
            None => y[i],
        };
    }
    out
}

/// Resample a profile given at abscissae `x` to `k` evenly spaced samples
/// over [x[0], x[last]] by linear interpolation.
pub fn resample_profile(x: &[f32], y: &[f32], k: usize) -> Vec<f32> {
    let n = x.len();
    if n == 0 {
        return vec![f32::NAN; k];
    }
    if n == 1 {
        return vec![y[0]; k];
    }
    if x[n - 1] < x[0] {
        // Descending abscissa (a start-side edge): resample on the reversed
        // series and reverse back, so sample 0 stays at x[0].
        let xr: Vec<f32> = x.iter().rev().copied().collect();
        let yr: Vec<f32> = y.iter().rev().copied().collect();
        let mut out = resample_profile(&xr, &yr, k);
        out.reverse();
        return out;
    }
    let y = fill_nan(x, y);
    (0..k)
        .map(|i| {
            let s = x[0] + (x[n - 1] - x[0]) * i as f32 / (k - 1).max(1) as f32;
            let j = x.partition_point(|&v| v < s).clamp(1, n - 1);
            let (x0, x1) = (x[j - 1], x[j]);
            let t = if x1 > x0 {
                ((s - x0) / (x1 - x0)).clamp(0.0, 1.0)
            } else {
                0.0
            };
            y[j - 1] + t * (y[j] - y[j - 1])
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ellipse_img(grid: &SliceGrid, a: f32, b: f32, theta: f32, n: f32) -> Vec<f32> {
        let (ct, st) = (theta.cos(), theta.sin());
        let mut img = vec![0.0f32; grid.m * grid.m];
        for i in 0..grid.m {
            for j in 0..grid.m {
                let x = grid.coord(i);
                let y = grid.coord(j);
                let u = (x * ct + y * st) / a;
                let v = (-x * st + y * ct) / b;
                if u.abs().powf(n) + v.abs().powf(n) <= 1.0 {
                    img[grid.idx(i, j)] = 1.0;
                }
            }
        }
        img
    }

    #[test]
    fn recovers_ellipse_and_rectangle() {
        let grid = SliceGrid::new(25.0, 0.5);
        let img = ellipse_img(&grid, 10.0, 4.0, 0.4, 2.0);
        let f = fit_superellipse(&grid, &img, 0.5).unwrap();
        assert!((f.a - 10.0).abs() < 0.6, "a {}", f.a);
        assert!((f.b - 4.0).abs() < 0.5, "b {}", f.b);
        assert!((f.theta - 0.4).abs() < 0.05, "theta {}", f.theta);
        assert!(f.n > 1.6 && f.n < 2.6, "n {}", f.n);
        assert!(f.iou > 0.9);
        let img = ellipse_img(&grid, 10.0, 4.0, 0.0, 8.0);
        let f = fit_superellipse(&grid, &img, 0.5).unwrap();
        assert!(f.n > 4.0, "rectangle n {}", f.n);
        assert!(
            (f.a - 10.0).abs() < 1.0 && (f.b - 4.0).abs() < 0.7,
            "a {} b {}",
            f.a,
            f.b
        );
    }

    #[test]
    fn savgol_preserves_a_cubic() {
        let x: Vec<f32> = (0..30).map(|i| i as f32).collect();
        let y: Vec<f32> = x
            .iter()
            .map(|v| 0.01 * v * v * v - 0.3 * v * v + 2.0 * v + 1.0)
            .collect();
        let s = savgol(&x, &y, 9, 3);
        for (a, b) in y.iter().zip(&s) {
            assert!((a - b).abs() < 1e-2, "{a} vs {b}");
        }
        let r = resample_profile(&x, &y, 20);
        assert_eq!(r.len(), 20);
        assert!((r[0] - y[0]).abs() < 1e-4 && (r[19] - y[29]).abs() < 1e-3);
        let xd: Vec<f32> = x.iter().rev().copied().collect();
        let rd = resample_profile(&xd, &y, 20);
        assert!(
            (rd[0] - y[0]).abs() < 1e-4 && (rd[19] - y[29]).abs() < 1e-3,
            "descending abscissa {rd:?}"
        );
    }
}
