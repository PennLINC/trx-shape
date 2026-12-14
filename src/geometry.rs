//! Small 3-D vector helpers and streamline resampling.

pub type P3 = [f32; 3];

#[inline]
pub fn sub(a: P3, b: P3) -> P3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
#[inline]
pub fn add(a: P3, b: P3) -> P3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
#[inline]
pub fn scale(a: P3, s: f32) -> P3 {
    [a[0] * s, a[1] * s, a[2] * s]
}
#[inline]
pub fn dot(a: P3, b: P3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
#[inline]
pub fn cross(a: P3, b: P3) -> P3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
#[inline]
pub fn norm(a: P3) -> f32 {
    dot(a, a).sqrt()
}
#[inline]
pub fn dist(a: P3, b: P3) -> f32 {
    norm(sub(a, b))
}
#[inline]
pub fn normalize(a: P3) -> P3 {
    let n = norm(a);
    if n > 1e-12 {
        scale(a, 1.0 / n)
    } else {
        [0.0, 0.0, 0.0]
    }
}

/// Polyline length in mm.
pub fn length(sl: &[P3]) -> f32 {
    sl.windows(2).map(|w| dist(w[0], w[1])).sum()
}

/// Cumulative arc length at every vertex (first entry is 0).
pub fn cumulative_arc(sl: &[P3]) -> Vec<f32> {
    let mut out = Vec::with_capacity(sl.len());
    let mut acc = 0.0f32;
    out.push(0.0);
    for w in sl.windows(2) {
        acc += dist(w[0], w[1]);
        out.push(acc);
    }
    out
}

/// Resample a polyline to `n` points equally spaced in arc length.
/// Degenerate (single-point or zero-length) inputs are repeated.
pub fn resample(sl: &[P3], n: usize) -> Vec<P3> {
    assert!(n >= 2, "resample needs n >= 2");
    if sl.is_empty() {
        return Vec::new();
    }
    let arc = cumulative_arc(sl);
    let total = *arc.last().unwrap();
    if sl.len() < 2 || total <= 0.0 {
        return vec![sl[0]; n];
    }
    let mut out = Vec::with_capacity(n);
    let mut j = 0usize;
    for i in 0..n {
        let s = total * i as f32 / (n - 1) as f32;
        while j + 1 < arc.len() - 1 && arc[j + 1] < s {
            j += 1;
        }
        let seg = arc[j + 1] - arc[j];
        let t = if seg > 0.0 {
            ((s - arc[j]) / seg).clamp(0.0, 1.0)
        } else {
            0.0
        };
        out.push(add(sl[j], scale(sub(sl[j + 1], sl[j]), t)));
    }
    out
}

/// Resample a polyline to a fixed step (mm). The last point is always kept,
/// so the final segment may be shorter than `step`.
pub fn resample_step(sl: &[P3], step: f32) -> Vec<P3> {
    if sl.len() < 2 {
        return sl.to_vec();
    }
    let total = length(sl);
    if total <= 0.0 {
        return vec![sl[0]];
    }
    let n = ((total / step).floor() as usize + 1).max(2);
    // Use exact arc-length positions k*step, then append the endpoint.
    let arc = cumulative_arc(sl);
    let mut out = Vec::with_capacity(n + 1);
    let mut j = 0usize;
    for i in 0..n {
        let s = (i as f32 * step).min(total);
        while j + 1 < arc.len() - 1 && arc[j + 1] < s {
            j += 1;
        }
        let seg = arc[j + 1] - arc[j];
        let t = if seg > 0.0 {
            ((s - arc[j]) / seg).clamp(0.0, 1.0)
        } else {
            0.0
        };
        out.push(add(sl[j], scale(sub(sl[j + 1], sl[j]), t)));
    }
    let last = *sl.last().unwrap();
    if dist(*out.last().unwrap(), last) > 1e-4 {
        out.push(last);
    }
    out
}

/// Unit tangents of a polyline by central differences (one-sided at ends).
pub fn tangents(sl: &[P3]) -> Vec<P3> {
    let n = sl.len();
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let a = if i == 0 { sl[0] } else { sl[i - 1] };
        let b = if i + 1 == n { sl[n - 1] } else { sl[i + 1] };
        out.push(normalize(sub(b, a)));
    }
    out
}

/// Orthonormal frame (u, v) perpendicular to unit tangent `t`. The frame is
/// chosen deterministically from the world axis least aligned with `t`, so
/// the result does not depend on streamline ordering.
pub fn perpendicular_frame(t: P3) -> (P3, P3) {
    let ax = [t[0].abs(), t[1].abs(), t[2].abs()];
    let a: P3 = if ax[0] <= ax[1] && ax[0] <= ax[2] {
        [1.0, 0.0, 0.0]
    } else if ax[1] <= ax[2] {
        [0.0, 1.0, 0.0]
    } else {
        [0.0, 0.0, 1.0]
    };
    let u = normalize(cross(t, a));
    let v = normalize(cross(t, u));
    (u, v)
}

/// Mean of a set of points.
pub fn mean(points: &[P3]) -> P3 {
    if points.is_empty() {
        return [f32::NAN; 3];
    }
    let mut s = [0.0f64; 3];
    for p in points {
        s[0] += p[0] as f64;
        s[1] += p[1] as f64;
        s[2] += p[2] as f64;
    }
    let n = points.len() as f64;
    [(s[0] / n) as f32, (s[1] / n) as f32, (s[2] / n) as f32]
}

/// Symmetric minimum-average-direct-flip distance between two equal-length
/// resampled streamlines (Garyfallidis et al. 2012). Returns (mdf, flipped).
pub fn mdf(a: &[P3], b: &[P3]) -> (f32, bool) {
    let n = a.len().min(b.len());
    if n == 0 {
        return (f32::INFINITY, false);
    }
    let mut d = 0.0f32;
    let mut f = 0.0f32;
    for i in 0..n {
        d += dist(a[i], b[i]);
        f += dist(a[i], b[n - 1 - i]);
    }
    d /= n as f32;
    f /= n as f32;
    if f < d {
        (f, true)
    } else {
        (d, false)
    }
}

/// Area of the convex hull of 2-D points (Andrew's monotone chain).
pub fn convex_hull_area(points: &[[f32; 2]]) -> f32 {
    if points.len() < 3 {
        return 0.0;
    }
    let mut pts: Vec<[f64; 2]> = points.iter().map(|p| [p[0] as f64, p[1] as f64]).collect();
    pts.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    pts.dedup();
    if pts.len() < 3 {
        return 0.0;
    }
    let cross2 = |o: [f64; 2], a: [f64; 2], b: [f64; 2]| {
        (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    };
    let mut lower: Vec<[f64; 2]> = Vec::new();
    for &p in &pts {
        while lower.len() >= 2 && cross2(lower[lower.len() - 2], lower[lower.len() - 1], p) <= 0.0 {
            lower.pop();
        }
        lower.push(p);
    }
    let mut upper: Vec<[f64; 2]> = Vec::new();
    for &p in pts.iter().rev() {
        while upper.len() >= 2 && cross2(upper[upper.len() - 2], upper[upper.len() - 1], p) <= 0.0 {
            upper.pop();
        }
        upper.push(p);
    }
    lower.pop();
    upper.pop();
    let hull: Vec<[f64; 2]> = lower.into_iter().chain(upper).collect();
    let mut area = 0.0f64;
    for i in 0..hull.len() {
        let a = hull[i];
        let b = hull[(i + 1) % hull.len()];
        area += a[0] * b[1] - b[0] * a[1];
    }
    (area.abs() * 0.5) as f32
}

/// Number of occupied cells of a fixed 2-D grid (cell edge `cell` mm) times
/// the cell area. Cells are anchored at the origin of the local frame, so the
/// result is independent of point ordering.
pub fn raster_area_2d(points: &[[f32; 2]], cell: f32) -> f32 {
    let mut cells = std::collections::HashSet::<(i32, i32)>::new();
    for p in points {
        cells.insert(((p[0] / cell).floor() as i32, (p[1] / cell).floor() as i32));
    }
    cells.len() as f32 * cell * cell
}

/// 2-D PCA of points about their mean: returns (sigma_major, sigma_minor,
/// rms_spread) where sigma are the square roots of the covariance eigenvalues.
pub fn pca_2d(points: &[[f32; 2]]) -> (f32, f32, f32) {
    let n = points.len();
    if n < 2 {
        return (0.0, 0.0, 0.0);
    }
    let (mut mx, mut my) = (0.0f64, 0.0f64);
    for p in points {
        mx += p[0] as f64;
        my += p[1] as f64;
    }
    mx /= n as f64;
    my /= n as f64;
    let (mut sxx, mut sxy, mut syy, mut rms) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for p in points {
        let dx = p[0] as f64 - mx;
        let dy = p[1] as f64 - my;
        sxx += dx * dx;
        sxy += dx * dy;
        syy += dy * dy;
        rms += dx * dx + dy * dy;
    }
    sxx /= n as f64;
    sxy /= n as f64;
    syy /= n as f64;
    rms = (rms / n as f64).sqrt();
    let tr = sxx + syy;
    let det = sxx * syy - sxy * sxy;
    let disc = (tr * tr / 4.0 - det).max(0.0).sqrt();
    let l1 = (tr / 2.0 + disc).max(0.0);
    let l2 = (tr / 2.0 - disc).max(0.0);
    (l1.sqrt() as f32, l2.sqrt() as f32, rms as f32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resample_preserves_endpoints_and_spacing() {
        let sl = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [3.0, 1.0, 0.0],
        ];
        let r = resample(&sl, 9);
        assert_eq!(r.len(), 9);
        assert!(dist(r[0], sl[0]) < 1e-6);
        assert!(dist(r[8], sl[3]) < 1e-6);
        let step = length(&sl) / 8.0;
        for w in r.windows(2) {
            assert!((dist(w[0], w[1]) - step).abs() < 1e-4);
        }
    }

    #[test]
    fn resample_step_keeps_last() {
        let sl = vec![[0.0, 0.0, 0.0], [10.3, 0.0, 0.0]];
        let r = resample_step(&sl, 1.0);
        assert!((r.last().unwrap()[0] - 10.3).abs() < 1e-6);
        assert_eq!(r.len(), 12);
    }

    #[test]
    fn hull_area_square() {
        let pts = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.5, 0.5]];
        assert!((convex_hull_area(&pts) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn mdf_detects_flip() {
        let a = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]];
        let b: Vec<P3> = a.iter().rev().copied().collect();
        let (d, flipped) = mdf(&a, &b);
        assert!(flipped);
        assert!(d < 1e-6);
    }
}
