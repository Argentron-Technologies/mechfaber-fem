// mechfaber-fem: MechFaber's finite element engine
// Copyright (c) 2026-27 Argentron Technologies Private Limited,
// to the extent copyright applies.
// SPDX-License-Identifier: AGPL-3.0-only
//
// This file is part of mechfaber-fem, which is free software: you can redistribute it
// and/or modify it under the terms of the GNU Affero General Public License, version 3
// only, as published by the Free Software Foundation. It is distributed WITHOUT ANY
// WARRANTY; see the file LICENSE for more details.
//
// Alternatively, this file may be used under the terms of a written commercial licence
// agreement with Argentron Technologies Private Limited. See the file NOTICE.

//! Shape functions and quadrature of the 10-node tetrahedron and the 6-node triangle.
//!
//! Node order (FieldCraft's and the model's): corners 0..3, then the mid-edge nodes of the edges
//! 01, 12, 20, 03, 13, 23. Barycentric coordinates l = (l0, l1, l2, l3) with
//! (xi, eta, zeta) = (l1, l2, l3).

pub type P = [f64; 3];

pub const TET10_EDGES: [(usize, usize); 6] = [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)];

/// The 4-point rule of degree 2 (exact for a straight 10-node tetrahedron's stiffness), weights
/// summing to the reference volume 1/6.
pub fn tet4pt() -> [([f64; 4], f64); 4] {
    let (a, b) = (0.585_410_196_624_968_5, 0.138_196_601_125_010_5);
    let w = 1.0 / 24.0;
    [([a, b, b, b], w), ([b, a, b, b], w), ([b, b, a, b], w), ([b, b, b, a], w)]
}

/// Keast's 11-point rule (degree 4) as barycentric points: MFEM's order-4 tetrahedron rule,
/// where the earlier solver reads von Mises.
pub fn keast11() -> Vec<[f64; 4]> {
    let mut pts = vec![[0.25; 4]];
    let (a, b) = (1.0 / 14.0, 11.0 / 14.0);
    for i in 0..4 {
        let mut p = [a; 4];
        p[i] = b;
        pts.push(p);
    }
    let (a, b) = (0.399_403_576_166_799_2, 0.100_596_423_833_200_8);
    for (i, j) in [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)] {
        let mut p = [b; 4];
        p[i] = a;
        p[j] = a;
        pts.push(p);
    }
    pts
}

/// Keast's 11-point weights (reference volume 1/6), in keast11's order.
pub fn keast11_weights() -> [f64; 11] {
    let (w0, w1, w2) = (-74.0 / 5625.0, 343.0 / 45000.0, 56.0 / 2250.0);
    [w0, w1, w1, w1, w1, w2, w2, w2, w2, w2, w2]
}

/// Many weighted points of the tetrahedron (barycentric) gathered onto Keast's eleven, with the same
/// integral of every quadratic: a straight 10-node element's stiffness is the same to the last digit.
/// The weights are the least that do it, and some are negative.
pub fn gathered(points: &[([f64; 4], f64)]) -> Vec<([f64; 4], f64)> {
    // the ten products of two barycentric coordinates span the quadratics
    let basis = |l: &[f64; 4]| -> [f64; 10] {
        let mut b = [0.0; 10];
        let mut k = 0;
        for i in 0..4 {
            for j in i..4 {
                b[k] = l[i] * l[j];
                k += 1;
            }
        }
        b
    };
    static AT: std::sync::OnceLock<(Vec<[f64; 4]>, Vec<[f64; 10]>)> = std::sync::OnceLock::new();
    // V (11 points x 10 products) and V (V'V)^-1, which turns ten moments into eleven weights
    let (at, turn) = AT.get_or_init(|| {
        let at = keast11();
        let v: Vec<[f64; 10]> = at.iter().map(basis).collect();
        let mut a = [[0.0f64; 20]; 10];
        for i in 0..10 {
            for j in 0..10 {
                a[i][j] = v.iter().map(|r| r[i] * r[j]).sum();
            }
            a[i][10 + i] = 1.0;
        }
        for c in 0..10 {
            let p = (c..10).max_by(|&p, &q| a[p][c].abs().total_cmp(&a[q][c].abs())).unwrap_or(c);
            a.swap(c, p);
            let d = a[c][c];
            a[c].iter_mut().for_each(|x| *x /= d);
            let row = a[c];
            for (r, line) in a.iter_mut().enumerate() {
                if r != c {
                    let f = line[c];
                    line.iter_mut().zip(&row).for_each(|(x, y)| *x -= f * y);
                }
            }
        }
        let turn = v.iter().map(|r| std::array::from_fn(|j| (0..10).map(|i| r[i] * a[i][10 + j]).sum())).collect();
        (at, turn)
    });
    let mut m = [0.0; 10];
    for (l, w) in points {
        m.iter_mut().zip(basis(l)).for_each(|(m, b)| *m += w * b);
    }
    at.iter().zip(turn).map(|(l, t)| (*l, t.iter().zip(&m).map(|(a, b)| a * b).sum())).collect()
}

#[cfg(test)]
mod gathered_tests {
    use super::*;

    #[test]
    fn it_keeps_the_integral_of_every_quadratic() {
        // half the tetrahedron ten times stiffer than the rest
        let from: Vec<([f64; 4], f64)> = tet4pt().iter().chain(&tet4pt()).enumerate().map(|(k, (l, w))| ([0.9 * l[0] + 0.1 * l[1], 0.9 * l[1] + 0.1 * l[0], l[2], l[3]], w * if k % 3 == 0 { 1.0 } else { 0.1 })).collect();
        let to = gathered(&from);
        assert_eq!(to.len(), 11);
        for f in [|_: &[f64; 4]| 1.0, |l: &[f64; 4]| l[1], |l: &[f64; 4]| l[0] * l[2], |l: &[f64; 4]| (l[1] - 0.3) * (l[3] + 2.0)] {
            let sum = |p: &[([f64; 4], f64)]| p.iter().map(|(l, w)| w * f(l)).sum::<f64>();
            assert!((sum(&from) - sum(&to)).abs() < 1e-13, "{} {}", sum(&from), sum(&to));
        }
    }
}

/// The 6-point rule of degree 4 on the triangle (Dunavant), barycentric, weights summing to 1.
pub fn tri6pt() -> [([f64; 3], f64); 6] {
    let (a, wa) = (0.445_948_490_915_965, 0.223_381_589_678_011);
    let (b, wb) = (0.091_576_213_509_771, 0.109_951_743_655_322);
    [
        ([1.0 - 2.0 * a, a, a], wa),
        ([a, 1.0 - 2.0 * a, a], wa),
        ([a, a, 1.0 - 2.0 * a], wa),
        ([1.0 - 2.0 * b, b, b], wb),
        ([b, 1.0 - 2.0 * b, b], wb),
        ([b, b, 1.0 - 2.0 * b], wb),
    ]
}

/// Shape functions and their derivatives in (xi, eta, zeta) at barycentric `l`.
pub fn tet10_shape(l: [f64; 4]) -> ([f64; 10], [[f64; 3]; 10]) {
    let dl = [[-1.0, -1.0, -1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let mut n = [0.0; 10];
    let mut dn = [[0.0; 3]; 10];
    for i in 0..4 {
        n[i] = l[i] * (2.0 * l[i] - 1.0);
        let d = 4.0 * l[i] - 1.0;
        for c in 0..3 {
            dn[i][c] = d * dl[i][c];
        }
    }
    for (k, &(i, j)) in TET10_EDGES.iter().enumerate() {
        n[4 + k] = 4.0 * l[i] * l[j];
        for c in 0..3 {
            dn[4 + k][c] = 4.0 * (l[j] * dl[i][c] + l[i] * dl[j][c]);
        }
    }
    (n, dn)
}

/// Physical gradients of the shape functions at `l`, the point, and det J. None when the map
/// is singular there.
pub fn tet10_gradients(x: &[P; 10], l: [f64; 4]) -> Option<([[f64; 3]; 10], P, f64)> {
    let (n, dn) = tet10_shape(l);
    let mut jm = [[0.0f64; 3]; 3]; // jm[r][c] = dx_r / dxi_c
    let mut p = [0.0; 3];
    for a in 0..10 {
        for r in 0..3 {
            p[r] += n[a] * x[a][r];
            for c in 0..3 {
                jm[r][c] += x[a][r] * dn[a][c];
            }
        }
    }
    let det = jm[0][0] * (jm[1][1] * jm[2][2] - jm[1][2] * jm[2][1]) - jm[0][1] * (jm[1][0] * jm[2][2] - jm[1][2] * jm[2][0])
        + jm[0][2] * (jm[1][0] * jm[2][1] - jm[1][1] * jm[2][0]);
    if !(det.abs() > 1e-300) {
        return None;
    }
    // ji[c][j] = dxi_c / dx_j (inverse of jm)
    let mut ji = [[0.0f64; 3]; 3];
    for c in 0..3 {
        for j in 0..3 {
            let (r1, r2) = ((c + 1) % 3, (c + 2) % 3);
            let (c1, c2) = ((j + 1) % 3, (j + 2) % 3);
            ji[c][j] = (jm[c1][r1] * jm[c2][r2] - jm[c1][r2] * jm[c2][r1]) / det;
        }
    }
    let mut g = [[0.0f64; 3]; 10];
    for a in 0..10 {
        for j in 0..3 {
            g[a][j] = dn[a][0] * ji[0][j] + dn[a][1] * ji[1][j] + dn[a][2] * ji[2][j];
        }
    }
    Some((g, p, det))
}

/// Sample points of the reference triangle (barycentric, weight as a fraction of the area): the
/// triangle cut into n x n, three interior points (degree 2) in each - exact for a flat 6-node
/// face's consistent loads, and fine enough to see where a patch's rim crosses a face.
pub fn triangle_samples(n: usize) -> Vec<([f64; 3], f64)> {
    let mut out = Vec::new();
    let h = 1.0 / n as f64;
    let rule = [[2.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0], [1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0], [1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0]];
    let w = 1.0 / (3.0 * (n * n) as f64);
    for i in 0..n {
        for j in 0..n - i {
            let (x, y) = (i as f64 * h, j as f64 * h);
            let mut tris = vec![[[x, y], [x + h, y], [x, y + h]]];
            if i + j + 1 < n {
                tris.push([[x + h, y], [x + h, y + h], [x, y + h]]);
            }
            for t in tris {
                for r in rule {
                    let xi = r[0] * t[0][0] + r[1] * t[1][0] + r[2] * t[2][0];
                    let eta = r[0] * t[0][1] + r[1] * t[1][1] + r[2] * t[2][1];
                    out.push(([1.0 - xi - eta, xi, eta], w));
                }
            }
        }
    }
    out
}

/// A 6-node triangle (corners, then mid-edges 01 12 20) at barycentric `l`: its shape functions,
/// the point, and the area scale |dX/dxi x dX/deta| (twice the area of a flat face).
pub fn tri6_at(x: &[P; 6], l: [f64; 3]) -> ([f64; 6], P, f64) {
    let [l0, l1, l2] = l;
    let n = [l0 * (2.0 * l0 - 1.0), l1 * (2.0 * l1 - 1.0), l2 * (2.0 * l2 - 1.0), 4.0 * l0 * l1, 4.0 * l1 * l2, 4.0 * l2 * l0];
    let dxi = [-(4.0 * l0 - 1.0), 4.0 * l1 - 1.0, 0.0, 4.0 * (l0 - l1), 4.0 * l2, -4.0 * l2];
    let deta = [-(4.0 * l0 - 1.0), 0.0, 4.0 * l2 - 1.0, -4.0 * l1, 4.0 * l1, 4.0 * (l0 - l2)];
    let mut p = [0.0; 3];
    let mut a = [0.0; 3];
    let mut b = [0.0; 3];
    for k in 0..6 {
        for c in 0..3 {
            p[c] += n[k] * x[k][c];
            a[c] += dxi[k] * x[k][c];
            b[c] += deta[k] * x[k][c];
        }
    }
    let cr = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    (n, p, (cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]).sqrt())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rules_integrate_volume() {
        let s4: f64 = tet4pt().iter().map(|(_, w)| w).sum();
        assert!((s4 - 1.0 / 6.0).abs() < 1e-15);
        assert_eq!(keast11().len(), 11);
        assert!((keast11_weights().iter().sum::<f64>() - 1.0 / 6.0).abs() < 1e-14);
        assert!((tri6pt().iter().map(|(_, w)| w).sum::<f64>() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn shape_functions_partition_unity() {
        let (n, dn) = tet10_shape([0.1, 0.2, 0.3, 0.4]);
        assert!((n.iter().sum::<f64>() - 1.0).abs() < 1e-14);
        for c in 0..3 {
            assert!(dn.iter().map(|d| d[c]).sum::<f64>().abs() < 1e-13);
        }
    }
}
