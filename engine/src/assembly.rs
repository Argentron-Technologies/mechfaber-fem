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

//! Matrices on 10-node tetrahedra, assembled straight into the lower triangle in compressed
//! columns that faer factors: no full matrix, no reduced copy.
//!
//! Unknowns are 3 per node (dof = 3 node + component). Every matrix shares one pattern (3 x 3
//! node blocks). A clamped dof is left out of every matrix; the stiffness then gets a diagonal
//! there (the mean free diagonal, so the scaling stays even) and the right-hand side a zero, so
//! the system holds the free unknowns' equations exactly. Mass and geometric stiffness stay zero
//! on clamped dofs (their modes sit at infinity or zero, out of the way).

use rayon::prelude::*;

use crate::quad::{P, keast11, keast11_weights, tet4pt, tet10_gradients, tet10_shape};

/// The lower triangle of a symmetric matrix in compressed columns, rows sorted.
#[derive(Clone)]
pub struct LowerCsc {
    pub n: usize,
    /// Unknowns per node: 3 (elasticity) or 1 (heat).
    pub bs: usize,
    pub col_ptr: Vec<usize>,
    pub row_idx: Vec<u32>,
    pub val: Vec<f64>,
    /// Per node, the nodes after it that it couples to, sorted.
    adj: std::sync::Arc<Vec<Vec<u32>>>,
}

impl LowerCsc {
    /// The pattern of `tets` over `nodes` nodes: node blocks of 3 x 3.
    #[cfg(test)]
    pub fn pattern(nodes: usize, tets: &[[u32; 10]]) -> LowerCsc {
        Self::pattern_bs(nodes, tets, 3)
    }

    /// The pattern with `bs` unknowns per node.
    pub fn pattern_bs(nodes: usize, tets: &[[u32; 10]], bs: usize) -> LowerCsc {
        Self::pattern_with(nodes, tets, bs, &[])
    }

    /// And with the nodes of each of `more` coupled to each other.
    pub fn pattern_with(nodes: usize, tets: &[[u32; 10]], bs: usize, more: &[Vec<u32>]) -> LowerCsc {
        let mut adj: Vec<Vec<u32>> = vec![Vec::new(); nodes];
        // (each thread takes a run of nodes and looks through every element for them)
        let each = nodes.div_ceil(rayon::current_num_threads()).max(1);
        adj.par_chunks_mut(each).enumerate().for_each(|(ci, own)| {
            let first = ci * each;
            for t in tets {
                for &b in t {
                    let Some(v) = (b as usize).checked_sub(first).and_then(|k| own.get_mut(k)) else { continue };
                    v.extend(t.iter().copied().filter(|&a| a > b));
                }
            }
            for t in more {
                for &b in t {
                    let Some(v) = (b as usize).checked_sub(first).and_then(|k| own.get_mut(k)) else { continue };
                    v.extend(t.iter().copied().filter(|&a| a > b));
                }
            }
            for v in own {
                v.sort_unstable();
                v.dedup();
                v.shrink_to_fit();
            }
        });
        let n = bs * nodes;
        let mut col_ptr = Vec::with_capacity(n + 1);
        col_ptr.push(0usize);
        for b in 0..nodes {
            for c in 0..bs {
                let len = (bs - c) + bs * adj[b].len();
                col_ptr.push(col_ptr.last().copied().unwrap_or(0) + len);
            }
        }
        let nnz = *col_ptr.last().unwrap_or(&0);
        let mut row_idx = vec![0u32; nnz];
        let cuts: Vec<usize> = (0..nodes).step_by(each).chain([nodes]).collect();
        Self::pieces(&col_ptr, bs, &cuts, &mut row_idx).into_par_iter().for_each(|(b0, b1, own)| {
            let mut at = own.iter_mut();
            let mut put = |r: usize| {
                if let Some(v) = at.next() {
                    *v = r as u32;
                }
            };
            for b in b0..b1 {
                for c in 0..bs {
                    (c..bs).for_each(|r| put(bs * b + r));
                    for &a in &adj[b] {
                        (0..bs).for_each(|r| put(bs * a as usize + r));
                    }
                }
            }
        });
        LowerCsc { n, bs, col_ptr, row_idx, val: vec![0.0; nnz], adj: std::sync::Arc::new(adj) }
    }

    /// `of`, one entry a stored value, cut at the columns of the nodes in `cuts` (ascending, the first
    /// 0): each piece with its first node and the one after its last.
    fn pieces<'a, T>(col_ptr: &[usize], bs: usize, cuts: &[usize], of: &'a mut [T]) -> Vec<(usize, usize, &'a mut [T])> {
        let mut rest = of;
        cuts.windows(2)
            .map(|w| {
                let (own, after) = std::mem::take(&mut rest).split_at_mut(col_ptr[bs * w[1]] - col_ptr[bs * w[0]]);
                rest = after;
                (w[0], w[1], own)
            })
            .collect()
    }

    /// Add the local matrices `ks` of `tets`, as `scatter` one after another does: the columns are
    /// shared out over the threads and each entry gets its elements' shares in the elements' order,
    /// so the sums are the same to the last bit.
    fn scatter_all(&mut self, tets: &[[u32; 10]], ks: &[Vec<f64>], fixed: &[bool]) {
        let (bs, nodes) = (self.bs, self.n / self.bs);
        let nd = bs * 10;
        // as many stored values to each thread
        let (threads, nnz) = (rayon::current_num_threads().max(1), self.val.len());
        let mut cuts: Vec<usize> = (0..=threads).map(|k| self.col_ptr.partition_point(|&p| p < k * nnz / threads).div_ceil(bs).min(nodes)).collect();
        cuts[threads] = nodes;
        cuts.dedup();
        let (adj, col_ptr) = (&self.adj, &self.col_ptr);
        Self::pieces(col_ptr, bs, &cuts, &mut self.val).into_par_iter().for_each(|(b0, b1, own)| {
            let base = col_ptr[bs * b0];
            for (t, k) in tets.iter().zip(ks) {
                for (j, &gj) in t.iter().enumerate() {
                    let b = gj as usize;
                    if b < b0 || b >= b1 {
                        continue;
                    }
                    for (i, &gi) in t.iter().enumerate().filter(|(_, gi)| **gi >= gj) {
                        let p = if gi == gj { 0 } else { adj[b].binary_search(&gi).unwrap_or(0) };
                        for c in 0..bs {
                            let col = bs * b + c;
                            if fixed[col] {
                                continue;
                            }
                            let start = col_ptr[col] - base;
                            for r in 0..bs {
                                if fixed[bs * gi as usize + r] || (gi == gj && r < c) {
                                    continue;
                                }
                                let s = if gi == gj { start + (r - c) } else { start + (bs - c) + bs * p + r };
                                own[s] += k[(bs * i + r) * nd + bs * j + c];
                            }
                        }
                    }
                }
            }
        });
    }

    /// The same pattern, zero values.
    pub fn zeros_like(&self) -> LowerCsc {
        LowerCsc { n: self.n, bs: self.bs, col_ptr: self.col_ptr.clone(), row_idx: self.row_idx.clone(), val: vec![0.0; self.val.len()], adj: self.adj.clone() }
    }

    /// Where (row dof 3a+r, column dof 3b+c) lives, for a >= b (and r >= c when a == b).
    #[inline]
    fn slot(&self, a: u32, r: usize, b: u32, c: usize) -> usize {
        let bs = self.bs;
        let start = self.col_ptr[bs * b as usize + c];
        if a == b {
            start + (r - c)
        } else {
            let p = self.adj[b as usize].binary_search(&a).unwrap_or(0);
            start + (bs - c) + bs * p + r
        }
    }

    /// Add a local matrix over `nodes` (dofs bs i + c, row-major, (bs n)^2), leaving out clamped dofs.
    pub fn scatter(&mut self, nodes: &[u32], k: &[f64], fixed: &[bool]) {
        let bs = self.bs;
        let nd = bs * nodes.len();
        for i in 0..nodes.len() {
            for j in 0..nodes.len() {
                let (gi, gj) = (nodes[i], nodes[j]);
                if gi < gj {
                    continue;
                }
                for c in 0..bs {
                    let col = bs * gj as usize + c;
                    if fixed[col] {
                        continue;
                    }
                    for r in 0..bs {
                        if gi == gj && r < c {
                            continue;
                        }
                        let row = bs * gi as usize + r;
                        if fixed[row] {
                            continue;
                        }
                        let s = self.slot(gi, r, gj, c);
                        self.val[s] += k[(bs * i + r) * nd + bs * j + c];
                    }
                }
            }
        }
    }

    /// The lifting of prescribed values: f[free row] -= k[row][fixed col] * value[col].
    pub fn lift(nodes: &[u32], k: &[f64], bs: usize, fixed: &[bool], value: &[f64], f: &mut [f64]) {
        let nd = bs * nodes.len();
        for i in 0..nodes.len() {
            for r in 0..bs {
                let row = bs * nodes[i] as usize + r;
                if fixed[row] {
                    continue;
                }
                for j in 0..nodes.len() {
                    for c in 0..bs {
                        let col = bs * nodes[j] as usize + c;
                        if fixed[col] {
                            f[row] -= k[(bs * i + r) * nd + bs * j + c] * value[col];
                        }
                    }
                }
            }
        }
    }

    /// [`Self::scatter`], and what the clamped dofs held at other than zero put on the free ones.
    pub fn scatter_held(&mut self, nodes: &[u32], k: &[f64], fixed: &[bool], held: &mut Option<Pushed>) {
        self.scatter(nodes, k, fixed);
        if let Some(h) = held {
            Self::lift(nodes, k, self.bs, fixed, h.at, h.on);
        }
    }

    /// A clamped dof's equation: its diagonal alone, at the mean free diagonal.
    pub fn clamp(&mut self, fixed: &[bool]) {
        let free: Vec<f64> = (0..self.n).filter(|d| !fixed[*d]).map(|d| self.val[self.col_ptr[d]]).collect();
        let mean = if free.is_empty() { 1.0 } else { free.iter().sum::<f64>() / free.len() as f64 };
        for d in 0..self.n {
            if fixed[d] {
                let s = self.col_ptr[d];
                self.val[s] = mean;
            }
        }
    }

    /// [`Self::sym_mul`] on all threads: the columns in eight runs, each with sums of its own, added in
    /// order (the same answer on any number of threads).
    pub fn sym_mul_wide(&self, x: &[f64], y: &mut [f64]) {
        const RUNS: usize = 8;
        let nnz = self.val.len();
        let cuts: Vec<usize> = (0..=RUNS).map(|k| if k == RUNS { self.n } else { self.col_ptr.partition_point(|&p| p < k * nnz / RUNS).min(self.n) }).collect();
        let sums: Vec<Vec<f64>> = cuts
            .par_windows(2)
            .map(|w| {
                let mut own = vec![0.0; self.n - w[0]];
                for j in w[0]..w[1] {
                    let xj = x[j];
                    let mut acc = 0.0;
                    for k in self.col_ptr[j]..self.col_ptr[j + 1] {
                        let (i, v) = (self.row_idx[k] as usize, self.val[k]);
                        if i == j {
                            acc += v * xj;
                        } else {
                            own[i - w[0]] += v * xj;
                            acc += v * x[i];
                        }
                    }
                    own[j - w[0]] += acc;
                }
                own
            })
            .collect();
        y.par_iter_mut().enumerate().for_each(|(i, yi)| *yi = sums.iter().zip(&cuts).filter(|(_, c)| **c <= i).map(|(s, c)| s[i - c]).sum());
    }

    /// y = A x for the symmetric matrix this triangle stands for.
    pub fn sym_mul(&self, x: &[f64], y: &mut [f64]) {
        y.iter_mut().for_each(|v| *v = 0.0);
        for j in 0..self.n {
            let (s, e) = (self.col_ptr[j], self.col_ptr[j + 1]);
            let xj = x[j];
            let mut acc = 0.0;
            for k in s..e {
                let i = self.row_idx[k] as usize;
                let v = self.val[k];
                if i == j {
                    acc += v * xj;
                } else {
                    y[i] += v * xj;
                    acc += v * x[i];
                }
            }
            y[j] += acc;
        }
    }
}

/// What the material is at a point: Lamé's parameters and the density (t/mm^3).
pub trait Material: Sync {
    fn at(&self, x: P) -> (f64, f64, f64);
    /// A material that is not the same in every direction: its whole elasticity at `x`
    /// (C[i][j][k][l] at ((i * 3 + j) * 3 + k) * 3 + l, the body's frame), used in place of
    /// `at`'s two constants. None: isotropic.
    fn tensor(&self, _x: P) -> Option<&[f64; 81]> {
        None
    }
    /// Integrate the stiffness at order 4 (a material that changes inside an element).
    fn varies(&self) -> bool;
    /// The points and weights to integrate this one element by, where a boundary runs through it.
    /// None: the rule all elements have.
    fn points(&self, _xe: &[P; 10]) -> Option<Vec<([f64; 4], f64)>> {
        None
    }
    /// The one part a whole element (its nodes, and where they are) lies in, where that is sure: asked once
    /// an element, so that [`Material::at_in`] need not find it again at every point.
    fn whole(&self, _t: &[u32; 10], _xe: &[P; 10]) -> Option<usize> {
        None
    }
    /// [`Material::at`] at a point of an element that lies in `part`.
    fn at_in(&self, _part: Option<usize>, x: P) -> (f64, f64, f64) {
        self.at(x)
    }
    /// [`Material::tensor`] at a point of an element that lies in `part`.
    fn tensor_in(&self, _part: Option<usize>, x: P) -> Option<&[f64; 81]> {
        self.tensor(x)
    }
}

fn rule(order4: bool) -> Vec<([f64; 4], f64)> {
    if order4 { keast11().into_iter().zip(keast11_weights()).collect() } else { tet4pt().to_vec() }
}

/// Assemble one kind of element matrix (30 x 30, row-major) over all elements, in rounds.
fn assemble_with(m: &mut LowerCsc, tets: &[[u32; 10]], fixed: &[bool], f: &(dyn Fn(usize, &[P; 10]) -> Result<Vec<f64>, String> + Sync), x: &[P]) -> Result<(), String> {
    const ROUND: usize = 8192;
    for (ri, round) in tets.chunks(ROUND).enumerate() {
        let ks: Vec<Vec<f64>> = round
            .par_iter()
            .enumerate()
            .map(|(i, t)| {
                let xe: [P; 10] = std::array::from_fn(|a| x[t[a] as usize]);
                f(ri * ROUND + i, &xe)
            })
            .collect::<Result<_, String>>()?;
        m.scatter_all(round, &ks, fixed);
    }
    Ok(())
}

/// The elastic stiffness.
pub fn stiffness(m: &mut LowerCsc, x: &[P], tets: &[[u32; 10]], mat: &dyn Material, fixed: &[bool]) -> Result<(), String> {
    let pts = rule(mat.varies());
    assemble_with(m, tets, fixed, &|e, xe| element(&pts, mat, &tets[e], xe).ok_or_else(|| format!("element {e} is degenerate")), x)?;
    m.clamp(fixed);
    Ok(())
}

/// Where the clamped dofs are held, and the loads what holds them there is added to.
pub struct Pushed<'a> {
    pub at: &'a [f64],
    pub on: &'a mut [f64],
}

/// What displacements held at other than zero put on the free unknowns: `f` less the stiffness between
/// them times `value`.
pub fn lift(f: &mut [f64], x: &[P], tets: &[[u32; 10]], mat: &dyn Material, fixed: &[bool], value: &[f64]) -> Result<(), String> {
    let pts = rule(mat.varies());
    let on: Vec<&[u32; 10]> = tets.iter().filter(|t| t.iter().any(|v| (0..3).any(|c| value[3 * *v as usize + c] != 0.0))).collect();
    let ks: Vec<Option<Vec<f64>>> = on.par_iter().map(|t| element(&pts, mat, t, &std::array::from_fn(|a| x[t[a] as usize]))).collect();
    for (t, k) in on.iter().zip(&ks) {
        LowerCsc::lift(&t[..], k.as_ref().ok_or("an element is degenerate")?, 3, fixed, value, f);
    }
    Ok(())
}

/// One element's stiffness (30 x 30, row-major); None: it is degenerate.
fn element(pts: &[([f64; 4], f64)], mat: &dyn Material, t: &[u32; 10], xe: &[P; 10]) -> Option<Vec<f64>> {
            let mut k = vec![0.0; 900];
            let own = mat.points(xe);
            let part = mat.whole(t, xe);
            for (l, w) in own.as_deref().unwrap_or(pts) {
                let (g, p, det) = tet10_gradients(xe, *l)?;
                let (lam, mu, _) = mat.at_in(part, p);
                let f = w * det.abs();
                if let Some(ct) = mat.tensor_in(part, p) {
                    for a in 0..10 {
                        for b in 0..10 {
                            let (ga, gb) = (g[a], g[b]);
                            for r in 0..3 {
                                for c in 0..3 {
                                    let mut v = 0.0;
                                    for i in 0..3 {
                                        for jx in 0..3 {
                                            v += ga[i] * ct[((r * 3 + i) * 3 + c) * 3 + jx] * gb[jx];
                                        }
                                    }
                                    k[(3 * a + r) * 30 + 3 * b + c] += f * v;
                                }
                            }
                        }
                    }
                    continue;
                }
                for a in 0..10 {
                    for b in 0..10 {
                        let (ga, gb) = (g[a], g[b]);
                        let dot = ga[0] * gb[0] + ga[1] * gb[1] + ga[2] * gb[2];
                        for r in 0..3 {
                            for c in 0..3 {
                                let mut v = lam * ga[r] * gb[c] + mu * ga[c] * gb[r];
                                if r == c {
                                    v += mu * dot;
                                }
                                k[(3 * a + r) * 30 + 3 * b + c] += f * v;
                            }
                        }
                    }
                }
            }
            Some(k)
}

/// The consistent mass, at order 4.
pub fn mass(m: &mut LowerCsc, x: &[P], tets: &[[u32; 10]], mat: &dyn Material, fixed: &[bool]) -> Result<(), String> {
    let pts = rule(true);
    assemble_with(
        m,
        tets,
        fixed,
        &|e, xe| {
            let mut k = vec![0.0; 900];
            let own = mat.points(xe);
            let part = mat.whole(&tets[e], xe);
            for (l, w) in own.as_ref().unwrap_or(&pts) {
                let (_, p, det) = tet10_gradients(xe, *l).ok_or_else(|| format!("element {e} is degenerate"))?;
                let (n, _) = tet10_shape(*l);
                let rho = mat.at_in(part, p).2;
                let f = w * det.abs() * rho;
                for a in 0..10 {
                    for b in 0..10 {
                        let v = f * n[a] * n[b];
                        for c in 0..3 {
                            k[(3 * a + c) * 30 + 3 * b + c] += v;
                        }
                    }
                }
            }
            Ok(k)
        },
        x,
    )
}

/// The geometric stiffness of the static stress: grad(v)' sigma grad(u) for each component, at
/// order 2 (the earlier solver's GeoStiffness).
pub fn geometric(m: &mut LowerCsc, x: &[P], tets: &[[u32; 10]], u: &[f64], mat: &dyn Material, fixed: &[bool]) -> Result<(), String> {
    let pts = rule(false);
    assemble_with(
        m,
        tets,
        fixed,
        &|e, xe| {
            let t = &tets[e];
            let part = mat.whole(t, xe);
            let mut k = vec![0.0; 900];
            for (l, w) in &pts {
                let (g, p, det) = tet10_gradients(xe, *l).ok_or_else(|| format!("element {e} is degenerate"))?;
                let (lam, mu, _) = mat.at_in(part, p);
                let mut gu = [[0.0f64; 3]; 3];
                for a in 0..10 {
                    let n = t[a] as usize;
                    for i in 0..3 {
                        for j in 0..3 {
                            gu[i][j] += u[3 * n + i] * g[a][j];
                        }
                    }
                }
                let tr = gu[0][0] + gu[1][1] + gu[2][2];
                let mut s = [[0.0f64; 3]; 3];
                for a in 0..3 {
                    for b in 0..3 {
                        s[a][b] = mu * (gu[a][b] + gu[b][a]) + if a == b { lam * tr } else { 0.0 };
                    }
                }
                let f = w * det.abs();
                for a in 0..10 {
                    for b in 0..10 {
                        let mut v = 0.0;
                        for pp in 0..3 {
                            for r in 0..3 {
                                v += g[a][pp] * s[pp][r] * g[b][r];
                            }
                        }
                        v *= f;
                        for c in 0..3 {
                            k[(3 * a + c) * 30 + 3 * b + c] += v;
                        }
                    }
                }
            }
            Ok(k)
        },
        x,
    )
}

/// Body forces rho g, by consistent weights, into `f` (clamped dofs left out).
pub fn gravity(f: &mut [f64], x: &[P], tets: &[[u32; 10]], mat: &dyn Material, g: P, fixed: &[bool]) {
    let pts = rule(true);
    let per: Vec<[f64; 30]> = tets
        .par_iter()
        .map(|t| {
            let xe: [P; 10] = std::array::from_fn(|a| x[t[a] as usize]);
            let mut fe = [0.0; 30];
            let part = mat.whole(t, &xe);
            for (l, w) in &pts {
                let Some((_, p, det)) = tet10_gradients(&xe, *l) else { continue };
                let (n, _) = tet10_shape(*l);
                let rho = mat.at_in(part, p).2;
                for a in 0..10 {
                    for c in 0..3 {
                        fe[3 * a + c] += n[a] * rho * g[c] * w * det.abs();
                    }
                }
            }
            fe
        })
        .collect();
    for (t, fe) in tets.iter().zip(&per) {
        for a in 0..10 {
            for c in 0..3 {
                let d = 3 * t[a] as usize + c;
                if !fixed[d] {
                    f[d] += fe[3 * a + c];
                }
            }
        }
    }
}

/// The elasticity of a layered (transversely isotropic) material: `e` and `nu` within the layers,
/// `ez` across them (along the unit vector `d`), `gz` in shear between them. The strain across
/// the layers under a pull within them is taken with the same `nu`. Refused when the figures
/// describe no real material (the elasticity would not be positive definite).
pub fn layered_tensor(e: f64, nu: f64, ez: f64, gz: f64, d: P) -> Result<[f64; 81], String> {
    // the layers' own axes: two within them, the third across
    let far = if d[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
    let cr = |a: P, b: P| [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    let unit = |a: P| {
        let l = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
        [a[0] / l, a[1] / l, a[2] / l]
    };
    let e1 = unit(cr(far, d));
    let e2 = cr(d, e1);
    let ax = [e1, e2, d];
    // the compliance of the three direct strains, inverted
    let s = [[1.0 / e, -nu / e, -nu / e], [-nu / e, 1.0 / e, -nu / e], [-nu / e, -nu / e, 1.0 / ez]];
    let det = s[0][0] * (s[1][1] * s[2][2] - s[1][2] * s[2][1]) - s[0][1] * (s[1][0] * s[2][2] - s[1][2] * s[2][0]) + s[0][2] * (s[1][0] * s[2][1] - s[1][1] * s[2][0]);
    if !(e > 0.0 && ez > 0.0 && gz > 0.0 && nu > -1.0 && nu < 1.0 && det > 0.0 && s[1][1] * s[2][2] - s[1][2] * s[2][1] > 0.0) {
        return Err(format!("no material is {e} MPa within its layers (nu {nu}), {ez} MPa across them and {gz} MPa in shear between them"));
    }
    let mut c = [[0.0f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let (i1, i2, j1, j2) = ((i + 1) % 3, (i + 2) % 3, (j + 1) % 3, (j + 2) % 3);
            c[j][i] = (s[i1][j1] * s[i2][j2] - s[i1][j2] * s[i2][j1]) / det;
        }
    }
    let g12 = e / (2.0 * (1.0 + nu));
    let shear = |i: usize, j: usize| if i + j == 1 { g12 } else { gz };
    // local entries: (i, j, k, l, value)
    let mut local: Vec<(usize, usize, usize, usize, f64)> = Vec::new();
    for i in 0..3 {
        for j in 0..3 {
            local.push((i, i, j, j, c[i][j]));
            if i != j {
                local.push((i, j, i, j, shear(i, j)));
                local.push((i, j, j, i, shear(i, j)));
            }
        }
    }
    let mut out = [0.0f64; 81];
    for (i, j, k, l, v) in local {
        for p in 0..3 {
            for q in 0..3 {
                for r in 0..3 {
                    for t in 0..3 {
                        out[((p * 3 + q) * 3 + r) * 3 + t] += ax[i][p] * ax[j][q] * ax[k][r] * ax[l][t] * v;
                    }
                }
            }
        }
    }
    Ok(out)
}

/// The stress (xx, yy, zz, xy, xz, yz) of a displacement gradient `gu`, by the two constants or,
/// where the material has one, its whole elasticity.
pub fn stress_of(lam: f64, mu: f64, full: Option<&[f64; 81]>, gu: &[[f64; 3]; 3]) -> [f64; 6] {
    match full {
        None => {
            let tr = gu[0][0] + gu[1][1] + gu[2][2];
            [2.0 * mu * gu[0][0] + lam * tr, 2.0 * mu * gu[1][1] + lam * tr, 2.0 * mu * gu[2][2] + lam * tr, mu * (gu[0][1] + gu[1][0]), mu * (gu[0][2] + gu[2][0]), mu * (gu[1][2] + gu[2][1])]
        }
        Some(ct) => {
            let at = |r: usize, i: usize| {
                let mut v = 0.0;
                for c in 0..3 {
                    for j in 0..3 {
                        v += ct[((r * 3 + i) * 3 + c) * 3 + j] * gu[c][j];
                    }
                }
                v
            };
            [at(0, 0), at(1, 1), at(2, 2), at(0, 1), at(0, 2), at(1, 2)]
        }
    }
}

#[cfg(test)]
mod sharing_tests {
    use super::*;

    #[test]
    fn the_sums_shared_over_threads_are_one_threads_to_the_last_bit() {
        // elements that share nodes at random, with figures that round when they are added
        let nodes = 400;
        let mut seed = 12345u64;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as usize
        };
        let tets: Vec<[u32; 10]> = (0..700)
            .map(|_| {
                let mut t = [0u32; 10];
                for q in 0..10 {
                    t[q] = loop {
                        let v = (next() % nodes) as u32;
                        if !t[..q].contains(&v) {
                            break v;
                        }
                    };
                }
                t
            })
            .collect();
        let ks: Vec<Vec<f64>> = tets.iter().map(|_| (0..900).map(|_| next() as f64 / 7.0 - 1e8).collect()).collect();
        let fixed: Vec<bool> = (0..3 * nodes).map(|d| d % 97 == 5).collect();
        let run = |threads: usize| {
            rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap().install(|| {
                let mut m = LowerCsc::pattern(nodes, &tets);
                m.scatter_all(&tets, &ks, &fixed);
                m
            })
        };
        let mut plain = LowerCsc::pattern(nodes, &tets);
        // the pattern: each column its own rows from the diagonal down, ascending
        assert!((0..plain.n).all(|c| plain.row_idx[plain.col_ptr[c]] as usize == c && plain.row_idx[plain.col_ptr[c]..plain.col_ptr[c + 1]].windows(2).all(|w| w[0] < w[1])));
        for (t, k) in tets.iter().zip(&ks) {
            plain.scatter(t, k, &fixed);
        }
        for threads in [1, 3, 8, 32] {
            let m = run(threads);
            assert_eq!((&m.col_ptr, &m.row_idx), (&plain.col_ptr, &plain.row_idx));
            assert!(m.val.iter().zip(&plain.val).all(|(a, b)| a.to_bits() == b.to_bits()), "{threads} threads");
        }
    }
}

#[cfg(test)]
mod layered_tests {
    use super::*;

    fn strain_under(ct: &[f64; 81], pull: P) -> f64 {
        // the strain along `pull` under a unit stress along it: solve C e = s for the six strains
        let ix = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)];
        let mut a = [[0.0f64; 7]; 6];
        for (r, &(i, j)) in ix.iter().enumerate() {
            for (c, &(k, l)) in ix.iter().enumerate() {
                a[r][c] = ct[((i * 3 + j) * 3 + k) * 3 + l] * if k == l { 1.0 } else { 2.0 };
            }
            a[r][6] = pull[i] * pull[j];
        }
        for p in 0..6 {
            let best = (p..6).max_by(|x, y| a[*x][p].abs().total_cmp(&a[*y][p].abs())).unwrap();
            a.swap(p, best);
            for r in 0..6 {
                if r != p {
                    let f = a[r][p] / a[p][p];
                    for c in p..7 {
                        a[r][c] -= f * a[p][c];
                    }
                }
            }
        }
        let e: Vec<f64> = (0..6).map(|r| a[r][6] / a[r][r]).collect();
        ix.iter().zip(&e).map(|(&(i, j), v)| pull[i] * pull[j] * v * if i == j { 1.0 } else { 2.0 }).sum()
    }

    #[test]
    fn equal_figures_give_the_isotropic_material() {
        let (e, nu) = (2000.0, 0.35);
        let (lam, mu) = (e * nu / ((1.0 + nu) * (1.0 - 2.0 * nu)), e / (2.0 * (1.0 + nu)));
        let ct = layered_tensor(e, nu, e, mu, [0.6, 0.0, 0.8]).unwrap();
        let gu = [[0.001, 0.0004, -0.0002], [0.0001, -0.0007, 0.0003], [0.0005, 0.0002, 0.0009]];
        let (a, b) = (stress_of(lam, mu, None, &gu), stress_of(lam, mu, Some(&ct), &gu));
        for q in 0..6 {
            assert!((a[q] - b[q]).abs() < 1e-9, "{a:?} {b:?}");
        }
    }

    #[test]
    fn a_pull_across_the_layers_meets_the_softer_modulus() {
        let d = [0.6, 0.0, 0.8];
        let ct = layered_tensor(2000.0, 0.35, 900.0, 300.0, d).unwrap();
        assert!((1.0 / strain_under(&ct, d) - 900.0).abs() < 1e-6);
        assert!((1.0 / strain_under(&ct, [0.0, 1.0, 0.0]) - 2000.0).abs() < 1e-6);
        assert!((1.0 / strain_under(&ct, [0.8, 0.0, -0.6]) - 2000.0).abs() < 1e-6);
    }

    #[test]
    fn figures_of_no_real_material_are_refused() {
        assert!(layered_tensor(2000.0, 0.49, 20000.0, 300.0, [0.0, 0.0, 1.0]).is_err());
        assert!(layered_tensor(2000.0, 0.35, 900.0, 0.0, [0.0, 0.0, 1.0]).is_err());
    }
}
