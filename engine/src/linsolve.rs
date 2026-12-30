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

//! The linear solve: faer's sparse Cholesky when its factor fits the memory budget (its exact
//! size is known from the symbolic analysis before anything is allocated). Where it does not, the
//! factor in single precision, half the size, its answer corrected until the double-precision
//! equations hold; and where that does not fit either, conjugate gradients. The double-precision
//! factor is kept, so modes and buckling can solve with it again and again.

use faer::dyn_stack::{MemBuffer, MemStack};
use faer::sparse::linalg::cholesky::{LltRef, SymbolicCholesky, factorize_symbolic_cholesky};
use faer::sparse::{SparseColMatRef, SymbolicSparseColMatRef};
use faer::{Conj, MatMut, Par, Side};

use rayon::prelude::*;

use crate::assembly::LowerCsc;

pub struct Direct {
    sym: SymbolicCholesky<u32>,
    values: Vec<f64>,
    pub factor_mb: f64,
    /// Finding the order to eliminate in, and eliminating (ms).
    pub order_ms: f64,
    pub factor_ms: f64,
}

/// A factor in single precision, of the matrix scaled to a unit diagonal. Never an answer by itself:
/// [`Single::solve`] corrects what it gives against the double-precision matrix.
pub struct Single {
    sym: SymbolicCholesky<u32>,
    values: Vec<f32>,
    scale: Vec<f64>,
    pub factor_mb: f64,
}

pub enum Solver {
    Direct(Direct),
    Single(Single),
    Iterative { why: String },
}

/// The threads to factor on. faer shares out pieces so small that on all but the largest systems the
/// threads cost more than they do. Measured, 1 thread against 8 (len²/n stands for the arithmetic):
/// 1.0e10 0.37 s, 0.61 s; 4.6e10 1.4 s, 1.5 s; 5.8e10 2.9 s, 2.9 s; 5.0e11 30 s, 11 s. On Linux the
/// small ones lose more.
fn par(threads: usize, sym: &SymbolicCholesky<u32>, n: usize) -> Par {
    let len = sym.len_val() as f64;
    if threads == 1 || len * len / (n.max(1) as f64) < WORTH_SHARING { Par::Seq } else { Par::rayon(threads) }
}

const WORTH_SHARING: f64 = 6e10;

/// Right-hand sides solved together on one thread. A fixed number, so that the answer is the same
/// on any number of threads.
const TOGETHER: usize = 8;

const MB: f64 = 1048576.0;

/// Analyse and, if the factor fits `budget_mb` (beside what the process already holds), factor.
/// `single`: a single-precision factor will do where a double one does not fit.
pub fn prepare(m: &LowerCsc, threads: usize, budget_mb: f64, held_mb: f64, force_iterative: bool, single: bool) -> Result<Solver, String> {
    if force_iterative {
        return Ok(Solver::Iterative { why: "asked".into() });
    }
    let t = std::time::Instant::now();
    let Ok(col_ptr) = m.col_ptr.iter().map(|&c| u32::try_from(c)).collect::<Result<Vec<u32>, _>>() else {
        return Ok(Solver::Iterative { why: format!("the matrix has {} entries, too many to factor", m.val.len()) });
    };
    let a = SymbolicSparseColMatRef::new_checked(m.n, m.n, &col_ptr, None, &m.row_idx);
    let sym = match factorize_symbolic_cholesky(a, Side::Lower, Default::default(), Default::default()) {
        Ok(s) => s,
        // (more entries than are counted in 32 bits: 32 GB)
        Err(faer::sparse::FaerError::IndexOverflow) => return Ok(Solver::Iterative { why: "its factor would be over 32 GB".into() }),
        Err(e) => return Err(format!("symbolic analysis: {e:?}")),
    };
    let p = par(threads, &sym, m.n);
    // the factor, a quarter more for faer's workspace, and a margin
    let factor_mb = sym.len_val() as f64 * 8.0 / MB;
    let whole = held_mb + factor_mb * 1.25 + 40.0;
    if whole <= budget_mb {
        return factor(m, &col_ptr, sym, p, t).map(Solver::Direct);
    }
    // half of it, by the workspace it really asks for: the matrix in single precision, twice
    let work_mb = sym.factorize_numeric_llt_scratch::<f32>(p, Default::default()).unaligned_bytes_required() as f64 / MB;
    let half = held_mb + factor_mb / 2.0 + m.val.len() as f64 * 4.0 / MB + work_mb + 40.0;
    let mut why = format!("the solve needs {whole:.0} MB (its factor {factor_mb:.0}, the workspace, and the {held_mb:.0} held already), over the {budget_mb:.0} MB budget");
    if single {
        why += &format!(", and in single precision {half:.0} MB");
        if half <= budget_mb {
            if let Some(s) = Single::of(m, &col_ptr, sym, p) {
                return Ok(Solver::Single(s));
            }
            why += ", but could not be factored so";
        }
    }
    Ok(Solver::Iterative { why })
}

fn factor(m: &LowerCsc, col_ptr: &[u32], sym: SymbolicCholesky<u32>, p: Par, begun: std::time::Instant) -> Result<Direct, String> {
    let order_ms = begun.elapsed().as_secs_f64() * 1e3;
    let t = std::time::Instant::now();
    let factor_mb = sym.len_val() as f64 * 8.0 / MB;
    let mut values = Vec::new();
    values.try_reserve_exact(sym.len_val()).map_err(|_| format!("not enough memory for the factor ({factor_mb:.0} MB)"))?;
    values.resize(sym.len_val(), 0.0f64);
    let av = SparseColMatRef::new(SymbolicSparseColMatRef::new_checked(m.n, m.n, col_ptr, None, &m.row_idx), &m.val);
    let scratch = sym.factorize_numeric_llt_scratch::<f64>(p, Default::default());
    let mut buf = MemBuffer::try_new(scratch).map_err(|_| "not enough memory for the factorization workspace".to_string())?;
    sym.factorize_numeric_llt::<f64>(&mut values, av, Side::Lower, Default::default(), p, MemStack::new(&mut buf), Default::default())
        .map_err(|_| "the stiffness is not positive definite: the part can move without straining (check the supports hold it)".to_string())?;
    Ok(Direct { sym, values, factor_mb, order_ms, factor_ms: t.elapsed().as_secs_f64() * 1e3 })
}

impl Single {
    /// `None`: out of memory, or not positive definite once rounded.
    fn of(m: &LowerCsc, col_ptr: &[u32], sym: SymbolicCholesky<u32>, p: Par) -> Option<Single> {
        let scale: Vec<f64> = (0..m.n).map(|j| m.val[m.col_ptr[j]]).map(|d| if d > 0.0 { 1.0 / d.sqrt() } else { 1.0 }).collect();
        let mut small: Vec<f32> = Vec::new();
        small.try_reserve_exact(m.val.len()).ok()?;
        for j in 0..m.n {
            small.extend((m.col_ptr[j]..m.col_ptr[j + 1]).map(|k| (m.val[k] * scale[j] * scale[m.row_idx[k] as usize]) as f32));
        }
        let mut values: Vec<f32> = Vec::new();
        values.try_reserve_exact(sym.len_val()).ok()?;
        values.resize(sym.len_val(), 0.0);
        {
            let av = SparseColMatRef::new(SymbolicSparseColMatRef::new_checked(m.n, m.n, col_ptr, None, &m.row_idx), &small);
            let mut buf = MemBuffer::try_new(sym.factorize_numeric_llt_scratch::<f32>(p, Default::default())).ok()?;
            sym.factorize_numeric_llt::<f32>(&mut values, av, Side::Lower, Default::default(), p, MemStack::new(&mut buf), Default::default()).ok()?;
        }
        let factor_mb = sym.len_val() as f64 * 4.0 / MB;
        Some(Single { sym, values, scale, factor_mb })
    }

    /// z = an approximate A⁻¹ r.
    fn apply(&self, r: &[f64], z: &mut [f64], buf: &mut MemBuffer) {
        let most = r.iter().zip(&self.scale).map(|(a, s)| (a * s).abs()).fold(0.0, f64::max).max(1e-300);
        let mut v: Vec<f32> = r.iter().zip(&self.scale).map(|(a, s)| (a * s / most) as f32).collect();
        let n = v.len();
        LltRef::<u32, f32>::new(&self.sym, &self.values).solve_in_place_with_conj(Conj::No, MatMut::from_column_major_slice_mut(&mut v, n, 1), Par::Seq, MemStack::new(buf));
        for ((zi, vi), s) in z.iter_mut().zip(&v).zip(&self.scale) {
            *zi = f64::from(*vi) * s * most;
        }
    }

    /// Solve A x = b to double precision: conjugate gradients on the matrix itself, this factor
    /// preconditioning them. How many rounds it took, the relative residual reached (computed from
    /// the matrix, not carried along), and whether that is an answer.
    pub fn solve(&self, m: &LowerCsc, b: &[f64], x: &mut [f64], tol: f64, most: usize) -> (usize, f64, bool) {
        let n = b.len();
        let mut buf = MemBuffer::new(self.sym.solve_in_place_scratch::<f32>(1, Par::Seq));
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(u, v)| u * v).sum::<f64>();
        let bnorm = dot(b, b).sqrt().max(1e-300);
        x.fill(0.0);
        let mut r = b.to_vec();
        let (mut z, mut ap) = (vec![0.0; n], vec![0.0; n]);
        self.apply(&r, &mut z, &mut buf);
        let mut p = z.clone();
        let mut rz = dot(&r, &z);
        let mut rounds = 0;
        let mut moved = f64::INFINITY;
        while rounds < most && dot(&r, &r).sqrt() / bnorm > tol && rz > 0.0 {
            m.sym_mul_wide(&p, &mut ap);
            let alpha = rz / dot(&p, &ap);
            if !alpha.is_finite() {
                break;
            }
            for i in 0..n {
                x[i] += alpha * p[i];
            }
            moved = alpha.abs() * (dot(&p, &p) / dot(x, x).max(1e-300)).sqrt();
            let before = r.clone();
            for i in 0..n {
                r[i] -= alpha * ap[i];
            }
            self.apply(&r, &mut z, &mut buf);
            // (Polak and Ribière's form: a rounded preconditioner is not quite the same one each time)
            let rz2 = dot(&r, &z);
            let beta = (rz2 - dot(&before, &z)) / rz;
            rz = rz2;
            for i in 0..n {
                p[i] = z[i] + beta * p[i];
            }
            rounds += 1;
        }
        m.sym_mul_wide(x, &mut ap);
        let left = b.iter().zip(&ap).map(|(u, v)| (u - v) * (u - v)).sum::<f64>().sqrt() / bnorm;
        // on a slender part the residual cannot go below what rounding leaves of large forces that
        // cancel, a double-precision factor's no more: there, the last round no longer moving the
        // answer is what says it is one
        (rounds, left, left <= 1e-8 || (moved <= 1e-10 && left <= 1e-5))
    }
}

impl Direct {
    /// Solve in place for `nrhs` right-hand sides (column-major): a few together on each thread, for
    /// faer's own sharing within a solve is slower than one thread at every size measured.
    pub fn solve(&self, b: &mut [f64], nrhs: usize) {
        let n = b.len() / nrhs.max(1);
        if n == 0 {
            return;
        }
        b.par_chunks_mut(n * TOGETHER).for_each(|some| {
            let k = some.len() / n;
            let mut buf = MemBuffer::new(self.sym.solve_in_place_scratch::<f64>(k, Par::Seq));
            LltRef::<u32, f64>::new(&self.sym, &self.values).solve_in_place_with_conj(
                Conj::No,
                MatMut::from_column_major_slice_mut(some, n, k),
                Par::Seq,
                MemStack::new(&mut buf),
            );
        });
    }
}

/// The preconditioner: per node the inverse of its 3 x 3 diagonal block (9 numbers, row-major), or
/// for one unknown per node (heat) the inverse diagonal. Shared by the CPU's and the GPU's solves.
pub fn block_jacobi(m: &LowerCsc) -> Vec<f64> {
    let n = m.n;
    if m.bs == 1 {
        return (0..n).map(|j| 1.0 / m.val[m.col_ptr[j]]).collect();
    }
    let nodes = n / 3;
    let mut out = vec![0.0f64; 9 * nodes];
    for (nd, block) in out.chunks_mut(9).enumerate() {
        let mut a = [[0.0f64; 3]; 3];
        for c in 0..3 {
            let col = 3 * nd + c;
            for k in m.col_ptr[col]..m.col_ptr[col + 1] {
                let r = m.row_idx[k] as usize;
                if r / 3 == nd {
                    a[r % 3][c] = m.val[k];
                    a[c][r % 3] = m.val[k];
                } else {
                    break;
                }
            }
        }
        let det = a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1]) - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
            + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
        for i in 0..3 {
            for j in 0..3 {
                let (i1, i2) = ((j + 1) % 3, (j + 2) % 3);
                let (j1, j2) = ((i + 1) % 3, (i + 2) % 3);
                block[3 * i + j] = (a[i1][j1] * a[i2][j2] - a[i1][j2] * a[i2][j1]) / det;
            }
        }
    }
    out
}

/// Conjugate gradients with the nodal block-diagonal preconditioner, from `x`, to a relative
/// residual `tol`, within `max_iter`, on the CPU. `full`: the matrix by full rows, where there is
/// memory for it; its lower triangle is used otherwise. Stopped at `budget_s`, or as soon as it is
/// clear that it would take several times that: then the seconds it would have needed come third.
pub fn cg_with(m: &LowerCsc, full: Option<&FullRows>, b: &[f64], x: &mut [f64], tol: f64, max_iter: usize, budget_s: f64) -> (usize, f64, Option<f64>) {
    let mul = |x: &[f64], y: &mut [f64]| match full {
        Some(f) => f.mul(x, y),
        None => m.sym_mul_wide(x, y),
    };
    let t0 = std::time::Instant::now();
    let n = m.n;
    let inv = block_jacobi(m);
    const CHUNK: usize = 4096;
    let precond = |r: &[f64], z: &mut [f64]| {
        if m.bs == 1 {
            z.par_iter_mut().enumerate().for_each(|(i, zi)| *zi = r[i] * inv[i]);
            return;
        }
        z.par_chunks_mut(3).enumerate().for_each(|(nd, zn)| {
            let bl = &inv[9 * nd..9 * nd + 9];
            for i in 0..3 {
                zn[i] = bl[3 * i] * r[3 * nd] + bl[3 * i + 1] * r[3 * nd + 1] + bl[3 * i + 2] * r[3 * nd + 2];
            }
        });
    };
    // sums in fixed blocks, added in order: the same answer on any number of threads
    let dot = |a: &[f64], b: &[f64]| -> f64 {
        let parts: Vec<f64> = a.par_chunks(CHUNK).zip(b.par_chunks(CHUNK)).map(|(x, y)| x.iter().zip(y).map(|(u, v)| u * v).sum::<f64>()).collect();
        parts.iter().sum()
    };
    let bnorm = dot(b, b).sqrt().max(1e-300);
    let mut ax = vec![0.0; n];
    mul(x, &mut ax);
    let mut r: Vec<f64> = b.iter().zip(&ax).map(|(bi, ai)| bi - ai).collect();
    let mut z = vec![0.0; n];
    precond(&r, &mut z);
    let mut p = z.clone();
    let mut rz = dot(&r, &z);
    let mut ap = vec![0.0; n];
    let mut steps: Vec<(f64, f64)> = Vec::new();
    let mut look = budget_s * LOOK_EVERY;
    for it in 0..max_iter {
        let rn = dot(&r, &r).sqrt() / bnorm;
        let spent = t0.elapsed().as_secs_f64();
        if rn <= tol || spent > budget_s {
            return (it, rn, None);
        }
        if spent > look {
            look = spent + budget_s * LOOK_EVERY;
            let needs = spent + still_to_go(&steps, rn, tol) * spent / it.max(1) as f64;
            if std::env::var("MECHFABER_FEM_DEBUG").is_ok() {
                eprintln!("cg: {it} iterations in {spent:.0} s, residual {rn:.1e}, looks to need {needs:.0} s of {budget_s:.0}");
            }
            if needs > HOPELESS * budget_s {
                return (it, rn, Some(needs));
            }
        }
        mul(&p, &mut ap);
        let alpha = rz / dot(&p, &ap);
        x.par_iter_mut().zip(p.par_iter()).for_each(|(xi, pi)| *xi += alpha * pi);
        r.par_iter_mut().zip(ap.par_iter()).for_each(|(ri, ai)| *ri -= alpha * ai);
        precond(&r, &mut z);
        let rz2 = dot(&r, &z);
        let beta = rz2 / rz;
        steps.push((alpha, beta));
        rz = rz2;
        p.par_iter_mut().zip(z.par_iter()).for_each(|(pi, zi)| *pi = zi + beta * *pi);
    }
    (max_iter, dot(&r, &r).sqrt() / bnorm, None)
}

/// How often the iterations are judged, as a share of the time allowed.
const LOOK_EVERY: f64 = 1.0 / 15.0;
/// Given up on when they look to need this many times the time allowed. Far over 1, for the
/// estimate is of the worst case and conjugate gradients often do better.
const HOPELESS: f64 = 4.0;

/// The iterations still needed to bring the residual from `rn` to `tol`, from the steps taken: they
/// are the Lanczos matrix of the preconditioned system, whose extreme eigenvalues approach the
/// system's own from within, so its condition number, and this, start too low and rise.
///
/// The few smallest eigenvalues are set aside, as many as makes it least (O. Axelsson, *Iterative
/// Solution Methods*, 1994, 13.2): each costs an iteration and its logarithm, not the square root of
/// what it does to the condition number. A part held at one small spot has some that lie far below the
/// rest, and by the plain bound a solve of a minute and a half was given up on as one of 48 minutes.
fn still_to_go(steps: &[(f64, f64)], rn: f64, tol: f64) -> f64 {
    let mut before = (1.0, 0.0);
    let t: Vec<(f64, f64)> = steps
        .iter()
        .enumerate()
        .map(|(k, &(alpha, beta))| {
            let (d, off2) = if k == 0 { (1.0 / alpha, 0.0) } else { (1.0 / alpha + before.1 / before.0, before.1 / (before.0 * before.0)) };
            before = (alpha, beta);
            (d, off2)
        })
        .collect();
    // how many eigenvalues are below x (Sturm's count)
    let below = |x: f64| {
        let mut q = 1.0;
        t.iter().fold(0usize, |n, &(d, off2)| {
            q = d - x - off2 / q;
            if q == 0.0 {
                q = -1e-300;
            }
            n + usize::from(q < 0.0)
        })
    };
    let top = t.iter().zip(t.iter().skip(1).map(|e| e.1.sqrt()).chain([0.0])).map(|(e, next)| e.0 + e.1.sqrt() + next).fold(0.0, f64::max);
    let edge = |least: usize| {
        let (mut lo, mut hi) = (top * 1e-18, top);
        for _ in 0..80 {
            let mid = (lo * hi).sqrt();
            if below(mid) >= least { hi = mid } else { lo = mid }
        }
        hi
    };
    if t.is_empty() || !top.is_finite() {
        return 0.0;
    }
    let high = edge(t.len());
    let mut aside = 0.0; // the logarithms of those set aside
    let mut best = f64::INFINITY;
    for k in 0..t.len().min(SET_ASIDE) {
        let low = edge(k + 1);
        best = best.min(k as f64 + 0.5 * (high / low).sqrt() * ((2.0 * rn / tol).max(1.0).ln() + aside));
        aside += (high / low).ln();
    }
    best
}

/// How many of the smallest eigenvalues [`still_to_go`] tries setting aside.
const SET_ASIDE: usize = 24;

/// A symmetric matrix by full rows (u32 columns), from its lower triangle.
pub struct FullRows {
    pub ptr: Vec<usize>,
    pub col: Vec<u32>,
    pub val: Vec<f64>,
}

impl FullRows {
    /// What the full rows of `m` take, MB.
    pub fn mb(m: &LowerCsc) -> f64 {
        m.val.len() as f64 * 24.0 / MB
    }

    pub fn of(m: &LowerCsc) -> FullRows {
        let n = m.n;
        let mut count = vec![0usize; n];
        for j in 0..n {
            for k in m.col_ptr[j]..m.col_ptr[j + 1] {
                let i = m.row_idx[k] as usize;
                count[i] += 1;
                if i != j {
                    count[j] += 1;
                }
            }
        }
        let mut ptr = Vec::with_capacity(n + 1);
        ptr.push(0);
        for c in &count {
            ptr.push(ptr.last().copied().unwrap_or(0) + c);
        }
        let nnz = ptr[n];
        let (mut col, mut val) = (vec![0u32; nnz], vec![0.0; nnz]);
        let mut fill = ptr.clone();
        for j in 0..n {
            for k in m.col_ptr[j]..m.col_ptr[j + 1] {
                let i = m.row_idx[k] as usize;
                col[fill[i]] = j as u32;
                val[fill[i]] = m.val[k];
                fill[i] += 1;
                if i != j {
                    col[fill[j]] = i as u32;
                    val[fill[j]] = m.val[k];
                    fill[j] += 1;
                }
            }
        }
        FullRows { ptr, col, val }
    }

    pub fn mul(&self, x: &[f64], y: &mut [f64]) {
        y.par_iter_mut().enumerate().for_each(|(i, yi)| {
            let mut s = 0.0;
            for k in self.ptr[i]..self.ptr[i + 1] {
                s += self.val[k] * x[self.col[k] as usize];
            }
            *yi = s;
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::assembly;
    use crate::quad::P;

    struct Steel;
    impl assembly::Material for Steel {
        fn at(&self, _: P) -> (f64, f64, f64) {
            (121_153.8, 80_769.2, 7.85e-9)
        }
        fn varies(&self) -> bool {
            false
        }
    }

    /// A clamped bar of `nx` x 2 x 2 cubes of six tetrahedra each, 10 nodes to a tetrahedron.
    fn bar(nx: usize) -> (Vec<P>, LowerCsc, Vec<f64>) {
        let (mut x, mut ids) = (Vec::new(), std::collections::BTreeMap::new());
        let mut node = |p: [usize; 3]| *ids.entry(p).or_insert_with(|| {
            x.push(p.map(|c| c as f64 * 5.0));
            x.len() as u32 - 1
        });
        let mut tets = Vec::new();
        for i in 0..nx {
            for j in 0..2 {
                for k in 0..2 {
                    for way in [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]] {
                        let mut c = [[2 * i, 2 * j, 2 * k]; 4];
                        for s in 0..3 {
                            c[s + 1] = c[s];
                            c[s + 1][way[s]] += 2;
                        }
                        if matches!(way, [0, 2, 1] | [1, 0, 2] | [2, 1, 0]) {
                            c.swap(1, 2);
                        }
                        let half = |a: [usize; 3], b: [usize; 3]| std::array::from_fn(|q| (a[q] + b[q]) / 2);
                        let all = [c[0], c[1], c[2], c[3], half(c[0], c[1]), half(c[1], c[2]), half(c[2], c[0]), half(c[0], c[3]), half(c[1], c[3]), half(c[2], c[3])];
                        tets.push(all.map(&mut node));
                    }
                }
            }
        }
        let fixed: Vec<bool> = x.iter().flat_map(|p| [p[0] == 0.0; 3]).collect();
        let mut k = LowerCsc::pattern(x.len(), &tets);
        assembly::stiffness(&mut k, &x, &tets, &Steel, &fixed).unwrap();
        let end = x.iter().map(|p| p[0]).fold(0.0, f64::max);
        let b = x.iter().flat_map(|p| [0.0, 0.0, if p[0] == end { -10.0 } else { 0.0 }]).collect();
        (x, k, b)
    }

    #[test]
    fn a_budget_too_small_for_the_factor_gets_the_same_answer() {
        let (_, k, b) = bar(60);
        let far = |u: &[f64], v: &[f64]| u.iter().zip(v).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max) / v.iter().fold(0.0f64, |a, b| a.max(b.abs()));
        let Ok(Solver::Direct(d)) = prepare(&k, 2, 1e6, 0.0, false, true) else { panic!("fits") };
        let mut u = b.clone();
        d.solve(&mut u, 1);
        // downwards from what the factor needs: single precision, then neither
        let (mut single, mut neither) = (0, 0);
        let whole = d.factor_mb * 1.25 + 40.0;
        for part in 0..60 {
            let budget = 40.0 + (whole - 40.0) * (1.0 - f64::from(part) / 60.0) - 1e-3;
            match prepare(&k, 2, budget, 0.0, false, true).unwrap() {
                Solver::Direct(_) => panic!("{budget} is too little for it"),
                Solver::Single(s) => {
                    let mut v = vec![0.0; b.len()];
                    let (rounds, left, good) = s.solve(&k, &b, &mut v, 1e-10, 60);
                    assert!(good && rounds < 30 && far(&v, &u) < 1e-7, "{rounds} rounds, {left:e} left, {:e} off", far(&v, &u));
                    single += 1;
                }
                Solver::Iterative { why } => {
                    assert!(why.contains("in single precision") && why.contains("MB budget"), "{why}");
                    neither += 1;
                }
            }
        }
        assert!(single > 0 && neither > 0, "{single} {neither}");
        assert!(!matches!(prepare(&k, 2, 41.0, 0.0, false, false), Ok(Solver::Single(_))));
    }

    #[test]
    fn the_iterations_left_are_judged_from_the_steps_taken() {
        // the bar, clamped: what is judged part of the way must cover what it then takes, and not
        // be so far over it that a solve that would finish is given up
        let (_, k, b) = bar(24);
        let full = FullRows::of(&k);
        let all = {
            let mut x = vec![0.0; k.n];
            cg_with(&k, Some(&full), &b, &mut x, 1e-8, 100_000, 1e9)
        };
        assert!(all.1 <= 1e-8 && all.2.is_none());
        // no time at all to speak of: given up, or out of time, but never called an answer
        let mut x = vec![0.0; k.n];
        let none = cg_with(&k, Some(&full), &b, &mut x, 1e-8, 100_000, 1e-6);
        assert!(none.1 > 1e-8);
        // a matrix whose condition number is known: 1..=100 on the diagonal, in Lanczos form
        let d: Vec<f64> = (1..=100).map(f64::from).collect();
        let (mut r, mut steps) = (vec![1.0; 100], Vec::new());
        let (mut p, mut rz) = (r.clone(), 100.0);
        let mut took = 0;
        for i in 0..200 {
            let ap: Vec<f64> = p.iter().zip(&d).map(|(p, d)| p * d).collect();
            let alpha = rz / p.iter().zip(&ap).map(|(a, b)| a * b).sum::<f64>();
            r.iter_mut().zip(&ap).for_each(|(r, a)| *r -= alpha * a);
            let next = r.iter().map(|v| v * v).sum::<f64>();
            let beta = next / rz;
            p.iter_mut().zip(&r).for_each(|(p, r)| *p = r + beta * *p);
            if i < 60 {
                steps.push((alpha, beta));
            }
            rz = next;
            took += 1;
            if next.sqrt() <= 1e-8 * 10.0 {
                break;
            }
        }
        // no less than it takes from the start, no more than the bound with none set aside
        let got = still_to_go(&steps, 1.0, 1e-8);
        let plain = 0.5 * 10.0 * (2e8f64).ln();
        assert!(got >= f64::from(took) && got <= 1.01 * plain, "{got}: took {took}, plain {plain}");
    }

    #[test]
    fn the_wide_product_is_the_product() {
        let (_, k, b) = bar(7);
        let x: Vec<f64> = (0..b.len()).map(|i| ((i * 37) % 101) as f64 - 50.0).collect();
        let (mut y, mut z) = (vec![0.0; x.len()], vec![0.0; x.len()]);
        k.sym_mul(&x, &mut y);
        k.sym_mul_wide(&x, &mut z);
        let most = y.iter().fold(0.0f64, |a, b| a.max(b.abs()));
        assert!(y.iter().zip(&z).all(|(a, b)| (a - b).abs() <= 1e-12 * most));
    }
}
