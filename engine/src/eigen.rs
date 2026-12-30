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

//! Natural frequencies and linear buckling by subspace iteration with the stiffness factor in
//! hand - the earlier solver's linsolve.cpp (`lowest_modes`, `buckling_factors`), ported step for
//! step: the same block sizes, starting vectors, Rayleigh-Ritz and stopping rules.
//!
//! The system keeps clamped dofs with only their diagonal; the mass and geometric stiffness are
//! zero on them, so a clamped dof's mode sits at infinity (modes) or zero (buckling) and never
//! among the answers.

use rayon::prelude::*;

use crate::assembly::LowerCsc;
use crate::linsolve::Direct;

/// In place, lower, row-major. False when not positive definite.
fn cholesky(a: &mut [f64], n: usize) -> bool {
    for j in 0..n {
        let mut d = a[j * n + j];
        for k in 0..j {
            d -= a[j * n + k] * a[j * n + k];
        }
        if !(d > 0.0) {
            return false;
        }
        let d = d.sqrt();
        a[j * n + j] = d;
        for i in j + 1..n {
            let mut s = a[i * n + j];
            for k in 0..j {
                s -= a[i * n + k] * a[j * n + k];
            }
            a[i * n + j] = s / d;
        }
        for k in j + 1..n {
            a[j * n + k] = 0.0;
        }
    }
    true
}

/// Jacobi rotations: A symmetric -> its eigenvalues on the diagonal, V the vectors (columns).
fn jacobi_eigen(a: &mut [f64], n: usize) -> Vec<f64> {
    let mut v = vec![0.0; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    for _sweep in 0..100 {
        let mut off = 0.0;
        for i in 0..n {
            for j in i + 1..n {
                off += a[i * n + j] * a[i * n + j];
            }
        }
        if off < 1e-30 {
            break;
        }
        for p in 0..n {
            for q in p + 1..n {
                let apq = a[p * n + q];
                if apq.abs() < 1e-300 {
                    continue;
                }
                let th = (a[q * n + q] - a[p * n + p]) / (2.0 * apq);
                let t = (if th >= 0.0 { 1.0 } else { -1.0 }) / (th.abs() + (th * th + 1.0).sqrt());
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..n {
                    let (akp, akq) = (a[k * n + p], a[k * n + q]);
                    a[k * n + p] = c * akp - s * akq;
                    a[k * n + q] = s * akp + c * akq;
                }
                for k in 0..n {
                    let (apk, aqk) = (a[p * n + k], a[q * n + k]);
                    a[p * n + k] = c * apk - s * aqk;
                    a[q * n + k] = s * apk + c * aqk;
                }
                for k in 0..n {
                    let (vkp, vkq) = (v[k * n + p], v[k * n + q]);
                    v[k * n + p] = c * vkp - s * vkq;
                    v[k * n + q] = s * vkp + c * vkq;
                }
            }
        }
    }
    v
}

fn start_vectors(n: usize, q: usize, mut seed: u64) -> Vec<f64> {
    let mut x = vec![0.0; n * q];
    for e in x.iter_mut() {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *e = ((seed >> 11) as f64 * (1.0 / 9007199254740992.0)) - 0.5;
    }
    x
}

/// Columns of X times a q x q matrix (column-major blocks of n).
fn combine(x: &[f64], phi: &[f64], n: usize, q: usize) -> Vec<f64> {
    let mut out = vec![0.0; n * q];
    out.par_chunks_mut(n).enumerate().for_each(|(col, o)| {
        for j in 0..q {
            let w = phi[j * q + col];
            if w == 0.0 {
                continue;
            }
            let xj = &x[j * n..(j + 1) * n];
            for i in 0..n {
                o[i] += w * xj[i];
            }
        }
    });
    out
}

/// The q x q products X' A X and X' B X.
fn projected(x: &[f64], ax: &[f64], bx: &[f64], n: usize, q: usize) -> (Vec<f64>, Vec<f64>) {
    let pairs: Vec<(usize, usize)> = (0..q).flat_map(|a| (a..q).map(move |b| (a, b))).collect();
    let vals: Vec<(f64, f64)> = pairs
        .par_iter()
        .map(|&(a, b)| {
            let xa = &x[a * n..(a + 1) * n];
            let (ka, ma) = (&ax[b * n..(b + 1) * n], &bx[b * n..(b + 1) * n]);
            let (mut sk, mut sm) = (0.0, 0.0);
            for i in 0..n {
                sk += xa[i] * ka[i];
                sm += xa[i] * ma[i];
            }
            (sk, sm)
        })
        .collect();
    let (mut ar, mut br) = (vec![0.0; q * q], vec![0.0; q * q]);
    for (&(a, b), &(sk, sm)) in pairs.iter().zip(&vals) {
        ar[a * q + b] = sk;
        ar[b * q + a] = sk;
        br[a * q + b] = sm;
        br[b * q + a] = sm;
    }
    (ar, br)
}

/// C = L^-1 A L^-T for L the lower Cholesky factor stored in `l` (row-major).
fn reduce(a: &[f64], l: &[f64], q: usize) -> Vec<f64> {
    let mut t = vec![0.0; q * q];
    for col in 0..q {
        for i in 0..q {
            let mut s = a[i * q + col];
            for j in 0..i {
                s -= l[i * q + j] * t[j * q + col];
            }
            t[i * q + col] = s / l[i * q + i];
        }
    }
    let mut c = vec![0.0; q * q];
    for row in 0..q {
        for i in 0..q {
            let mut s = t[row * q + i];
            for j in 0..i {
                s -= l[i * q + j] * c[row * q + j];
            }
            c[row * q + i] = s / l[i * q + i];
        }
    }
    for a in 0..q {
        for b in a + 1..q {
            let m = 0.5 * (c[a * q + b] + c[b * q + a]);
            c[a * q + b] = m;
            c[b * q + a] = m;
        }
    }
    c
}

/// Phi = L^-T V (columns in `order`), and the eigenvalues in that order.
fn back(l: &[f64], v: &[f64], c: &[f64], order: &[usize], q: usize) -> (Vec<f64>, Vec<f64>) {
    let mut phi = vec![0.0; q * q];
    let mut lam = vec![0.0; q];
    for (col, &src) in order.iter().enumerate() {
        for i in (0..q).rev() {
            let mut s = v[i * q + src];
            for j in i + 1..q {
                s -= l[j * q + i] * phi[j * q + col];
            }
            phi[i * q + col] = s / l[i * q + i];
        }
        lam[col] = c[src * q + src];
    }
    (phi, lam)
}

/// The columns made orthonormal in M, each against the ones before it, over again until nothing
/// more comes out of it. One with nothing of its own is started afresh.
fn orthonormal(x: &mut [f64], n: usize, q: usize, m_mul: Times, deflate: Option<&(dyn Fn(&mut [f64]) + Sync)>, seed: u64) -> Result<(), String> {
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
    let mut mx = vec![0.0; n * q];
    for j in 0..q {
        let (done, rest) = x.split_at_mut(j * n);
        let c = &mut rest[..n];
        let mut own = vec![0.0; n];
        let mut fresh = 0;
        let mut turn = 0;
        loop {
            m_mul(c, &mut own);
            let before = dot(c, &own).max(0.0).sqrt();
            let w: Vec<f64> = mx[..j * n].par_chunks(n).map(|m| dot(m, c)).collect();
            for (d, w) in done.chunks(n).zip(&w) {
                c.iter_mut().zip(d).for_each(|(c, d)| *c -= w * d);
            }
            m_mul(c, &mut own);
            let after = dot(c, &own).max(0.0).sqrt();
            turn += 1;
            if after > 0.5 * before {
                c.iter_mut().for_each(|v| *v /= after);
                own.iter_mut().for_each(|v| *v /= after);
                break;
            }
            // (each turn that takes most of it away leaves rounding: past a few there is only that)
            if !(after > 0.0) || turn > 4 {
                fresh += 1;
                if fresh > 3 {
                    return Err("modes: the body has fewer free motions than modes asked for".into());
                }
                c.copy_from_slice(&start_vectors(n, 1, 0xD1B54A32D192ED03 ^ (seed << 16) ^ ((j as u64) << 8) ^ fresh));
                if let Some(d) = deflate {
                    d(c);
                }
                turn = 0;
            }
        }
        mx[j * n..(j + 1) * n].copy_from_slice(&own);
    }
    Ok(())
}

/// The lowest k eigenvalues of K x = lam M x (lam = omega^2).
pub fn lowest_modes(k_mat: &LowerCsc, fac: &Direct, m: &LowerCsc, k: usize) -> Result<Vec<f64>, String> {
    lowest_modes_deflated(k_mat, fac, m, k, None)
}

/// The same, with each iterate passed through `deflate` after the solve: a projection that takes
/// out modes not wanted (a free body's rigid motions), so the subspace holds only the rest.
pub fn lowest_modes_deflated(k_mat: &LowerCsc, fac: &Direct, m: &LowerCsc, k: usize, deflate: Option<&(dyn Fn(&mut [f64]) + Sync)>) -> Result<Vec<f64>, String> {
    lowest_shapes_of(k_mat.n, &|x, y| k_mat.sym_mul(x, y), &|y, q| fac.solve(y, q), &|x, y| m.sym_mul(x, y), k, deflate).map(|r| r.0)
}

/// y = A x, one column.
pub type Times<'a> = &'a (dyn Fn(&[f64], &mut [f64]) + Sync);

/// The same by what the matrices do and not what they hold: K x, K^-1 in place on q columns, M x
/// (a mass carried through a spider is a dense block no sparse matrix should hold).
/// With each one's shape, one after another, mass-normalised.
pub fn lowest_shapes_of(n: usize, k_mul: Times, solve: &dyn Fn(&mut [f64], usize), m_mul: Times, k: usize, deflate: Option<&(dyn Fn(&mut [f64]) + Sync)>) -> Result<(Vec<f64>, Vec<f64>), String> {
    let k = k.min(n.saturating_sub(1));
    if k == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    let q = n.min((2 * k).max(k + 8));
    let mut x = start_vectors(n, q, 0x9E3779B97F4A7C15);
    let mut prev = vec![0.0; k];
    let mut lam = vec![0.0; q];
    for it in 0..80 {
        let mut y = vec![0.0; n * q];
        y.par_chunks_mut(n).enumerate().for_each(|(j, yj)| m_mul(&x[j * n..(j + 1) * n], yj));
        solve(&mut y, q);
        if let Some(d) = deflate {
            y.par_chunks_mut(n).for_each(|c| d(c));
        }
        x = y;
        let mut kx = vec![0.0; n * q];
        let mut mx = vec![0.0; n * q];
        kx.par_chunks_mut(n).enumerate().for_each(|(j, o)| k_mul(&x[j * n..(j + 1) * n], o));
        mx.par_chunks_mut(n).enumerate().for_each(|(j, o)| m_mul(&x[j * n..(j + 1) * n], o));
        let (mut kr, mut mr) = projected(&x, &kx, &mx, n, q);
        if !cholesky(&mut mr, q) {
            // a carried mass hundreds of times the body: the columns are nearly parallel, and their
            // products lose twice the digits the columns do. Made orthogonal first, they keep them
            orthonormal(&mut x, n, q, m_mul, deflate, it as u64)?;
            kx.par_chunks_mut(n).enumerate().for_each(|(j, o)| k_mul(&x[j * n..(j + 1) * n], o));
            mx.par_chunks_mut(n).enumerate().for_each(|(j, o)| m_mul(&x[j * n..(j + 1) * n], o));
            (kr, mr) = projected(&x, &kx, &mx, n, q);
            if !cholesky(&mut mr, q) {
                return Err("modes: the mass matrix lost definiteness".into());
            }
        }
        let mut c = reduce(&kr, &mr, q);
        let v = jacobi_eigen(&mut c, q);
        let mut order: Vec<usize> = (0..q).collect();
        order.sort_by(|&a, &b| c[a * q + a].total_cmp(&c[b * q + b]));
        let (phi, l) = back(&mr, &v, &c, &order, q);
        lam = l;
        x = combine(&x, &phi, n, q);
        let mut change: f64 = 0.0;
        for i in 0..k {
            change = change.max((lam[i] - prev[i]).abs() / lam[i].abs().max(1e-30));
        }
        prev.copy_from_slice(&lam[..k]);
        if it > 2 && change < 1e-10 {
            break;
        }
    }
    x.truncate(k * n);
    Ok((lam[..k].to_vec(), x))
}

/// The smallest positive load factors of (K + lam KG) phi = 0.
pub fn buckling_factors(k_mat: &LowerCsc, fac: &Direct, kg: &LowerCsc, k: usize) -> Result<Vec<f64>, String> {
    let n = k_mat.n;
    let k = k.min(n.saturating_sub(1));
    if k == 0 {
        return Ok(Vec::new());
    }
    let q = n.min(k + 6);
    // B = -KG
    let bmul = |x: &[f64], y: &mut [f64]| {
        kg.sym_mul(x, y);
        for v in y.iter_mut() {
            *v = -*v;
        }
    };
    let mut x = start_vectors(n, q, 0x2545F4914F6CDD1D);
    let mut prev = vec![0.0; k];
    for it in 0..80 {
        let mut y = vec![0.0; n * q];
        y.par_chunks_mut(n).enumerate().for_each(|(j, yj)| bmul(&x[j * n..(j + 1) * n], yj));
        fac.solve(&mut y, q);
        x = y;
        let mut kx = vec![0.0; n * q];
        let mut bx = vec![0.0; n * q];
        kx.par_chunks_mut(n).enumerate().for_each(|(j, o)| k_mat.sym_mul(&x[j * n..(j + 1) * n], o));
        bx.par_chunks_mut(n).enumerate().for_each(|(j, o)| bmul(&x[j * n..(j + 1) * n], o));
        let (mut kr, br) = projected(&x, &kx, &bx, n, q);
        if !cholesky(&mut kr, q) {
            return Err("buckling: the stiffness lost definiteness".into());
        }
        let mut c = reduce(&br, &kr, q);
        let v = jacobi_eigen(&mut c, q);
        let mut order: Vec<usize> = (0..q).collect();
        // by |theta|, largest first: the dominant ones are what the iteration resolves
        order.sort_by(|&a, &b| c[b * q + b].abs().total_cmp(&c[a * q + a].abs()));
        let (phi, th) = back(&kr, &v, &c, &order, q);
        x = combine(&x, &phi, n, q);
        let mut pos: Vec<f64> = th.iter().copied().filter(|t| *t > 0.0).collect();
        pos.sort_by(|a, b| b.total_cmp(a));
        let mut change: f64 = 0.0;
        for i in 0..k.min(pos.len()) {
            change = change.max((pos[i] - prev[i]).abs() / pos[i].max(1e-30));
        }
        for i in 0..k {
            prev[i] = if i < pos.len() { pos[i] } else { 0.0 };
        }
        if it > 3 && change < 1e-3 {
            break;
        }
        if it > 8 && !pos.is_empty() && 1.0 / pos[0] > 100.0 && change < 1e-2 {
            break;
        }
    }
    let mut out: Vec<f64> = prev.iter().filter(|t| **t > 0.0).map(|t| 1.0 / t).collect();
    out.sort_by(f64::total_cmp);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_few_very_heavy_places_do_not_hide_the_other_modes() {
        // springs of 1, 2, 3 .. on masses of 1, the first six ten thousand million times heavier: known
        // answers i / m, the heavy six first and then 7, 8, 9
        let n = 60;
        let mass = |i: usize| if i < 6 { 1e10 } else { 1.0 };
        let k_mul = |x: &[f64], y: &mut [f64]| (0..n).for_each(|i| y[i] = (i + 1) as f64 * x[i]);
        let m_mul = |x: &[f64], y: &mut [f64]| (0..n).for_each(|i| y[i] = mass(i) * x[i]);
        let solve = |y: &mut [f64], _q: usize| y.chunks_mut(n).for_each(|c| (0..n).for_each(|i| c[i] /= (i + 1) as f64));
        let (lam, x) = lowest_shapes_of(n, &k_mul, &solve, &m_mul, 9, None).unwrap();
        for (j, l) in lam.iter().enumerate() {
            let want = (j + 1) as f64 / mass(j);
            assert!((l - want).abs() < 1e-6 * want, "mode {j}: {l} against {want}");
            let own = x[j * n + j] * mass(j).sqrt();
            assert!((own.abs() - 1.0).abs() < 1e-4, "mode {j} shape: {own}");
        }
    }
}
