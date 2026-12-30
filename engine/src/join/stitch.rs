// Adapted from FieldCraft, crates/geometry/src/stitch.rs (commit 2c3064e7, MIT OR Apache-2.0,
// Copyright (c) 2026 FieldCraft contributors). Changes: a local `Soup` instead of
// fieldcraft-geometry's SurfaceMesh, errors as strings, the report and test helpers left out.
// See ../../ATTRIBUTION.md.

//! Stitching: closing the gaps of a triangulated surface under a tolerance, so it is watertight.
//! 1. **Vertices.** Points on open edges closer than the tolerance become one point (the first in
//!    index order), and triangles that collapse go.
//! 2. **T-junctions.** A point on an open edge that lies within the tolerance of the inside of
//!    another open edge splits that edge's triangle in two through it.
//!
//! Only open edges are touched; tags stay with the triangles. Deterministic: no hash-order
//! iteration (a grid in a `BTreeMap`, points in index order).

use std::collections::BTreeMap;

use super::Soup;

/// A point is inside an edge when its parameter is this far from the ends.
const INSIDE: f64 = 1e-9;
/// Most vertices a surface stitched may have.
const MAX_VERTICES: usize = 20_000_000;
/// Most grid cells the T-junction search visits in one pass.
const MAX_CELL_VISITS: usize = 200_000_000;
/// Most passes splitting T-junctions (each split can open another).
const MAX_PASSES: usize = 16;

fn dist2(a: [f64; 3], b: [f64; 3]) -> f64 {
    (0..3).map(|k| (a[k] - b[k]).powi(2)).sum()
}

/// For each point of `points` (indices into `positions`, in increasing order), the first of them
/// within `d` (in that order): a grid of cell `d`; identical coordinates only for `d` = 0.
fn cluster(positions: &[[f64; 3]], points: &[usize], d: f64) -> BTreeMap<usize, usize> {
    let mut rep = BTreeMap::new();
    if !(d > 0.0) {
        let mut first: BTreeMap<[u64; 3], usize> = BTreeMap::new();
        for &i in points {
            let Some(p) = positions.get(i) else { continue };
            rep.insert(i, *first.entry(p.map(f64::to_bits)).or_insert(i));
        }
        return rep;
    }
    let cell = |p: [f64; 3]| p.map(|c| (c / d).floor() as i64);
    let mut grid: BTreeMap<[i64; 3], Vec<usize>> = BTreeMap::new();
    for &i in points {
        let Some(&p) = positions.get(i) else { continue };
        let c = cell(p);
        let mut found: Option<usize> = None;
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    for &j in grid.get(&[c[0] + dx, c[1] + dy, c[2] + dz]).into_iter().flatten() {
                        if positions.get(j).is_some_and(|&q| dist2(p, q) <= d * d) && found.is_none_or(|f| j < f) {
                            found = Some(j);
                        }
                    }
                }
            }
        }
        match found {
            Some(j) => {
                rep.insert(i, j);
            }
            None => {
                grid.entry(c).or_default().push(i);
                rep.insert(i, i);
            }
        }
    }
    rep
}

/// The open edges of `triangles`: undirected sides on one triangle only, as (low, high) with
/// the triangle and its side.
fn open_edges(triangles: &[[u32; 3]]) -> Vec<((u32, u32), usize, usize)> {
    let mut sides: BTreeMap<(u32, u32), Vec<(usize, usize)>> = BTreeMap::new();
    for (t, tri) in triangles.iter().enumerate() {
        for k in 0..3 {
            let (a, b) = (tri[k], tri[(k + 1) % 3]);
            sides.entry((a.min(b), a.max(b))).or_default().push((t, k));
        }
    }
    sides.into_iter().filter_map(|(e, on)| if let [(t, k)] = on.as_slice() { Some((e, *t, *k)) } else { None }).collect()
}

/// `mesh` with its gaps under `tolerance` (mm) closed.
pub fn stitch(mesh: &Soup, tolerance: f64) -> Result<Soup, String> {
    if !(tolerance > 0.0 && tolerance.is_finite()) {
        return Err("the stitch tolerance must be a finite, positive length".into());
    }
    if mesh.positions.len() > MAX_VERTICES {
        return Err(format!("a surface stitched has at most {MAX_VERTICES} vertices"));
    }
    let n = u32::try_from(mesh.positions.len()).map_err(|_| "too many vertices".to_string())?;
    if mesh.triangles.iter().flatten().any(|&v| v >= n) || mesh.tri_face.len() != mesh.triangles.len() {
        return Err("the surface has a triangle with a vertex out of range, or triangles without tags".into());
    }
    let mut out = mesh.clone();
    // Copies of one point (within the surface's own weld distance) are one point first.
    let all: Vec<usize> = (0..mesh.positions.len()).collect();
    let same = cluster(&mesh.positions, &all, mesh.weld_distance.max(0.0));
    let canon = |v: u32, map: &BTreeMap<usize, usize>| map.get(&(v as usize)).map_or(v, |&r| r as u32);
    for t in &mut out.triangles {
        *t = t.map(|v| canon(v, &same));
    }
    // 1. Open points within the tolerance are one point.
    let open = open_edges(&out.triangles);
    let mut points: Vec<usize> = open.iter().flat_map(|((a, b), _, _)| [*a as usize, *b as usize]).collect();
    points.sort_unstable();
    points.dedup();
    let snap = cluster(&out.positions, &points, tolerance);
    for t in &mut out.triangles {
        *t = t.map(|v| canon(v, &snap));
    }
    let keep: Vec<bool> = out.triangles.iter().map(|t| t[0] != t[1] && t[1] != t[2] && t[0] != t[2]).collect();
    let mut k = keep.iter();
    out.triangles.retain(|_| k.next().copied().unwrap_or(false));
    let mut k = keep.iter();
    out.tri_face.retain(|_| k.next().copied().unwrap_or(false));
    // 2. T-junctions: an open point on the inside of another open edge splits its triangle.
    for _ in 0..MAX_PASSES {
        let open = open_edges(&out.triangles);
        let mut points: Vec<u32> = open.iter().flat_map(|((a, b), _, _)| [*a, *b]).collect();
        points.sort_unstable();
        points.dedup();
        let lengths: f64 =
            open.iter().filter_map(|((a, b), _, _)| Some(dist2(*out.positions.get(*a as usize)?, *out.positions.get(*b as usize)?).sqrt())).sum();
        let cell = (lengths / open.len().max(1) as f64).max(tolerance);
        let key = |p: [f64; 3]| p.map(|c| (c / cell).floor() as i64);
        let mut grid: BTreeMap<[i64; 3], Vec<u32>> = BTreeMap::new();
        for &v in &points {
            if let Some(&p) = out.positions.get(v as usize) {
                grid.entry(key(p)).or_default().push(v);
            }
        }
        let mut visits = 0usize;
        let mut splits: BTreeMap<usize, (usize, u32)> = BTreeMap::new();
        for ((a, b), t, side) in &open {
            let (Some(&pa), Some(&pb)) = (out.positions.get(*a as usize), out.positions.get(*b as usize)) else { continue };
            let ab = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
            let l2 = dist2(pa, pb);
            if !(l2 > 0.0) {
                continue;
            }
            let mut best: Option<(f64, u32)> = None;
            let lo = key([0, 1, 2].map(|k| pa[k].min(pb[k]) - tolerance));
            let hi = key([0, 1, 2].map(|k| pa[k].max(pb[k]) + tolerance));
            let span = (0..3).map(|k| usize::try_from(hi[k] - lo[k] + 1).unwrap_or(usize::MAX)).fold(1usize, usize::saturating_mul);
            visits = visits.saturating_add(span);
            if visits > MAX_CELL_VISITS {
                return Err(format!("the open edges are too many or too uneven to stitch ({} open edges)", open.len()));
            }
            let near = (lo[0]..=hi[0])
                .flat_map(|x| (lo[1]..=hi[1]).flat_map(move |y| (lo[2]..=hi[2]).map(move |z| [x, y, z])))
                .flat_map(|c| grid.get(&c).into_iter().flatten().copied());
            for v in near {
                if v == *a || v == *b {
                    continue;
                }
                let Some(&p) = out.positions.get(v as usize) else { continue };
                let s = ((p[0] - pa[0]) * ab[0] + (p[1] - pa[1]) * ab[1] + (p[2] - pa[2]) * ab[2]) / l2;
                if !(s > INSIDE && s < 1.0 - INSIDE) {
                    continue;
                }
                let q = [pa[0] + s * ab[0], pa[1] + s * ab[1], pa[2] + s * ab[2]];
                if dist2(p, q) <= tolerance * tolerance && best.is_none_or(|(bs, _)| s < bs) {
                    best = Some((s, v));
                }
            }
            if let Some((_, v)) = best {
                splits.entry(*t).or_insert((*side, v));
            }
        }
        if splits.is_empty() {
            break;
        }
        for (t, (side, v)) in splits {
            let (Some(&tri), Some(&tag)) = (out.triangles.get(t), out.tri_face.get(t)) else { continue };
            let (a, b, c) = (tri[side], tri[(side + 1) % 3], tri[(side + 2) % 3]);
            if let Some(slot) = out.triangles.get_mut(t) {
                *slot = [a, v, c];
            }
            out.triangles.push([v, b, c]);
            out.tri_face.push(tag);
        }
    }
    Ok(out)
}
