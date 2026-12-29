// mechfaber-femx: MechFaber's finite element engine
// Copyright (c) 2026-27 Argentron Technologies Private Limited,
// to the extent copyright applies.
// SPDX-License-Identifier: AGPL-3.0-only
//
// This file is part of mechfaber-femx, which is free software: you can redistribute it
// and/or modify it under the terms of the GNU Affero General Public License, version 3
// only, as published by the Free Software Foundation. It is distributed WITHOUT ANY
// WARRANTY; see the file LICENSE for more details.
//
// Alternatively, this file may be used under the terms of a written commercial licence
// agreement with Argentron Technologies Private Limited. See the file NOTICE.

//! A PIECE OF THE PART: the body inside a box round a hot spot, solved alone on finer meshes with its cut
//! faces held at the displacements the whole part's solve found there (submodelling; Cook, Malkus, Plesha
//! and Witt, *Concepts and Applications of Finite Element Analysis*, 4th ed. 2002, §10.4).
//!
//! A stress check needs the mesh fine only within a millimetre or so of a spot. What the rest of the part
//! does to that spot goes through the cut, and the displacements there are the first mesh's in any case: a
//! whole part meshed again with one fine spot has the first mesh's elements everywhere else.

use std::collections::HashMap;

use fieldcraft_mesh::tet::geometry::AnalyticSurface;

use crate::join::Soup;
use crate::mesh::{Sound, TetMesh};
use crate::quad::{self, P};

/// A piece's surface: the part's within the box, closed by the cuts.
pub struct Cut {
    pub soup: Soup,
    pub by_face: Vec<Option<AnalyticSurface>>,
}

/// Where between `a` and `b` a plane across an axis stands furthest from every coordinate in `v` (sorted):
/// a plane along a face, or through a corner, leaves shavings no mesh can follow.
fn clear(v: &[f64], a: f64, b: f64) -> f64 {
    const TRIES: usize = 65;
    let away = |c: f64| {
        let i = v.partition_point(|x| *x < c);
        let near = |i: usize| v.get(i).map_or(f64::INFINITY, |x| (x - c).abs());
        near(i).min(if i > 0 { near(i - 1) } else { f64::INFINITY })
    };
    let at = |i: usize| a + (b - a) * i as f64 / (TRIES - 1) as f64;
    // (the first of equals, so that a plane that is clear anywhere stays where it was asked)
    let mut best = (at(0), away(at(0)));
    for i in 1..TRIES {
        let d = away(at(i));
        if d > best.1 {
            best = (at(i), d);
        }
    }
    best.0
}

/// The parts within `reach` of `c` (down and up each axis), or up to `give` further, all cut by the same planes: those of
/// which something is left, each with its number, and the planes that met any (the axis across, and where).
/// None where nothing is cut off.
#[allow(clippy::type_complexity)]
pub fn cut(parts: &[Sound], c: P, reach: [[f64; 2]; 3], give: f64) -> Result<Option<(Vec<(usize, Cut)>, Vec<(usize, f64)>)>, String> {
    let mut left: Vec<(usize, Vec<P>, Vec<([u32; 3], u32)>, Vec<Option<AnalyticSurface>>)> = parts
        .iter()
        .enumerate()
        .map(|(i, part)| {
            let (points, triangles, tags, analytic) = part.parts();
            let mut by_face = analytic.to_vec();
            by_face.resize(by_face.len().max(tags.iter().map(|t| *t as usize + 1).max().unwrap_or(0)), None);
            (i, points.to_vec(), triangles.iter().copied().zip(tags.iter().copied()).collect(), by_face)
        })
        .collect();
    let mut planes = Vec::new();
    for k in 0..3 {
        let mut along: Vec<f64> = parts.iter().flat_map(|p| p.parts().0.iter().map(|p| p[k])).collect();
        along.sort_by(f64::total_cmp);
        for up in [false, true] {
            let s = if up { 1.0 } else { -1.0 };
            let half = reach[k][usize::from(up)];
            let at = clear(&along, c[k] + s * half, c[k] + s * (half + give));
            let mut met = false;
            for (_, x, tris, by_face) in &mut left {
                if !tris.iter().any(|(t, _)| t.iter().any(|v| s * (x[*v as usize][k] - at) > 0.0)) {
                    continue;
                }
                met = true;
                *tris = half_of(x, std::mem::take(tris), k, s, at, by_face.len() as u32)?;
                let mut n = [0.0; 3];
                n[k] = s;
                let mut o = c;
                o[k] = at;
                by_face.push(Some(AnalyticSurface::Plane { normal: n, point: o }));
            }
            left.retain(|l| !l.2.is_empty());
            if left.is_empty() {
                return Err("nothing of the part is in the box".into());
            }
            if met {
                planes.push((k, at));
            }
        }
    }
    if planes.is_empty() {
        return Ok(None);
    }
    Ok(Some((left.into_iter().map(|(i, x, tris, by_face)| (i, packed(&x, tris, by_face))).collect(), planes)))
}

fn packed(x: &[P], mut tris: Vec<([u32; 3], u32)>, by_face: Vec<Option<AnalyticSurface>>) -> Cut {
    // the points still used
    let mut to = vec![u32::MAX; x.len()];
    let mut positions = Vec::new();
    for (t, _) in &mut tris {
        for v in t {
            let q = &mut to[*v as usize];
            if *q == u32::MAX {
                *q = positions.len() as u32;
                positions.push(x[*v as usize]);
            }
            *v = *q;
        }
    }
    let (triangles, tri_face) = tris.into_iter().unzip();
    Cut { soup: Soup { positions, triangles, tri_face, weld_distance: 0.0 }, by_face }
}

/// The closed surface on the near side of a plane across axis `k` at `at` (`s`: the way out), its cut closed
/// with triangles tagged `tag`.
fn half_of(x: &mut Vec<P>, tris: Vec<([u32; 3], u32)>, k: usize, s: f64, at: f64, tag: u32) -> Result<Vec<([u32; 3], u32)>, String> {
    if x.iter().any(|p| p[k] == at) && tris.iter().any(|(t, _)| t.iter().any(|v| x[*v as usize][k] == at)) {
        return Err("the cut runs through a corner".into());
    }
    let mut kept = Vec::with_capacity(tris.len());
    let mut on: HashMap<(u32, u32), u32> = HashMap::new();
    // the cut's edges, each the way round its own face goes
    let mut next: HashMap<u32, u32> = HashMap::new();
    let mut starts = Vec::new();
    for (t, f) in tris {
        let out = t.map(|v| s * (x[v as usize][k] - at) > 0.0);
        match out.iter().filter(|o| **o).count() {
            0 => kept.push((t, f)),
            3 => {}
            n => {
                // `a` is alone on its side
                let i = (0..3).find(|&i| out[i] == (n == 1)).unwrap_or(0);
                let (a, b, c) = (t[i], t[(i + 1) % 3], t[(i + 2) % 3]);
                let mut point = |u: u32, v: u32| {
                    let key = (u.min(v), u.max(v));
                    *on.entry(key).or_insert_with(|| {
                        let (p, q) = (x[key.0 as usize], x[key.1 as usize]);
                        let w = (at - p[k]) / (q[k] - p[k]);
                        let mut m = [0, 1, 2].map(|j| p[j] + w * (q[j] - p[j]));
                        m[k] = at;
                        x.push(m);
                        x.len() as u32 - 1
                    })
                };
                let (ab, ca) = (point(a, b), point(c, a));
                let (from, to) = if n == 1 {
                    kept.push(([ab, b, c], f));
                    kept.push(([ab, c, ca], f));
                    (ab, ca)
                } else {
                    kept.push(([a, ab, ca], f));
                    (ca, ab)
                };
                if next.insert(from, to).is_some() {
                    return Err("the cut runs where the part touches itself".into());
                }
                starts.push(from);
            }
        }
    }
    // the rings of the cut, seen from outside: round the body one way, round a hole the other
    let (u, v) = if s > 0.0 { ((k + 1) % 3, (k + 2) % 3) } else { ((k + 2) % 3, (k + 1) % 3) };
    let flat = |i: u32| [x[i as usize][u], x[i as usize][v]];
    let area = |l: &[u32]| {
        let o = flat(l[0]);
        (0..l.len()).map(|i| (flat(l[i]), flat(l[(i + 1) % l.len()]))).map(|(a, b)| 0.5 * ((a[0] - o[0]) * (b[1] - o[1]) - (b[0] - o[0]) * (a[1] - o[1]))).sum::<f64>()
    };
    let (mut outer, mut holes): (Vec<(f64, Vec<Vec<u32>>)>, Vec<Vec<u32>>) = Default::default();
    for a in starts {
        let mut ring = Vec::new();
        let mut p = a;
        while let Some(q) = next.remove(&p) {
            ring.push(p);
            p = q;
        }
        if ring.is_empty() {
            continue;
        }
        if p != a || ring.len() < 3 {
            return Err("the cut does not close".into());
        }
        let w = area(&ring);
        if w > 0.0 { outer.push((w, vec![ring])) } else { holes.push(ring) }
    }
    outer.sort_by(|a, b| a.0.total_cmp(&b.0));
    for h in holes {
        let p = flat(h[0]);
        let inside = |l: &[u32]| {
            (0..l.len()).filter(|&i| {
                let (a, b) = (flat(l[i]), flat(l[(i + 1) % l.len()]));
                (a[1] > p[1]) != (b[1] > p[1]) && p[0] < a[0] + (p[1] - a[1]) / (b[1] - a[1]) * (b[0] - a[0])
            }).count() % 2 == 1
        };
        outer.iter_mut().find(|o| inside(&o.1[0])).ok_or("a hole of the cut lies in no part of it")?.1.push(h);
    }
    for (_, rings) in &outer {
        let ids: Vec<u32> = rings.iter().flatten().copied().collect();
        let given: Vec<Vec<[f64; 2]>> = rings.iter().map(|r| r.iter().map(|i| flat(*i)).collect()).collect();
        for t in fieldcraft_mesh::quad::fill_loops(&given).map_err(|e| format!("the cut: {e}"))? {
            kept.push((t.map(|i| ids[i as usize]), tag));
        }
    }
    Ok(kept)
}

/// The displacements a mesh was solved for, at any place in it.
pub struct Field {
    x: Vec<P>,
    tets: Vec<[u32; 10]>,
    u: Vec<f64>,
    cell: f64,
    cells: HashMap<[i64; 3], Vec<u32>>,
}

impl Field {
    /// One of each part that is a mesh of its own: where two meet, each moves its own way.
    pub fn each(m: TetMesh, u: Vec<f64>) -> Vec<Field> {
        let Some(most) = m.node_part.iter().max() else { return vec![Field::new(m.x, m.tets, u, m.size)] };
        (0..=*most)
            .map(|p| {
                let tets = m.tets.iter().filter(|t| m.node_part[t[0] as usize] == p).copied().collect();
                Field::new(m.x.clone(), tets, u.clone(), m.size)
            })
            .collect()
    }

    fn new(x: Vec<P>, tets: Vec<[u32; 10]>, u: Vec<f64>, size: f64) -> Field {
        let mut f = Field { cell: size.max(1e-6), x, tets, u, cells: HashMap::new() };
        for (i, t) in f.tets.iter().enumerate() {
            let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
            for v in t {
                for k in 0..3 {
                    lo[k] = lo[k].min(f.x[*v as usize][k]);
                    hi[k] = hi[k].max(f.x[*v as usize][k]);
                }
            }
            let (a, b) = (lo.map(|v| (v / f.cell).floor() as i64), hi.map(|v| (v / f.cell).floor() as i64));
            for i0 in a[0]..=b[0] {
                for i1 in a[1]..=b[1] {
                    for i2 in a[2]..=b[2] {
                        f.cells.entry([i0, i1, i2]).or_default().push(i as u32);
                    }
                }
            }
        }
        f
    }

    /// Where `p` lies in an element (barycentric), its curved edges followed.
    fn inside(&self, t: &[u32; 10], p: P) -> Option<[f64; 4]> {
        let xe: [P; 10] = std::array::from_fn(|a| self.x[t[a] as usize]);
        let mut l = [0.25; 4];
        for _ in 0..8 {
            let (n, dn) = quad::tet10_shape(l);
            let mut r = p;
            let mut j = [[0.0; 3]; 3];
            for a in 0..10 {
                for q in 0..3 {
                    r[q] -= n[a] * xe[a][q];
                    for c in 0..3 {
                        j[q][c] += xe[a][q] * dn[a][c];
                    }
                }
            }
            let det3 = |m: &[[f64; 3]; 3]| m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
            let det = det3(&j);
            if det.abs() < 1e-300 {
                return None;
            }
            let d: [f64; 3] = std::array::from_fn(|c| {
                let mut m = j;
                (0..3).for_each(|q| m[q][c] = r[q]);
                det3(&m) / det
            });
            (0..3).for_each(|c| l[c + 1] += d[c]);
            l[0] = 1.0 - l[1] - l[2] - l[3];
            if l.iter().any(|v| !v.is_finite() || v.abs() > 50.0) {
                return None;
            }
            if d.iter().all(|v| v.abs() < 1e-10) {
                break;
            }
        }
        Some(l)
    }

    /// The displacement at `p`: in the element it lies in, or, just off the mesh (two meshes follow a curved
    /// face a little differently), in the one it is least outside of.
    pub fn at(&self, p: P) -> Option<P> {
        let c = p.map(|v| (v / self.cell).floor() as i64);
        let mut best: Option<(f64, u32, [f64; 4])> = None;
        for ring in 0..2i64 {
            for i in -ring..=ring {
                for j in -ring..=ring {
                    for k in -ring..=ring {
                        for &t in self.cells.get(&[c[0] + i, c[1] + j, c[2] + k]).into_iter().flatten() {
                            let Some(l) = self.inside(&self.tets[t as usize], p) else { continue };
                            let least = l.iter().copied().fold(f64::INFINITY, f64::min);
                            if best.is_none_or(|b| least > b.0) {
                                best = Some((least, t, l));
                            }
                        }
                        if best.is_some_and(|b| b.0 >= -1e-9) {
                            break;
                        }
                    }
                }
            }
            if best.is_some_and(|b| b.0 >= -0.05) {
                break;
            }
        }
        let (least, t, l) = best?;
        if least < -0.5 {
            return None;
        }
        let (n, _) = quad::tet10_shape(l);
        let mut u = [0.0; 3];
        for (a, v) in self.tets[t as usize].iter().enumerate() {
            for q in 0..3 {
                u[q] += n[a] * self.u[3 * *v as usize + q];
            }
        }
        Some(u)
    }
}

/// How a piece is held and loaded: by the whole part's displacements on the cuts, and with each load spread
/// over all the area it had there.
pub struct Held<'a> {
    pub planes: &'a [(usize, f64)],
    /// The whole's displacements, by part where the parts are meshed apart.
    pub fields: &'a [Field],
    /// Which of the whole's parts each of the piece's is, and their names.
    pub parts: &'a [usize],
    pub names: &'a [String],
    pub areas: &'a HashMap<String, f64>,
    /// How far along its axis each bolt's or pin's bore goes in the whole.
    pub bores: &'a HashMap<String, (f64, f64)>,
}

impl Held<'_> {
    /// The nodes of the faces the piece was cut at.
    pub fn nodes(&self, m: &TetMesh) -> Vec<u32> {
        let mut on: Vec<u32> = m.bfaces.iter().filter(|f| self.cuts(m, f)).flatten().copied().collect();
        on.sort_unstable();
        on.dedup();
        on
    }

    /// The whole's displacement at node `k` of the piece's mesh.
    pub fn at(&self, m: &TetMesh, k: u32) -> Option<P> {
        self.moved(m.node_part.get(k as usize).copied(), m.x[k as usize])
    }

    /// The whole's displacement at a place in the piece's part `part` (none: its parts are one mesh).
    pub fn moved(&self, part: Option<u16>, x: P) -> Option<P> {
        // (parts that are one mesh in the whole have one field, though a piece of them may be meshed apart)
        let part = if self.fields.len() == 1 { 0 } else { part.map_or(0, |p| self.parts[p as usize]) };
        self.fields.get(part)?.at(x)
    }

    /// Whether a boundary face is a cut and not the part's own.
    pub fn cuts(&self, m: &TetMesh, f: &[u32; 6]) -> bool {
        self.planes.iter().any(|(k, at)| f.iter().all(|v| (m.x[*v as usize][*k] - at).abs() < 1e-7 * (1.0 + at.abs())))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A 10 x 10 x 10 block with a square hole of 4 through it along z.
    fn holed() -> (Vec<P>, Vec<([u32; 3], u32)>) {
        let ring = |r: f64, z: f64| [[-r, -r, z], [r, -r, z], [r, r, z], [-r, r, z]];
        let x: Vec<P> = [ring(5.0, -5.0), ring(5.0, 5.0), ring(2.0, -5.0), ring(2.0, 5.0)].concat();
        let mut t = Vec::new();
        for i in 0..4u32 {
            let j = (i + 1) % 4;
            for q in [[i, j, 4 + j, 4 + i], [8 + j, 8 + i, 12 + i, 12 + j], [4 + i, 4 + j, 12 + j, 12 + i], [j, i, 8 + i, 8 + j]] {
                t.push(([q[0], q[1], q[2]], 0));
                t.push(([q[0], q[2], q[3]], 0));
            }
        }
        (x, t)
    }

    fn volume(x: &[P], t: &[([u32; 3], u32)]) -> f64 {
        t.iter().map(|(t, _)| {
            let [a, b, c] = t.map(|v| x[v as usize]);
            (a[0] * (b[1] * c[2] - b[2] * c[1]) + a[1] * (b[2] * c[0] - b[0] * c[2]) + a[2] * (b[0] * c[1] - b[1] * c[0])) / 6.0
        }).sum()
    }

    fn closed(t: &[([u32; 3], u32)]) -> bool {
        let mut e: HashMap<(u32, u32), i32> = HashMap::new();
        for (t, _) in t {
            for i in 0..3 {
                *e.entry((t[i], t[(i + 1) % 3])).or_default() += 1;
            }
        }
        e.iter().all(|(k, n)| *n == 1 && e.get(&(k.1, k.0)) == Some(&1))
    }

    #[test]
    fn a_cut_across_a_hole_is_closed_round_it() {
        let (mut x, t) = holed();
        assert!((volume(&x, &t) - 840.0).abs() < 1e-9);
        for (k, s, at, left) in [(2, 1.0, 1.25, 84.0 * 6.25), (2, -1.0, 1.25, 84.0 * 3.75), (0, 1.0, 0.5, 450.0)] {
            let h = half_of(&mut x, t.clone(), k, s, at, 9).unwrap();
            assert!(closed(&h), "axis {k}, side {s}");
            assert!((volume(&x, &h) - left).abs() < 1e-9, "axis {k}, side {s}: {}", volume(&x, &h));
        }
        // and one cut crossing another's (not at 0.5, where the first makes a point)
        let once = half_of(&mut x, t, 2, 1.0, 1.25, 9).unwrap();
        let twice = half_of(&mut x, once, 0, 1.0, 0.6, 10).unwrap();
        assert!(closed(&twice));
        assert!((volume(&x, &twice) - 45.6 * 6.25).abs() < 1e-9, "{}", volume(&x, &twice));
    }

    #[test]
    fn a_plane_keeps_clear_of_the_faces_beside_it() {
        let v = [0.0, 1.0, 2.0, 2.4, 5.0];
        assert_eq!(clear(&v, 7.0, 8.0), 8.0);
        assert!((clear(&v, 2.0, 5.0) - 3.7).abs() < 0.05);
    }
}
