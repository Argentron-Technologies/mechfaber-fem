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

//! The surface at the size of the mesh, before anything is filled: a tessellation far finer than
//! the elements asked for (or made of needles) is brought to their size first, as a mesher that
//! starts from the solid's own faces does, so that the constrained tetrahedralization has a few
//! thousand well shaped triangles to conform to in place of hundreds of thousands of needles.
//!
//! Short edges are collapsed, long ones split, diagonals turned and points evened out (M. Botsch,
//! L. Kobbelt, *A remeshing approach to multiresolution modeling*, SGP 2004), under rules that keep
//! the shape:
//! - a point is a corner (kept), on a curve between faces (it goes only along that curve) or inside
//!   a face; no curve is shortened, joined to another or taken away;
//! - every point of the surface given that is taken out stays with the triangle that stands for it
//!   (A. Ciampalini et al., *Multiresolution decimation based on global error*, The Visual Computer
//!   13, 1997), and a change that would leave one further than the tolerance from its triangle, or a
//!   curve's point from its curve, is not made;
//! - every new point is put on the surface given;
//! - a strip far narrower than the elements (a tiny fillet, a lip) is taken into the faces beside it
//!   where that, too, keeps every point given within the tolerance. The tolerance goes with the
//!   local size, so where the mesh is refined the strip is there again.
//!
//! The result is only where the mesh STARTS from. The size field, the thin walls and every later
//! position on a face or a curve are still taken from the surface given and the exact faces
//! ([`fieldcraft_mesh::tet::quality_mesh_on`]).


use fieldcraft_mesh::surface::BoundarySurface;
use fieldcraft_mesh::tet::complex::IdMap;
use fieldcraft_mesh::tet::geometry::{BoundaryGeometry, Tessellation, closest_on_segment, closest_on_triangle};

use crate::quad::P;

/// Shorter than this much of the size, an edge is collapsed; longer than that much, split.
const SHORT: f64 = 0.7;
const LONG: f64 = 1.4;
/// A triangle this well shaped (1: equilateral) may be made of a better one.
const GOOD: f64 = 0.3;
/// The cosine of the most a triangle may turn in one change (25 degrees).
const TURN: f64 = 0.906;
/// The same where a narrow strip is taken into its neighbours (60 degrees): the strip's own
/// triangles turn as they go.
const TURN_NARROW: f64 = 0.5;
/// Narrower than this much of the size, a strip may be taken into the faces beside it.
const NARROW: f64 = 0.15;
/// The most rounds of splitting edges that the points' tetrahedralization lacks.
const ROUNDS: usize = 20;
/// The cosine of the bend at which a curve's point is a corner (30 degrees).
const BEND: f64 = 0.866;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
enum Kind {
    Corner,
    Curve,
    Face,
}

/// What came of it.
#[derive(Clone, Copy, Debug, Default)]
pub struct Done {
    pub collapsed: usize,
    pub split: usize,
    pub turned: usize,
    /// Edges collapsed across a strip narrower than the elements.
    pub absorbed: usize,
    /// Edges split because the points' own tetrahedralization lacked them, and in how many rounds.
    pub fitted: usize,
    pub rounds: usize,
}

type Curve = ([u32; 2], Vec<u32>);

struct Skin<'a> {
    given: &'a [P],
    x: Vec<P>,
    tri: Vec<[u32; 3]>,
    tag: Vec<u32>,
    alive: Vec<bool>,
    around: Vec<Vec<u32>>,
    kind: Vec<Kind>,
    /// The points of the surface given that each triangle stands for.
    held: Vec<Vec<u32>>,
    /// The curves' edges: the faces they part and the points given that each stands for.
    curve: IdMap<(u32, u32), Curve>,
    /// The points beside each along its curves.
    along: Vec<Vec<u32>>,
    size: &'a (dyn Fn(P) -> f64 + Sync),
    tol: &'a (dyn Fn(P) -> f64 + Sync),
    /// Points that stay where they are, whatever else goes.
    fixed: Vec<bool>,
    /// The triangles by the cells their boxes meet, while strips are taken in (some may have gone).
    cells: IdMap<[i32; 3], Vec<u32>>,
    cell: f64,
}

/// Two sheets of the skin are kept at least this much of the size apart where a strip goes.
const APART: f64 = 0.01;
/// The cosine of the bend past which two triangles beside each other are folded (150 degrees: a
/// wedge of 30).
const FOLD: f64 = -0.866;

fn sub(a: P, b: P) -> P {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn dot(a: P, b: P) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: P, b: P) -> P {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn norm(a: P) -> f64 {
    dot(a, a).sqrt()
}
fn dist(a: P, b: P) -> f64 {
    norm(sub(a, b))
}
fn mid(a: P, b: P) -> P {
    [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]), 0.5 * (a[2] + b[2])]
}
fn key(a: u32, b: u32) -> (u32, u32) {
    (a.min(b), a.max(b))
}
/// Twice the area vector.
fn area(c: [P; 3]) -> P {
    cross(sub(c[1], c[0]), sub(c[2], c[0]))
}
fn shape(c: [P; 3]) -> f64 {
    let e = [sub(c[1], c[0]), sub(c[2], c[1]), sub(c[0], c[2])];
    2.0 * 3f64.sqrt() * norm(area(c)) / e.iter().map(|v| dot(*v, *v)).sum::<f64>().max(1e-300)
}

impl Skin<'_> {
    fn corners(&self, t: [u32; 3]) -> [P; 3] {
        t.map(|v| self.x[v as usize])
    }

    fn ring(&self, v: u32) -> Vec<u32> {
        let mut r: Vec<u32> = self.around[v as usize].iter().flat_map(|&t| self.tri[t as usize]).filter(|&w| w != v).collect();
        r.sort_unstable();
        r.dedup();
        r
    }

    fn beside(&self, a: u32, b: u32) -> Vec<u32> {
        self.around[a as usize].iter().copied().filter(|&t| self.tri[t as usize].contains(&b)).collect()
    }

    /// Every edge once, in no order that matters.
    fn list_edges(&self) -> Vec<(u32, u32)> {
        let live = self.tri.iter().zip(&self.alive).filter(|(_, a)| **a);
        live.flat_map(|(t, _)| (0..3).map(move |k| (t[k], t[(k + 1) % 3]))).filter(|(a, b)| a < b).collect()
    }

    /// Every edge with its length over the size there, the shortest first.
    fn edges(&self) -> Vec<(f64, u32, u32)> {
        let mut out = Vec::new();
        for (t, tri) in self.tri.iter().enumerate() {
            if !self.alive[t] {
                continue;
            }
            for k in 0..3 {
                let (a, b) = (tri[k], tri[(k + 1) % 3]);
                if a < b {
                    let (p, q) = (self.x[a as usize], self.x[b as usize]);
                    out.push((dist(p, q) / (self.size)(mid(p, q)), a, b));
                }
            }
        }
        out.sort_by(|p, q| p.0.total_cmp(&q.0).then(p.1.cmp(&q.1)).then(p.2.cmp(&q.2)));
        out
    }

    /// Share the points `pts` out over the triangles `new` (of their own face): the nearest takes
    /// each, of any face where `any`. `None` where one would be left too far away.
    fn share(&self, pts: &[(u32, u32)], new: &[([P; 3], u32)], any: bool) -> Option<Vec<Vec<u32>>> {
        let mut out = vec![Vec::new(); new.len()];
        for &(p, tag) in pts {
            let at = self.given[p as usize];
            let mut best = (f64::INFINITY, 0);
            for (i, (c, g)) in new.iter().enumerate() {
                if any || *g == tag {
                    let q = closest_on_triangle(at, c[0], c[1], c[2]);
                    let d = dot(sub(q, at), sub(q, at));
                    if d < best.0 {
                        best = (d, i);
                    }
                }
            }
            let tol = (self.tol)(at);
            if best.0 > tol * tol * (1.0 + 1e-6) {
                return None;
            }
            out[best.1].push(p);
        }
        Some(out)
    }

    /// Whether the triangles `new` may stand where `old` stood: none turned over or by much against
    /// the old ones of its face together, none a needle where there was none.
    fn sound(&self, old: &[u32], new: &[([P; 3], u32)], turn: f64) -> bool {
        let worst = old.iter().map(|&t| shape(self.corners(self.tri[t as usize]))).fold(f64::INFINITY, f64::min);
        new.iter().all(|(c, tag)| {
            let mut whole = [0.0; 3];
            for &t in old {
                if self.tag[t as usize] == *tag {
                    let a = area(self.corners(self.tri[t as usize]));
                    (0..3).for_each(|k| whole[k] += a[k]);
                }
            }
            let a = area(*c);
            let n = norm(a) * norm(whole);
            n > 0.0 && dot(a, whole) >= turn * n && shape(*c) >= worst.min(GOOD)
        })
    }

    /// Whether a corner opposite the edge has only three triangles: without one of them its other two
    /// would lie back to back.
    fn closes(&self, a: u32, b: u32, dying: &[u32]) -> bool {
        dying.iter().flat_map(|&t| self.tri[t as usize]).any(|v| v != a && v != b && self.around[v as usize].len() <= 3)
    }

    fn collapse(&mut self, gone: u32, kept: u32) -> bool {
        let on_curve = self.curve.contains_key(&key(gone, kept));
        let mut other = None;
        match self.kind[gone as usize] {
            Kind::Corner => return false,
            Kind::Curve => {
                if !on_curve {
                    return false;
                }
                let Some(&o) = self.along[gone as usize].iter().find(|&&w| w != kept) else { return false };
                if o == kept || self.curve.contains_key(&key(o, kept)) {
                    return false;
                }
                other = Some(o);
            }
            Kind::Face => {}
        }
        let (rk, rg) = (self.ring(kept), self.ring(gone));
        let dying = self.beside(gone, kept);
        let both = rk.iter().filter(|w| rg.binary_search(w).is_ok()).count();
        if dying.len() != 2 || both != 2 || self.closes(gone, kept, &dying) {
            return false;
        }
        let pk = self.x[kept as usize];
        let star = self.around[gone as usize].clone();
        let stay: Vec<u32> = star.iter().copied().filter(|t| !dying.contains(t)).collect();
        let new: Vec<([P; 3], u32)> =
            stay.iter().map(|&t| (self.tri[t as usize].map(|v| if v == gone { pk } else { self.x[v as usize] }), self.tag[t as usize])).collect();
        for &w in &rg {
            if w != kept && rk.binary_search(&w).is_err() {
                let q = self.x[w as usize];
                if dist(pk, q) > LONG * (self.size)(mid(pk, q)) {
                    return false;
                }
            }
        }
        if !self.sound(&star, &new, TURN) {
            return false;
        }
        // the curve's points first: they must stay by the curve, not only by its faces
        let mut line = None;
        if let Some(o) = other {
            let (po, mut pts) = (self.x[o as usize], Vec::new());
            for e in [key(gone, kept), key(gone, o)] {
                let Some((_, h)) = self.curve.get(&e) else { return false };
                pts.extend(h.iter().copied());
            }
            if (gone as usize) < self.given.len() {
                pts.push(gone);
            }
            for &p in &pts {
                let at = self.given[p as usize];
                if dist(at, closest_on_segment(at, pk, po)) > (self.tol)(at) {
                    return false;
                }
            }
            line = Some((o, pts));
        }
        let mut pts: Vec<(u32, u32)> = star.iter().flat_map(|&t| self.held[t as usize].iter().map(move |&p| (p, t))).map(|(p, t)| (p, self.tag[t as usize])).collect();
        if (gone as usize) < self.given.len() {
            let mut tags: Vec<u32> = star.iter().map(|&t| self.tag[t as usize]).collect();
            tags.sort_unstable();
            tags.dedup();
            pts.extend(tags.into_iter().map(|g| (gone, g)));
        }
        let Some(held) = self.share(&pts, &new, false) else { return false };
        for &t in &dying {
            self.alive[t as usize] = false;
            self.held[t as usize] = Vec::new();
            for v in self.tri[t as usize] {
                self.around[v as usize].retain(|&u| u != t);
            }
        }
        for (&t, h) in stay.iter().zip(held) {
            for v in &mut self.tri[t as usize] {
                if *v == gone {
                    *v = kept;
                }
            }
            self.held[t as usize] = h;
            self.around[kept as usize].push(t);
        }
        self.around[gone as usize] = Vec::new();
        if let Some((o, pts)) = line {
            let pair = self.curve.remove(&key(gone, kept)).map_or([0; 2], |c| c.0);
            self.curve.remove(&key(gone, o));
            self.curve.insert(key(o, kept), (pair, pts));
            for (v, w) in [(o, kept), (kept, o)] {
                for u in &mut self.along[v as usize] {
                    if *u == gone {
                        *u = w;
                    }
                }
            }
            self.along[gone as usize] = Vec::new();
        }
        true
    }

    fn cells_of(&self, c: [P; 3], more: f64) -> impl Iterator<Item = [i32; 3]> + use<> {
        let at = |x: f64| (x / self.cell).floor() as i32;
        let lo: [i32; 3] = std::array::from_fn(|k| at(c[0][k].min(c[1][k]).min(c[2][k]) - more));
        let hi: [i32; 3] = std::array::from_fn(|k| at(c[0][k].max(c[1][k]).max(c[2][k]) + more));
        (lo[0]..=hi[0]).flat_map(move |i| (lo[1]..=hi[1]).flat_map(move |j| (lo[2]..=hi[2]).map(move |k| [i, j, k])))
    }

    fn list(&mut self, t: u32) {
        for c in self.cells_of(self.corners(self.tri[t as usize]), 0.0) {
            self.cells.entry(c).or_default().push(t);
        }
    }

    fn list_all(&mut self) {
        self.cells.clear();
        for t in 0..self.tri.len() as u32 {
            if self.alive[t as usize] {
                self.list(t);
            }
        }
    }

    /// Whether the triangles `new`, in place of `old`, would make a wedge or a groove too sharp to be
    /// filled with sound elements, with each other or with those beside them.
    fn folds(&self, new: &[([u32; 3], [P; 3])], old: &[u32]) -> bool {
        new.iter().enumerate().any(|(i, (ids, c))| {
            let n = area(*c);
            (0..3).any(|k| {
                let (a, b) = (ids[k], ids[(k + 1) % 3]);
                let inside = new.iter().enumerate().find(|(j, (o, _))| *j != i && o.contains(&a) && o.contains(&b)).map(|(_, (_, o))| *o);
                let beside = || self.beside(a, b).into_iter().find(|t| !old.contains(t)).map(|t| self.corners(self.tri[t as usize]));
                inside.or_else(beside).is_some_and(|o| {
                    let m = area(o);
                    dot(n, m) < FOLD * norm(n) * norm(m)
                })
            })
        })
    }

    /// Whether the triangles `new` (their points' ids first) would cross or touch any but `but`.
    fn touches(&self, new: &[([u32; 3], [P; 3])], but: &[u32]) -> bool {
        use fieldcraft_mesh::predicates::{Point3, snap_to_domain};
        let exact = |c: [P; 3]| -> Option<[Point3; 3]> {
            let [a, b, c] = c.map(|p| Point3::try_from(p.map(snap_to_domain)).ok());
            Some([a?, b?, c?])
        };
        let mut seen: Vec<u32> = Vec::new();
        for (ids, c) in new {
            let gap = APART * (self.size)(c[0]);
            seen.clear();
            for cell in self.cells_of(*c, gap) {
                seen.extend(self.cells.get(&cell).into_iter().flatten().copied());
            }
            seen.sort_unstable();
            seen.dedup();
            let lo: P = std::array::from_fn(|k| c[0][k].min(c[1][k]).min(c[2][k]) - gap);
            let hi: P = std::array::from_fn(|k| c[0][k].max(c[1][k]).max(c[2][k]) + gap);
            for &t in &seen {
                if !self.alive[t as usize] || but.contains(&t) {
                    continue;
                }
                let (other, o) = (self.tri[t as usize], self.corners(self.tri[t as usize]));
                if (0..3).any(|k| o.iter().all(|p| p[k] < lo[k]) || o.iter().all(|p| p[k] > hi[k])) {
                    continue;
                }
                let near = !other.iter().any(|v| ids.contains(v))
                    && (o.iter().any(|&p| dist(p, closest_on_triangle(p, c[0], c[1], c[2])) < gap)
                        || c.iter().any(|&p| dist(p, closest_on_triangle(p, o[0], o[1], o[2])) < gap));
                let (Some(p), Some(q)) = (exact(*c), exact(o)) else { return true };
                if near || fieldcraft_mesh::surface::intersect::surface_pair_intersects([*ids, other], [&p[0], &p[1], &p[2]], [&q[0], &q[1], &q[2]]) {
                    return true;
                }
            }
        }
        false
    }

    /// Point `gone` onto `kept` across a strip narrower than the elements, whatever faces and
    /// curves meet there: a strip closes up so, edge by edge, and the faces beside it meet.
    fn absorb(&mut self, gone: u32, kept: u32) -> bool {
        if self.fixed[gone as usize] {
            return false;
        }
        let (rk, rg) = (self.ring(kept), self.ring(gone));
        let dying = self.beside(gone, kept);
        if dying.len() != 2 || rk.iter().filter(|w| rg.binary_search(w).is_ok()).count() != 2 || self.closes(gone, kept, &dying) {
            return false;
        }
        let pk = self.x[kept as usize];
        let star = self.around[gone as usize].clone();
        let stay: Vec<u32> = star.iter().copied().filter(|t| !dying.contains(t)).collect();
        let new: Vec<([P; 3], u32)> =
            stay.iter().map(|&t| (self.tri[t as usize].map(|v| if v == gone { pk } else { self.x[v as usize] }), self.tag[t as usize])).collect();
        // (each triangle against itself: its face may have no other here)
        let turned = stay.iter().zip(&new).any(|(&t, (c, _))| {
            let (o, n) = (area(self.corners(self.tri[t as usize])), area(*c));
            !(norm(n) > 0.0 && dot(o, n) >= TURN_NARROW * norm(o) * norm(n))
        });
        let worst = star.iter().map(|&t| shape(self.corners(self.tri[t as usize]))).fold(f64::INFINITY, f64::min);
        if turned || new.iter().any(|(c, _)| shape(*c) < 0.5 * worst.min(GOOD)) {
            return false;
        }
        let mut pts = self.points_of(&star);
        if (gone as usize) < self.given.len() {
            pts.push((gone, self.tag[star[0] as usize]));
        }
        let Some(held) = self.share(&pts, &new, true) else { return false };
        let named: Vec<([u32; 3], [P; 3])> =
            stay.iter().zip(&new).map(|(&t, (c, _))| (self.tri[t as usize].map(|v| if v == gone { kept } else { v }), *c)).collect();
        if self.folds(&named, &star) || self.touches(&named, &star) {
            return false;
        }
        // creases inside one face go on from the point kept
        let creases: Vec<(u32, [u32; 2])> = self.along[gone as usize]
            .iter()
            .filter(|&&w| w != kept)
            .filter_map(|&w| self.curve.get(&key(gone, w)).map(|c| (w, c.0)))
            .filter(|(_, f)| f[0] == f[1])
            .collect();
        for w in std::mem::take(&mut self.along[gone as usize]) {
            self.curve.remove(&key(gone, w));
            self.along[w as usize].retain(|&u| u != gone);
        }
        for &t in &dying {
            self.alive[t as usize] = false;
            self.held[t as usize] = Vec::new();
            for v in self.tri[t as usize] {
                self.around[v as usize].retain(|&u| u != t);
            }
        }
        for (&t, h) in stay.iter().zip(held) {
            for v in &mut self.tri[t as usize] {
                if *v == gone {
                    *v = kept;
                }
            }
            self.held[t as usize] = h;
            self.around[kept as usize].push(t);
        }
        self.around[gone as usize] = Vec::new();
        for &t in &stay {
            self.list(t);
        }
        // the curves round the point kept, as its triangles now have them
        for (w, f) in creases {
            self.curve.entry(key(kept, w)).or_insert((f, Vec::new()));
        }
        for w in self.ring(kept) {
            let f: Vec<u32> = self.beside(kept, w).iter().map(|&t| self.tag[t as usize]).collect();
            let k = key(kept, w);
            if f.len() == 2 && f[0] != f[1] {
                let pair = [f[0].min(f[1]), f[0].max(f[1])];
                let c = self.curve.entry(k).or_insert((pair, Vec::new()));
                c.0 = pair;
            } else if self.curve.get(&k).is_some_and(|c| c.0[0] != c.0[1] || f.first() != Some(&c.0[0])) {
                self.curve.remove(&k);
            }
            let is = self.curve.contains_key(&k);
            for (a, b) in [(kept, w), (w, kept)] {
                let l = &mut self.along[a as usize];
                l.retain(|&u| u != b);
                if is {
                    l.push(b);
                }
            }
        }
        for w in self.ring(kept).into_iter().chain([kept]) {
            self.kind[w as usize] = self.kind_of(w);
        }
        true
    }

    fn kind_of(&self, v: u32) -> Kind {
        if self.fixed[v as usize] {
            return Kind::Corner;
        }
        match self.along[v as usize].as_slice() {
            [] => Kind::Face,
            &[a, b] => {
                let (p, q, r) = (self.x[a as usize], self.x[v as usize], self.x[b as usize]);
                let (d, e) = (sub(q, p), sub(r, q));
                let same = self.curve.get(&key(a, v)).map(|c| c.0) == self.curve.get(&key(b, v)).map(|c| c.0);
                if same && dot(d, e) >= BEND * norm(d) * norm(e) { Kind::Curve } else { Kind::Corner }
            }
            _ => Kind::Corner,
        }
    }

    /// The two triangles of an edge inside a face, each turned so that the edge comes first:
    /// `(t, u, a, b, c, d)` with t = a b c and u = b a d.
    fn pair(&self, a: u32, b: u32) -> Option<(u32, u32, [u32; 4])> {
        let &[t, u] = self.beside(a, b).as_slice() else { return None };
        let runs = |t: u32| (0..3).any(|k| self.tri[t as usize][k] == a && self.tri[t as usize][(k + 1) % 3] == b);
        let (t, u) = if runs(t) { (t, u) } else { (u, t) };
        let third = |t: u32| self.tri[t as usize].iter().copied().find(|&v| v != a && v != b);
        Some((t, u, [a, b, third(t)?, third(u)?]))
    }

    fn put(&mut self, t: u32, to: [u32; 3], held: Vec<u32>) {
        for v in self.tri[t as usize] {
            self.around[v as usize].retain(|&u| u != t);
        }
        for v in to {
            self.around[v as usize].push(t);
        }
        self.tri[t as usize] = to;
        self.held[t as usize] = held;
    }

    fn points_of(&self, ts: &[u32]) -> Vec<(u32, u32)> {
        ts.iter().flat_map(|&t| self.held[t as usize].iter().map(|&p| (p, self.tag[t as usize])).collect::<Vec<_>>()).collect()
    }

    fn turn(&mut self, a: u32, b: u32) -> bool {
        if self.curve.contains_key(&key(a, b)) {
            return false;
        }
        let Some((t, u, [a, b, c, d])) = self.pair(a, b) else { return false };
        if c == d || self.around[c as usize].iter().any(|&w| self.tri[w as usize].contains(&d)) {
            return false;
        }
        let tag = self.tag[t as usize];
        let (n1, n2) = ([c, d, b], [d, c, a]);
        let new = [(self.corners(n1), tag), (self.corners(n2), tag)];
        let was = shape(self.corners(self.tri[t as usize])).min(shape(self.corners(self.tri[u as usize])));
        if shape(new[0].0).min(shape(new[1].0)) <= was + 0.01 || !self.sound(&[t, u], &new, TURN) {
            return false;
        }
        let Some(mut held) = self.share(&self.points_of(&[t, u]), &new, false) else { return false };
        let second = held.pop().unwrap_or_default();
        let first = held.pop().unwrap_or_default();
        self.put(t, n1, first);
        self.put(u, n2, second);
        true
    }

    /// The other diagonal where the angles opposite this one come to more than 180 degrees: the
    /// triangles the points' own tetrahedralization is likeliest to have.
    fn delaunay(&mut self, a: u32, b: u32) -> bool {
        if self.curve.contains_key(&key(a, b)) {
            return false;
        }
        let Some((t, u, [a, b, c, d])) = self.pair(a, b) else { return false };
        let angle = |v: u32| {
            let (p, q) = (sub(self.x[a as usize], self.x[v as usize]), sub(self.x[b as usize], self.x[v as usize]));
            norm(cross(p, q)).atan2(dot(p, q))
        };
        if angle(c) + angle(d) <= std::f64::consts::PI + 1e-6 || c == d || self.around[c as usize].iter().any(|&w| self.tri[w as usize].contains(&d)) {
            return false;
        }
        let tag = self.tag[t as usize];
        let (n1, n2) = ([c, d, b], [d, c, a]);
        let new = [(self.corners(n1), tag), (self.corners(n2), tag)];
        let (o, p) = (area(self.corners(self.tri[t as usize])), area(self.corners(self.tri[u as usize])));
        let whole = [o[0] + p[0], o[1] + p[1], o[2] + p[2]];
        if new.iter().any(|(q, _)| !(norm(area(*q)) > 0.0 && dot(area(*q), whole) >= TURN * norm(area(*q)) * norm(whole))) {
            return false;
        }
        let Some(mut held) = self.share(&self.points_of(&[t, u]), &new, false) else { return false };
        let second = held.pop().unwrap_or_default();
        let first = held.pop().unwrap_or_default();
        self.put(t, n1, first);
        self.put(u, n2, second);
        true
    }

    /// Where to split the curve edge `a b`: its middle, or, from a corner, a power of two away, so
    /// that the edges round a corner are cut at one distance and stop cutting each other.
    fn part(&self, a: u32, b: u32) -> f64 {
        let l = dist(self.x[a as usize], self.x[b as usize]);
        let shell = 2f64.powf((0.5 * l).log2().round()) / l;
        match (self.kind[a as usize] == Kind::Corner, self.kind[b as usize] == Kind::Corner) {
            (true, false) => shell.clamp(0.3, 0.7),
            (false, true) => 1.0 - shell.clamp(0.3, 0.7),
            _ => 0.5,
        }
    }

    /// Split `a b` at a point of the surface given; where that does not fit, at the edge's own point,
    /// which leaves the shape as it is.
    fn split(&mut self, a: u32, b: u32, at: f64, geometry: &Tessellation) -> bool {
        self.split_on(a, b, at, Some(geometry)) || self.split_on(a, b, at, None)
    }

    fn split_on(&mut self, a: u32, b: u32, at: f64, geometry: Option<&Tessellation>) -> bool {
        let first = a;
        let Some((t, u, [a, b, c, d])) = self.pair(a, b) else { return false };
        let (pa, pb) = (self.x[a as usize], self.x[b as usize]);
        let s = if a == first { at } else { 1.0 - at };
        let m = std::array::from_fn(|k| pa[k] + s * (pb[k] - pa[k]));
        let line = self.curve.get(&key(a, b)).cloned();
        let on = match &line {
            Some((pair, _)) => geometry.and_then(|g| g.project_curve(*pair, m)),
            None => geometry.and_then(|g| g.project_face(self.tag[t as usize], m)),
        };
        // (further off is a strip that was taken in, not this surface)
        let at = on.filter(|q| dist(*q, m) <= (0.25 * dist(pa, pb)).min((self.tol)(m))).unwrap_or(m);
        let v = self.x.len() as u32;
        let (gt, gu) = (self.tag[t as usize], self.tag[u as usize]);
        let (c0, d0) = (self.x[c as usize], self.x[d as usize]);
        let new = [([pa, at, c0], gt), ([at, pb, c0], gt), ([pb, at, d0], gu), ([at, pa, d0], gu)];
        let (ot, ou) = (area(self.corners(self.tri[t as usize])), area(self.corners(self.tri[u as usize])));
        let fits = new.iter().enumerate().all(|(i, (c, _))| {
            let (n, o) = (area(*c), if i < 2 { ot } else { ou });
            dot(n, o) >= TURN * norm(n) * norm(o) && norm(n) > 0.0
        });
        if !fits {
            return false;
        }
        let Some(held) = self.share(&self.points_of(&[t, u]), &new, false) else { return false };
        let mut parts = Vec::new();
        if let Some((pair, pts)) = &line {
            let (mut first, mut second) = (Vec::new(), Vec::new());
            for &p in pts {
                let q = self.given[p as usize];
                let (d1, d2) = (dist(q, closest_on_segment(q, pa, at)), dist(q, closest_on_segment(q, at, pb)));
                if d1.min(d2) > (self.tol)(q) * (1.0 + 1e-6) {
                    return false;
                }
                if d1 <= d2 { first.push(p) } else { second.push(p) }
            }
            parts = vec![(key(a, v), (*pair, first)), (key(v, b), (*pair, second))];
        }
        self.x.push(at);
        self.around.push(Vec::new());
        self.fixed.push(false);
        self.kind.push(if line.is_some() { Kind::Curve } else { Kind::Face });
        self.along.push(if line.is_some() { vec![a, b] } else { Vec::new() });
        let mut held = held.into_iter();
        let mut next = || held.next().unwrap_or_default();
        let (h0, h1, h2, h3) = (next(), next(), next(), next());
        self.put(t, [a, v, c], h0);
        self.put(u, [v, a, d], h3);
        for (to, tag, h) in [([v, b, c], gt, h1), ([b, v, d], gu, h2)] {
            let n = self.tri.len() as u32;
            self.tri.push(to);
            self.tag.push(tag);
            self.alive.push(true);
            self.held.push(h);
            for w in to {
                self.around[w as usize].push(n);
            }
        }
        if line.is_some() {
            self.curve.remove(&key(a, b));
            self.curve.extend(parts);
            for (p, q) in [(a, b), (b, a)] {
                for w in &mut self.along[p as usize] {
                    if *w == q {
                        *w = v;
                    }
                }
            }
        }
        true
    }

    /// A face's own point towards the middle of the triangles round it.
    fn even_out(&mut self, v: u32, geometry: &Tessellation) -> bool {
        if self.kind[v as usize] != Kind::Face || self.around[v as usize].is_empty() {
            return false;
        }
        let star = self.around[v as usize].clone();
        let (mut sum, mut w) = ([0.0; 3], 0.0);
        for &t in &star {
            let c = self.corners(self.tri[t as usize]);
            let a = norm(area(c));
            (0..3).for_each(|k| sum[k] += a * (c[0][k] + c[1][k] + c[2][k]) / 3.0);
            w += a;
        }
        if !(w > 0.0) {
            return false;
        }
        let Some(to) = geometry.project_face(self.tag[star[0] as usize], sum.map(|s| s / w)) else { return false };
        let new: Vec<([P; 3], u32)> =
            star.iter().map(|&t| (self.tri[t as usize].map(|u| if u == v { to } else { self.x[u as usize] }), self.tag[t as usize])).collect();
        let least = |i: &mut dyn Iterator<Item = [P; 3]>| i.map(shape).fold(f64::INFINITY, f64::min);
        if least(&mut new.iter().map(|n| n.0)) <= least(&mut star.iter().map(|&t| self.corners(self.tri[t as usize]))) || !self.sound(&star, &new, TURN) {
            return false;
        }
        let mut pts = self.points_of(&star);
        // (a point given that moves is still to be stood for where it was)
        if (v as usize) < self.given.len() && self.x[v as usize] == self.given[v as usize] {
            pts.push((v, self.tag[star[0] as usize]));
        }
        let Some(held) = self.share(&pts, &new, false) else { return false };
        for (&t, h) in star.iter().zip(held) {
            self.held[t as usize] = h;
        }
        self.x[v as usize] = to;
        true
    }
}

/// `given` brought to `size`, no point of it further than `tol` from what stands for it; the faces
/// `frozen` keep their triangles. Positions, triangles and their faces' tags.
pub fn resurface(
    given: &BoundarySurface,
    geometry: &Tessellation,
    size: &(dyn Fn(P) -> f64 + Sync),
    tol: &(dyn Fn(P) -> f64 + Sync),
    frozen: &[u32],
) -> (Vec<P>, Vec<[u32; 3]>, Vec<u32>, Done, Option<fieldcraft_mesh::delaunay::Triangulation>) {
    let clock = std::time::Instant::now();
    let debug = std::env::var("MECHFABER_FEM_DEBUG").is_ok();
    let say = |what: &str| {
        if debug {
            eprintln!("  {what} at {:.0} ms", clock.elapsed().as_secs_f64() * 1e3);
        }
    };
    let (n, tri, tag) = (given.points().len(), given.triangles().to_vec(), given.tri_face().to_vec());
    let mut around = vec![Vec::new(); n];
    for (t, c) in tri.iter().enumerate() {
        c.iter().for_each(|&v| around[v as usize].push(t as u32));
    }
    let (mut curve, mut along): (IdMap<(u32, u32), Curve>, Vec<Vec<u32>>) = (IdMap::default(), vec![Vec::new(); n]);
    for e in given.feature_edges() {
        let [a, b] = e.vertices;
        let f = e.triangles.map(|t| tag[t as usize]);
        curve.insert(key(a, b), ([f[0].min(f[1]), f[0].max(f[1])], Vec::new()));
        along[a as usize].push(b);
        along[b as usize].push(a);
    }
    let x = given.points().to_vec();
    let fixed = around.iter().map(|ts| ts.iter().any(|&t| frozen.contains(&tag[t as usize]))).collect();
    let mut s = Skin { given: given.points(), x, alive: vec![true; tri.len()], held: vec![Vec::new(); tri.len()], tri, tag, around, kind: vec![Kind::Corner; n], curve, along, size, tol, fixed, cells: IdMap::default(), cell: 1.0 };
    let middle = |k: usize| 0.5 * given.points().iter().fold([f64::INFINITY, f64::NEG_INFINITY], |m, p| [m[0].min(p[k]), m[1].max(p[k])]).iter().sum::<f64>();
    s.cell = 0.5 * size([middle(0), middle(1), middle(2)]);
    s.kind = (0..n as u32).map(|v| s.kind_of(v)).collect();
    let mut done = Done::default();
    let held_still = |s: &Skin, a: u32, b: u32| !frozen.is_empty() && s.beside(a, b).iter().any(|&t| frozen.contains(&s.tag[t as usize]));
    let turn_all = |s: &mut Skin, done: &mut Done| {
        for _ in 0..3 {
            let mut some = 0;
            for (_, a, b) in s.edges() {
                some += usize::from(!held_still(s, a, b) && s.turn(a, b));
            }
            done.turned += some;
            if some == 0 {
                break;
            }
        }
    };
    let collapse_all = |s: &mut Skin, done: &mut Done| {
        for _ in 0..12 {
            let mut some = 0;
            for (l, a, b) in s.edges() {
                if l >= SHORT {
                    break;
                }
                if s.around[a as usize].is_empty() || s.around[b as usize].is_empty() || !s.around[a as usize].iter().any(|&t| s.tri[t as usize].contains(&b)) {
                    continue;
                }
                some += usize::from(s.collapse(a, b) || s.collapse(b, a));
            }
            done.collapsed += some;
            turn_all(s, done);
            if some * 200 < s.x.len().min(done.collapsed.max(1)) {
                break;
            }
        }
    };
    collapse_all(&mut s, &mut done);
    say("collapsed");
    for _ in 0..8 {
        let mut some = 0;
        s.list_all();
        for (l, a, b) in s.edges() {
            if l >= NARROW {
                break;
            }
            if !s.beside(a, b).is_empty() {
                some += usize::from(s.absorb(a, b) || s.absorb(b, a));
            }
        }
        done.absorbed += some;
        if some == 0 {
            break;
        }
        turn_all(&mut s, &mut done);
        collapse_all(&mut s, &mut done);
    }
    s.cells = IdMap::default();
    say("absorbed");
    for _ in 0..12 {
        let long: Vec<_> = s.edges().into_iter().rev().take_while(|e| e.0 > LONG).collect();
        let mut some = 0;
        for (_, a, b) in long {
            some += usize::from(!s.beside(a, b).is_empty() && !held_still(&s, a, b) && s.split(a, b, 0.5, geometry));
        }
        done.split += some;
        turn_all(&mut s, &mut done);
        if some == 0 {
            break;
        }
    }
    say("split");
    for _ in 0..3 {
        for v in 0..s.x.len() as u32 {
            s.even_out(v, geometry);
        }
        turn_all(&mut s, &mut done);
    }
    collapse_all(&mut s, &mut done);
    // THE EDGES THE POINTS' OWN DELAUNAY TETRAHEDRALIZATION LACKS are split here, at plain points on
    // the surface, round by round (J. Ruppert, *J. Algorithms* 18, 1995, on a surface): the curves
    // first, each face's diagonals turned after them, and a diagonal only when every curve is there.
    // The constrained tetrahedralization would split them too, but one by one, at points it can only
    // hold as exact fractions of an edge, and every decision about such a point is slow. What is left
    // after these rounds is still its to do.
    say("evened out");
    let t = std::time::Instant::now();
    let settle = |s: &mut Skin, mut look: Vec<(u32, u32)>| {
        for _ in 0..12 {
            let mut next = Vec::new();
            for &(a, b) in &look {
                if s.beside(a, b).len() != 2 || held_still(s, a, b) {
                    continue;
                }
                let Some((_, _, [_, _, c, d])) = s.pair(a, b) else { continue };
                if s.delaunay(a, b) {
                    next.extend([key(a, c), key(b, c), key(a, d), key(b, d)]);
                }
            }
            if next.is_empty() {
                break;
            }
            next.sort_unstable();
            next.dedup();
            look = next;
        }
    };
    let all = s.edges().into_iter().map(|e| (e.1, e.2)).collect();
    settle(&mut s, all);
    let most = 6 * s.x.len();
    let mut used: Vec<u32> = (0..s.x.len() as u32).filter(|&v| !s.around[v as usize].is_empty()).collect();
    let at = |s: &Skin, v: u32| s.x[v as usize].map(fieldcraft_mesh::predicates::snap_to_domain);
    let mut whole = fieldcraft_mesh::delaunay::Triangulation::new(&used.iter().map(|&v| at(&s, v)).collect::<Vec<P>>()).ok();
    for _ in 0..ROUNDS {
        let Some(d) = &mut whole else { break };
        // the skin's edges by their lower point, struck off as the tetrahedra are gone through
        let edges = s.list_edges();
        let mut first = vec![0u32; s.x.len() + 1];
        edges.iter().for_each(|e| first[e.0 as usize + 1] += 1);
        (1..first.len()).for_each(|i| first[i] += first[i - 1]);
        let (mut free, mut list) = (first.clone(), vec![(0u32, false, 0u32); edges.len()]);
        for (i, e) in edges.iter().enumerate() {
            let f = &mut free[e.0 as usize];
            list[*f as usize] = (e.1, false, i as u32);
            *f += 1;
        }
        for (_, c) in d.finite_tets() {
            for (i, j) in [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)] {
                let (a, b) = key(used[c[i] as usize], used[c[j] as usize]);
                for e in &mut list[first[a as usize] as usize..first[a as usize + 1] as usize] {
                    e.1 |= e.0 == b;
                }
            }
        }
        let mut lacks: Vec<(f64, u32, u32)> = list
            .iter()
            .filter(|e| !e.1)
            .map(|e| {
                let (a, b) = edges[e.2 as usize];
                let (p, q) = (s.x[a as usize], s.x[b as usize]);
                (dist(p, q) / (s.size)(mid(p, q)), a, b)
            })
            .collect();
        lacks.sort_unstable_by(|p, q| q.0.total_cmp(&p.0).then(q.1.cmp(&p.1)).then(q.2.cmp(&p.2)));
        let curves = lacks.iter().filter(|e| s.curve.contains_key(&(e.1, e.2))).count();
        // (the curves first, as long as there are many: their points bring many diagonals with them)
        let only = curves * 10 > lacks.len();
        let before = s.x.len();
        for &(_, a, b) in &lacks {
            let on = s.curve.contains_key(&(a, b));
            if (only && !on) || s.beside(a, b).is_empty() || held_still(&s, a, b) {
                continue;
            }
            let at = if on { s.part(a, b) } else { 0.5 };
            // (at the edge's own point: the shape stays as checked, and later stages place it)
            s.split_on(a, b, at, None);
        }
        let some = s.x.len() - before;
        done.fitted += some;
        done.rounds += 1;
        if debug {
            eprintln!("  round {}: {} points, {} edges lacking, {curves} on curves, {some} split, {:.0} ms so far", done.rounds, used.len(), lacks.len(), t.elapsed().as_secs_f64() * 1e3);
        }
        let mut look: Vec<(u32, u32)> =
            (before..s.x.len()).flat_map(|v| s.around[v].iter().flat_map(|&t| { let c = s.tri[t as usize]; [key(c[0], c[1]), key(c[1], c[2]), key(c[2], c[0])] })).collect();
        look.sort_unstable();
        look.dedup();
        settle(&mut s, look);
        for v in before as u32..s.x.len() as u32 {
            if d.insert(at(&s, v)).is_err() {
                whole = None;
                break;
            }
            used.push(v);
        }
        if some == 0 || lacks.len() < 20 || s.x.len() > most {
            break;
        }
    }
    say("fitted");
    // what is left, numbered in order
    let mut to = vec![u32::MAX; s.x.len()];
    let (mut points, mut triangles, mut tags) = (Vec::new(), Vec::new(), Vec::new());
    for (v, a) in s.around.iter().enumerate() {
        if !a.is_empty() {
            to[v] = points.len() as u32;
            points.push(s.x[v]);
        }
    }
    for (t, c) in s.tri.iter().enumerate() {
        if s.alive[t] {
            triangles.push(c.map(|v| to[v as usize]));
            tags.push(s.tag[t]);
        }
    }
    (points, triangles, tags, done, whole)
}
