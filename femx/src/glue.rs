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

//! HOW PARTS THAT TOUCH ARE JOINED (`"joins"`), each part keeping its own mesh and material.
//!
//! ```json
//! "joins": [{"parts": ["chassis", "cradle"], "how": "bonded"}, {"parts": ["cradle", "etray"], "how": "free"}]
//! ```
//!
//! `bonded` (glued, welded, soldered): the two faces are held to each other wherever they touch, their two
//! meshes as they are. `free`: they only touch, and nothing holds them. A pair joined by `screws`
//! (crate::screws) needs no entry; one that is screwed AND glued has both. A pair that touches and of
//! which nothing is said is refused, not guessed. `gap_mm`: how thick a glue line may be, for a pair modelled with one.
//!
//! THE BOND is Nitsche's: on every piece two faces share, the jump of the displacement does no work against
//! the mean traction of the two sides, and a stiffness on the jump keeps the system positive definite.
//! That stiffness is not a choice: it is four times the least that is enough, from the two elements' own
//! shape and stiffness (Warburton and Hesthaven's trace constant, 8/3 of face area over volume for a
//! quadratic tetrahedron's stress). The true solution satisfies it exactly, so a state of even stress goes
//! through two meshes that do not match without a mark. The pieces are cut out of the faces exactly. Where the two
//! surfaces lie a little apart (a glue line, two tessellations of one curve) what is between them is rigid: each
//! side's motion is carried to the middle by how the material there turns, so a rigid turn costs nothing.

use std::collections::HashMap;

use fieldcraft_model::ElementKind;
use rayon::prelude::*;
use serde_json::{Value, json};

use crate::assembly::{LowerCsc, Material, Pushed};
use crate::mesh::TetMesh;
use crate::quad::{self, P};
use crate::vector::{cross, dot, norm, sub, unit};
use crate::screws::Screw;
use crate::{Refusal, round_to, v3};

/// A pair touches where at least this much of their faces does (mm²).
const TOUCHES: f64 = 1e-3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum How {
    Bonded,
    Screwed,
    Free,
    Unsaid,
}

pub struct Join {
    pub parts: [usize; 2],
    pub bonded: bool,
    pub gap: Option<f64>,
}

/// Whether the job says how its parts are joined.
pub fn asked(j: &Value) -> bool {
    j.get("joins").and_then(Value::as_array).is_some_and(|a| !a.is_empty())
}

/// Whether the job's parts are meshed apart.
pub fn apart(j: &Value) -> bool {
    asked(j) || crate::screws::asked(j)
}

pub fn parse(j: &Value, parts: &[String]) -> Result<Vec<Join>, String> {
    let list = match j.get("joins") {
        None | Some(Value::Null) => return Ok(Vec::new()),
        Some(Value::Array(a)) => a,
        Some(_) => return Err("joins: a list is expected".into()),
    };
    let mut out: Vec<Join> = Vec::new();
    for (i, v) in list.iter().enumerate() {
        let bad = |why: String| format!("join {i}: {why}");
        let names: Vec<&str> = v.get("parts").and_then(Value::as_array).map(|a| a.iter().filter_map(Value::as_str).collect()).unwrap_or_default();
        let [a, b] = names[..] else { return Err(bad("give the two parts it joins".into())) };
        let find = |n: &str| parts.iter().position(|p| p == n).ok_or_else(|| bad(format!("there is no part '{n}' (there are {parts:?})")));
        let (a, b) = (find(a)?, find(b)?);
        if a == b {
            return Err(bad("it joins a part to itself".into()));
        }
        let pair = [a.min(b), a.max(b)];
        if out.iter().any(|o| o.parts == pair) {
            return Err(bad(format!("'{}' and '{}' are joined twice", parts[a], parts[b])));
        }
        let bonded = match v.get("how").and_then(Value::as_str) {
            Some("bonded") => true,
            Some("free") => false,
            other => return Err(bad(format!("how is \"bonded\" or \"free\", not '{}' (screws are given in `screws`)", other.unwrap_or("")))),
        };
        let gap = match v.get("gap_mm") {
            None | Some(Value::Null) => None,
            Some(g) => Some(g.as_f64().filter(|g| *g >= 0.0 && g.is_finite()).ok_or_else(|| bad("gap_mm is a length".into()))?),
        };
        out.push(Join { parts: pair, bonded, gap });
    }
    Ok(out)
}

/// A point two faces share: where it is on each (barycentric), and its area.
struct Point {
    la: [f64; 3],
    lb: [f64; 3],
    w: f64,
}

/// What two boundary faces share.
struct Meet {
    a: usize,
    b: usize,
    points: Vec<Point>,
    /// Its outline, on each.
    on_a: Vec<[f64; 3]>,
    on_b: Vec<[f64; 3]>,
}

pub struct Pair {
    pub parts: [usize; 2],
    pub how: How,
    meets: Vec<Meet>,
    pub area: f64,
    at: P,
}

fn corners(m: &TetMesh, f: usize) -> [P; 3] {
    [0, 1, 2].map(|k| m.x[m.bfaces[f][k] as usize])
}

/// The part of convex `poly` on the left of a -> b.
fn cut(poly: &[[f64; 2]], a: [f64; 2], b: [f64; 2]) -> Vec<[f64; 2]> {
    let side = |p: [f64; 2]| (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]);
    let mut out = Vec::with_capacity(poly.len() + 1);
    for (i, &p) in poly.iter().enumerate() {
        let q = poly[(i + 1) % poly.len()];
        let (sp, sq) = (side(p), side(q));
        if sp >= 0.0 {
            out.push(p);
        }
        if (sp > 0.0 && sq < 0.0) || (sp < 0.0 && sq > 0.0) {
            let t = sp / (sp - sq);
            out.push([p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])]);
        }
    }
    out
}

/// What faces `a` and `b` share within `reach`.
fn meet(m: &TetMesh, a: usize, b: usize, reach: f64, rule: &[([f64; 3], f64)]) -> Option<Meet> {
    let (ca, cb) = (corners(m, a), corners(m, b));
    let (na, nb) = (cross(sub(ca[1], ca[0]), sub(ca[2], ca[0])), cross(sub(cb[1], cb[0]), sub(cb[2], cb[0])));
    let (la, lb) = (norm(na), norm(nb));
    if la <= 0.0 || lb <= 0.0 || dot(na, nb) > -0.5 * la * lb {
        return None;
    }
    let n = na.map(|v| v / la);
    let u = unit(sub(ca[1], ca[0]));
    let v = cross(n, u);
    let flat = |p: P| {
        let d = sub(p, ca[0]);
        [dot(d, u), dot(d, v)]
    };
    let (ta, tb) = (ca.map(flat), cb.map(flat));
    // (b, seen from a, runs the other way round)
    let mut poly = vec![tb[2], tb[1], tb[0]];
    for k in 0..3 {
        poly = cut(&poly, ta[k], ta[(k + 1) % 3]);
        if poly.len() < 3 {
            return None;
        }
    }
    let area2 = |a: [f64; 2], b: [f64; 2], c: [f64; 2]| (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
    let within = |t: &[[f64; 2]; 3], p: [f64; 2]| {
        let all = area2(t[0], t[1], t[2]);
        let (l1, l2) = (area2(t[0], p, t[2]) / all, area2(t[0], t[1], p) / all);
        [1.0 - l1 - l2, l1, l2]
    };
    let total: f64 = (1..poly.len() - 1).map(|k| area2(poly[0], poly[k], poly[k + 1])).sum();
    if total <= 1e-10 * la.min(lb) {
        return None;
    }
    let (xa, xb) = (m.bfaces[a].map(|k| m.x[k as usize]), m.bfaces[b].map(|k| m.x[k as usize]));
    // how far apart they are there
    let mid = [0, 1].map(|c| poly.iter().map(|p| p[c]).sum::<f64>() / poly.len() as f64);
    if norm(sub(quad::tri6_at(&xa, within(&ta, mid)).1, quad::tri6_at(&xb, within(&tb, mid)).1)) > reach {
        return None;
    }
    let mut points = Vec::with_capacity(rule.len() * (poly.len() - 2));
    for k in 1..poly.len() - 1 {
        let t = [poly[0], poly[k], poly[k + 1]];
        let share = area2(t[0], t[1], t[2]) / la;
        if share <= 0.0 {
            continue;
        }
        for (l, w) in rule {
            let p = [0, 1].map(|c| l[0] * t[0][c] + l[1] * t[1][c] + l[2] * t[2][c]);
            let on = within(&ta, p);
            points.push(Point { la: on, lb: within(&tb, p), w: 0.5 * quad::tri6_at(&xa, on).2 * w * share });
        }
    }
    Some(Meet { a, b, points, on_a: poly.iter().map(|p| within(&ta, *p)).collect(), on_b: poly.iter().map(|p| within(&tb, *p)).collect() })
}

/// Everywhere two parts' faces touch.
fn touching(m: &TetMesh, parts: usize, reach: &dyn Fn(usize, usize) -> f64) -> Vec<Pair> {
    let part = |f: usize| m.node_part[m.bfaces[f][0] as usize] as usize;
    let mut of: Vec<Vec<usize>> = vec![Vec::new(); parts];
    (0..m.bfaces.len()).for_each(|f| of[part(f)].push(f));
    let span = |f: usize| {
        let c = corners(m, f);
        ([0, 1, 2].map(|k| c[0][k].min(c[1][k]).min(c[2][k])), [0, 1, 2].map(|k| c[0][k].max(c[1][k]).max(c[2][k])))
    };
    let whole: Vec<(P, P)> = of.iter().map(|l| l.iter().map(|&f| span(f)).fold(([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]), |a, b| ([0, 1, 2].map(|k| a.0[k].min(b.0[k])), [0, 1, 2].map(|k| a.1[k].max(b.1[k]))))).collect();
    let rule = quad::tri6pt();
    let mut out = Vec::new();
    for p in 0..parts {
        for q in p + 1..parts {
            let r = reach(p, q);
            // (a face bent over its corners' plane can come nearer than they do)
            let far = 2.0 * r + 1e-6;
            let near = |f: usize, w: &(P, P)| {
                let s = span(f);
                (0..3).all(|k| s.0[k] <= w.1[k] + far && s.1[k] >= w.0[k] - far)
            };
            let (fa, fb): (Vec<usize>, Vec<usize>) = (of[p].iter().copied().filter(|&f| near(f, &whole[q])).collect(), of[q].iter().copied().filter(|&f| near(f, &whole[p])).collect());
            if fa.is_empty() || fb.is_empty() {
                continue;
            }
            // the second's faces by the boxes of a grid they lie in
            let h = (fb.iter().map(|&f| { let s = span(f); norm(sub(s.1, s.0)) }).sum::<f64>() / fb.len() as f64).max(far);
            let cell = |v: f64| (v / h).floor() as i64;
            let mut grid: HashMap<[i64; 3], Vec<usize>> = HashMap::new();
            let boxes = |f: usize, more: f64| {
                let s = span(f);
                let (a, b) = (s.0.map(|v| cell(v - more)), s.1.map(|v| cell(v + more)));
                (a[0]..=b[0]).flat_map(move |i| (a[1]..=b[1]).flat_map(move |j| (a[2]..=b[2]).map(move |k| [i, j, k])))
            };
            for &f in &fb {
                boxes(f, 0.0).for_each(|c| grid.entry(c).or_default().push(f));
            }
            let meets: Vec<Meet> = fa
                .par_iter()
                .flat_map_iter(|&a| {
                    let mut by: Vec<usize> = boxes(a, far).filter_map(|c| grid.get(&c)).flatten().copied().collect();
                    by.sort_unstable();
                    by.dedup();
                    by.into_iter().filter_map(|b| meet(m, a, b, r, &rule)).collect::<Vec<_>>()
                })
                .collect();
            let area: f64 = meets.iter().flat_map(|t| &t.points).map(|p| p.w).sum();
            if area < TOUCHES {
                continue;
            }
            // a point of it to name it by: the one nearest its middle
            let all: Vec<(P, f64)> = meets.iter().flat_map(|t| t.points.iter().map(|q| (quad::tri6_at(&m.bfaces[t.a].map(|k| m.x[k as usize]), q.la).1, q.w))).collect();
            let mid = [0, 1, 2].map(|k| all.iter().map(|q| q.0[k] * q.1).sum::<f64>() / area);
            let at = all.iter().map(|q| q.0).min_by(|a, b| norm(sub(*a, mid)).total_cmp(&norm(sub(*b, mid)))).unwrap_or(mid);
            out.push(Pair { parts: [p, q], how: How::Unsaid, meets, area, at });
        }
    }
    out
}

/// Where the parts touch, and how each pair is joined. Refused: a pair of which nothing is said, and a
/// bond between parts that do not touch.
pub fn pairs(m: &TetMesh, parts: &[String], joins: &[Join], screws: &[Screw], reach: f64) -> Result<Vec<Pair>, Refusal> {
    let said = |p: usize, q: usize| joins.iter().find(|g| g.parts == [p, q]);
    let mut out = touching(m, parts.len(), &|p, q| said(p, q).and_then(|g| g.gap).unwrap_or(0.0) + reach);
    for t in &mut out {
        let screwed = screws.iter().any(|s| [s.parts[0].min(s.parts[1]), s.parts[0].max(s.parts[1])] == t.parts);
        t.how = match said(t.parts[0], t.parts[1]) {
            Some(g) if g.bonded => How::Bonded,
            _ if screwed => How::Screwed,
            Some(_) => How::Free,
            None => How::Unsaid,
        };
    }
    let name = |p: usize| parts[p].as_str();
    if let Some(g) = joins.iter().find(|g| g.bonded && !out.iter().any(|t| t.parts == g.parts)) {
        return Err(format!("'{}' and '{}' are to be bonded, and their faces do not touch within {} mm: check where the parts are, or give the bond's gap_mm", name(g.parts[0]), name(g.parts[1]), round_to(g.gap.unwrap_or(0.0) + reach, 4)).into());
    }
    let open: Vec<&Pair> = out.iter().filter(|t| t.how == How::Unsaid).collect();
    if !open.is_empty() {
        let list: Vec<String> = open.iter().map(|t| format!("'{}' and '{}' ({} mm² near [{:.3}, {:.3}, {:.3}] mm)", name(t.parts[0]), name(t.parts[1]), round_to(t.area, 2), t.at[0], t.at[1], t.at[2])).collect();
        return Err(Refusal(
            format!("these parts touch, and the job does not say how they are joined: {}. Give each pair its screws, or a join: \"bonded\" where they are glued or welded, \"free\" where they only touch", list.join("; ")),
            Some(json!({"unsaid": open.iter().map(|t| json!({"parts": t.parts.map(name), "touching_mm2": round_to(t.area, 3), "at_mm": v3(t.at, 3)})).collect::<Vec<_>>()})),
        ));
    }
    Ok(out)
}

/// The `joins` that bond every pair of parts that touch.
pub fn all_bonded(m: &TetMesh, parts: &[String], reach: f64) -> Value {
    json!(touching(m, parts.len(), &|_, _| reach).iter().map(|t| json!({"parts": t.parts.map(|p| &parts[p]), "how": "bonded"})).collect::<Vec<_>>())
}

/// Which parts one bond after another makes one: each part's group, by the lowest part in it.
pub fn groups(parts: usize, bonds: impl Iterator<Item = [usize; 2]>) -> Vec<usize> {
    let mut g: Vec<usize> = (0..parts).collect();
    for [a, b] in bonds {
        let (a, b) = (g[a].min(g[b]), g[a].max(g[b]));
        g.iter_mut().filter(|v| **v == b).for_each(|v| *v = a);
    }
    g
}

pub fn bonds(joins: &[Join]) -> impl Iterator<Item = [usize; 2]> + '_ {
    joins.iter().filter(|g| g.bonded).map(|g| g.parts)
}

/// One side of a bond at a point: its element, what each of its nodes' motions moves the middle of the gap by,
/// and what it puts on the first part's face.
struct Side {
    nodes: [u32; 10],
    moves: [[[f64; 3]; 3]; 10],
    traction: [[[f64; 3]; 3]; 10],
}

fn side(m: &TetMesh, mat: &dyn Material, f: usize, l: [f64; 3], mid: P, n: P) -> Result<Side, String> {
    let (tet, local) = m.bface_tet[f];
    let nodes = m.tets[tet as usize];
    let xe: [P; 10] = nodes.map(|k| m.x[k as usize]);
    let mut lt = [0.0; 4];
    ElementKind::Tet10.faces()[local as usize].iter().zip(l).for_each(|(c, l)| lt[*c] = l);
    let (g, p, _) = quad::tet10_gradients(&xe, lt).ok_or_else(|| format!("element {tet} is degenerate"))?;
    let d = sub(mid, p);
    let shape = quad::tet10_shape(lt).0;
    let part = mat.whole(&nodes, &xe);
    let (lam, mu, _) = mat.at_in(part, p);
    let full = mat.tensor_in(part, p);
    let traction = g.map(|g| {
        std::array::from_fn(|r| {
            std::array::from_fn(|c| match full {
                None => lam * n[r] * g[c] + mu * (n[c] * g[r] + if r == c { dot(g, n) } else { 0.0 }),
                Some(ct) => (0..3).map(|q| (0..3).map(|k| ct[((r * 3 + q) * 3 + c) * 3 + k] * n[q] * g[k]).sum::<f64>()).sum(),
            })
        })
    });
    Ok(Side { nodes, moves: std::array::from_fn(|a| std::array::from_fn(|r| std::array::from_fn(|c| if r == c { shape[a] + 0.5 * dot(g[a], d) } else { 0.0 } - 0.5 * g[a][r] * d[c]))), traction })
}

/// The bonds of a mesh, ready to be put into its stiffness.
pub struct Glue<'a> {
    m: &'a TetMesh,
    mat: &'a dyn Material,
    pub pairs: &'a [Pair],
    /// How stiff each boundary face's element is against its own stress there (MPa/mm).
    trace: HashMap<usize, f64>,
}

impl<'a> Glue<'a> {
    pub fn new(m: &'a TetMesh, mat: &'a dyn Material, pairs: &'a [Pair]) -> Glue<'a> {
        let mut area: HashMap<u32, f64> = HashMap::new();
        for (f, (t, _)) in m.bface_tet.iter().enumerate() {
            let c = corners(m, f);
            *area.entry(*t).or_default() += 0.5 * norm(cross(sub(c[1], c[0]), sub(c[2], c[0])));
        }
        let mut faces: Vec<usize> = pairs.iter().filter(|p| p.how == How::Bonded).flat_map(|p| p.meets.iter().flat_map(|t| [t.a, t.b])).collect();
        faces.sort_unstable();
        faces.dedup();
        let trace = faces
            .into_iter()
            .map(|f| {
                let t = m.bface_tet[f].0;
                let nodes = m.tets[t as usize];
                let xe: [P; 10] = nodes.map(|k| m.x[k as usize]);
                let (a, b, c) = (sub(xe[1], xe[0]), sub(xe[2], xe[0]), sub(xe[3], xe[0]));
                let vol = (dot(cross(a, b), c) / 6.0).abs().max(1e-300);
                let part = mat.whole(&nodes, &xe);
                // the most the traction's square can be of the energy: the traction is the face's material's, and
                // the energy may be a softer one's (a print's infill behind its wall)
                let most = |p: P| {
                    let (lam, mu, _) = mat.at_in(part, p);
                    mat.tensor_in(part, p).map_or((3.0 * lam + 2.0 * mu).max(2.0 * mu), |c| c.iter().map(|v| v * v).sum::<f64>().sqrt())
                };
                let c = corners(m, f);
                let face = most([0, 1, 2].map(|k| (c[0][k] + c[1][k] + c[2][k]) / 3.0));
                let inside: Vec<[f64; 4]> = match mat.points(&xe) {
                    Some(l) => l.into_iter().map(|q| q.0).collect(),
                    None => quad::keast11().to_vec(),
                };
                let least = inside.iter().map(|l| most([0, 1, 2].map(|k| (0..4).map(|v| l[v] * xe[v][k]).sum()))).fold(face, f64::min);
                (f, face * (face / least) * 8.0 / 3.0 * area[&t] / vol)
            })
            .collect();
        Glue { m, mat, pairs, trace }
    }

    fn bonded(&self) -> impl Iterator<Item = (usize, &Meet)> {
        self.pairs.iter().enumerate().filter(|(_, p)| p.how == How::Bonded).flat_map(|(i, p)| p.meets.iter().map(move |t| (i, t)))
    }

    /// The nodes each piece couples.
    pub fn cliques(&self) -> Vec<Vec<u32>> {
        self.bonded().map(|(_, t)| [t.a, t.b].iter().flat_map(|f| self.m.tets[self.m.bface_tet[*f].0 as usize]).collect()).collect()
    }

    /// At a point: the two sides, the first face's normal, how much of the traction is each side's, the
    /// stiffness on the jump, and the point halfway.
    fn at(&self, t: &Meet, q: &Point) -> Result<([Side; 2], [f64; 2], f64, P), String> {
        let (xa, xb) = (self.m.bfaces[t.a].map(|k| self.m.x[k as usize]), self.m.bfaces[t.b].map(|k| self.m.x[k as usize]));
        let (pa, pb) = (quad::tri6_at(&xa, q.la).1, quad::tri6_at(&xb, q.lb).1);
        let mid = [0, 1, 2].map(|k| 0.5 * (pa[k] + pb[k]));
        let n = crate::fea::tri6_normal(&xa, q.la);
        let (ca, cb) = (self.trace[&t.a], self.trace[&t.b]);
        Ok(([side(self.m, self.mat, t.a, q.la, mid, n)?, side(self.m, self.mat, t.b, q.lb, mid, n)?], [cb / (ca + cb), ca / (ca + cb)], 4.0 * ca * cb / (ca + cb), mid))
    }

    /// Add the bonds to the stiffness `k`, whose pattern has [`Glue::cliques`]; `held`: where nodes are held
    /// at other than zero, whose pull through the bonds goes to the loads.
    pub fn add(&self, k: &mut LowerCsc, fixed: &[bool], mut held: Option<Pushed>) -> Result<(), String> {
        let all: Vec<&Meet> = self.bonded().map(|(_, t)| t).collect();
        for some in all.chunks(4096) {
            let made: Vec<([u32; 20], Vec<f64>)> = some
                .par_iter()
                .map(|t| {
                    let mut ke = vec![0.0; 3600];
                    let mut nodes = [0u32; 20];
                    for q in &t.points {
                        let (s, share, stiff, _) = self.at(t, q)?;
                        nodes = std::array::from_fn(|i| s[i / 10].nodes[i % 10]);
                        for r in 0..3 {
                            let jump: [f64; 60] = std::array::from_fn(|i| if i < 30 { s[0].moves[i / 3][r][i % 3] } else { -s[1].moves[i / 3 - 10][r][i % 3] });
                            let pull: [f64; 60] = std::array::from_fn(|i| share[i / 30] * s[i / 30].traction[i / 3 % 10][r][i % 3]);
                            for i in 0..60 {
                                for k in 0..60 {
                                    ke[60 * i + k] += q.w * (stiff * jump[i] * jump[k] - jump[i] * pull[k] - pull[i] * jump[k]);
                                }
                            }
                        }
                    }
                    Ok((nodes, ke))
                })
                .collect::<Result<_, String>>()?;
            for (nodes, ke) in made.iter().filter(|(n, _)| *n != [0; 20]) {
                k.scatter_held(nodes, ke, fixed, &mut held);
            }
        }
        Ok(())
    }

    /// What each pair does under the answer `u`: a bond's force on its first part and the mean stress it
    /// takes, and how far faces that nothing bonds pass through each other and part.
    pub fn told(&self, parts: &[String], u: &[f64]) -> Result<Vec<Value>, String> {
        let on = |f: usize, l: [f64; 3]| {
            let face = self.m.bfaces[f];
            let (sh, p, _) = quad::tri6_at(&face.map(|k| self.m.x[k as usize]), l);
            (p, [0, 1, 2].map(|c| (0..6).map(|a| sh[a] * u[3 * face[a] as usize + c]).sum::<f64>()))
        };
        self.pairs
            .iter()
            .map(|p| {
                let mut o = json!({"parts": p.parts.map(|q| &parts[q]), "touching_mm2": round_to(p.area, 3), "at_mm": v3(p.at, 3)});
                if p.how == How::Bonded {
                    let each: Vec<[f64; 8]> = p
                        .meets
                        .par_iter()
                        .map(|t| {
                            let mut sum = [0.0; 8];
                            for q in &t.points {
                                let (s, share, stiff, mid) = self.at(t, q)?;
                                let mut f = [0.0; 3];
                                for i in 0..20 {
                                    let (e, a) = (&s[i / 10], i % 10);
                                    let v = [0, 1, 2].map(|c| u[3 * e.nodes[a] as usize + c]);
                                    let way = if i < 10 { stiff } else { -stiff };
                                    for r in 0..3 {
                                        f[r] += share[i / 10] * dot(e.traction[a][r], v) - way * dot(e.moves[a][r], v);
                                    }
                                }
                                let n = crate::fea::tri6_normal(&self.m.bfaces[t.a].map(|k| self.m.x[k as usize]), q.la);
                                let mo = cross(sub(mid, p.at), f);
                                let pull = dot(f, n);
                                (0..3).for_each(|k| {
                                    sum[k] += q.w * f[k];
                                    sum[3 + k] += q.w * mo[k];
                                });
                                sum[6] += q.w * pull;
                                sum[7] += q.w * (dot(f, f) - pull * pull).max(0.0).sqrt();
                            }
                            Ok(sum)
                        })
                        .collect::<Result<_, String>>()?;
                    let s = each.iter().fold([0.0; 8], |a, b| std::array::from_fn(|k| a[k] + b[k]));
                    o["how"] = json!("bonded");
                    o["force_n"] = v3([s[0], s[1], s[2]], 3);
                    o["moment_nmm"] = v3([s[3], s[4], s[5]], 3);
                    o["mean_pull_mpa"] = json!(round_to(s[6] / p.area, 4));
                    o["mean_shear_mpa"] = json!(round_to(s[7] / p.area, 4));
                } else {
                    let (mut through, mut open) = ((0.0f64, p.at), 0.0f64);
                    for t in &p.meets {
                        let xa = self.m.bfaces[t.a].map(|k| self.m.x[k as usize]);
                        for q in &t.points {
                            let ((x, ua), (_, ub)) = (on(t.a, q.la), on(t.b, q.lb));
                            let d = dot(sub(ub, ua), crate::fea::tri6_normal(&xa, q.la));
                            open = open.max(d);
                            if -d > through.0 {
                                through = (-d, x);
                            }
                        }
                    }
                    o["how"] = json!(if p.how == How::Screwed { "screws" } else { "free" });
                    o["pass_through_mm"] = json!(round_to(through.0, 6));
                    o["pass_through_at_mm"] = v3(through.1, 2);
                    o["part_mm"] = json!(round_to(open, 6));
                }
                Ok(o)
            })
            .collect()
    }
}

/// Which of the boundary another part covers: nothing outside can press or hold it there.
pub struct Hidden {
    by: HashMap<usize, Vec<Vec<[f64; 3]>>>,
    pub nodes: Vec<bool>,
}

impl Hidden {
    pub fn of<'p>(m: &TetMesh, pairs: impl IntoIterator<Item = &'p Pair>) -> Hidden {
        let mut by: HashMap<usize, Vec<Vec<[f64; 3]>>> = HashMap::new();
        for t in pairs.into_iter().flat_map(|p| &p.meets) {
            by.entry(t.a).or_default().push(t.on_a.clone());
            by.entry(t.b).or_default().push(t.on_b.clone());
        }
        // a node all of whose faces are covered whole
        let mut nodes = vec![!by.is_empty(); m.x.len()];
        for (f, face) in m.bfaces.iter().enumerate() {
            let covered: f64 = by.get(&f).map_or(0.0, |l| l.iter().map(|p| (1..p.len() - 1).map(|k| ((p[k][1] - p[0][1]) * (p[k + 1][2] - p[0][2]) - (p[k][2] - p[0][2]) * (p[k + 1][1] - p[0][1])).abs()).sum::<f64>()).sum());
            if covered < 0.999 {
                face.iter().for_each(|&k| nodes[k as usize] = false);
            }
        }
        Hidden { by, nodes }
    }

    pub fn covers(&self, f: usize, l: [f64; 3]) -> bool {
        self.by.get(&f).is_some_and(|list| {
            list.iter().any(|p| {
                let s = |k: usize| {
                    let (a, b) = (p[k], p[(k + 1) % p.len()]);
                    (b[1] - a[1]) * (l[2] - a[2]) - (b[2] - a[2]) * (l[1] - a[1])
                };
                (0..p.len()).all(|k| s(k) >= -1e-12) || (0..p.len()).all(|k| s(k) <= 1e-12)
            })
        })
    }
}
