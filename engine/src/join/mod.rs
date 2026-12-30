// Adapted from FieldCraft, crates/engine/src/cmd/tet_join.rs (commit 2c3064e7, MIT OR
// Apache-2.0, Copyright (c) 2026 FieldCraft contributors). Changes: bodies are FEA surface files
// (their exact faces from the file, not from a FieldCraft design), errors as strings, no edge
// seeds; the merging of the meshed bodies' nodes and the rebuilt boundary (`merge`) are new.
// See ../../ATTRIBUTION.md.

//! SEVERAL SOLIDS BONDED INTO ONE, as the earlier solver's gmsh `BooleanFragments` does: where bodies
//! touch, their faces get one triangulation, frozen in both meshes, so the tetrahedra on the two
//! sides meet face for face and their nodes merge.
//!
//! The touching faces are found on the bodies' tessellations (`fieldcraft_fcm::touching`, within
//! twice the chordal tolerance). Where one face of a touching pair covers the other whole, the
//! covered face is left out and the bodies' skins are remeshed together at the element size
//! (`fieldcraft_mesh::shell`); planar faces that overlap in part are cut along each other's
//! outline first. Every body's boundary must come out closed; pairs that would leave one open,
//! or that fail the joint remesh, keep their own triangulations and are reported as refused
//! (those bodies then touch without being bonded there).

pub mod stitch;

use std::collections::{BTreeMap, BTreeSet};

use fieldcraft_mesh::shell::overlap::Remainder;
use fieldcraft_mesh::shell::{DEFAULT_MAX_ELEMENTS, ShellInput, ShellOptions, shell_mesh};
use fieldcraft_mesh::surface::{BoundarySurface, SurfaceOptions};
use fieldcraft_mesh::tet::geometry::{AnalyticSurface, closest_on_triangle};

type P = [f64; 3];

/// A triangulated surface with a tag per triangle.
#[derive(Clone, Debug, Default)]
pub struct Soup {
    pub positions: Vec<P>,
    pub triangles: Vec<[u32; 3]>,
    pub tri_face: Vec<u32>,
    pub weld_distance: f64,
}

/// One body to bond: its surface, and per face its exact surface.
#[derive(Clone, Debug)]
pub struct Body {
    pub name: String,
    pub soup: Soup,
    pub analytic: Vec<Option<AnalyticSurface>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Pair {
    keep: (usize, u32),
    drop: (usize, u32),
    partial: bool,
}

type Remainders = BTreeMap<(usize, u32), (Vec<P>, Vec<[u32; 3]>)>;

/// What [`share`] did.
#[derive(Debug, Default)]
pub struct Shared {
    /// Per body, the faces to freeze.
    pub frozen: Vec<Vec<u32>>,
    /// Touching face pairs meshed on one triangulation.
    pub pairs: usize,
    /// The touching faces that keep their own triangulations, each with why.
    pub refused: Vec<Unbonded>,
}

/// Two touching faces, each a body and its face, that keep their own triangulations.
#[derive(Debug, Clone)]
pub struct Unbonded {
    pub first: (usize, u32),
    pub second: (usize, u32),
    /// A point where they touch, when one was found.
    pub at: Option<P>,
    /// "outlines", "remesh" or "open_boundary".
    pub reason: &'static str,
    pub why: String,
    /// Where it went wrong, when that is known.
    pub fault: Option<P>,
}

struct Built {
    boundaries: BTreeMap<usize, (Vec<[u32; 3]>, Vec<u32>)>,
    points: Vec<P>,
    left: usize,
}

struct Open {
    body: usize,
    faces: BTreeSet<u32>,
    at: (P, P),
    triangles: usize,
}

struct Failure {
    why: String,
    at: Vec<P>,
}

fn sub(a: P, b: P) -> P {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross(a: P, b: P) -> P {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn norm(a: P) -> f64 {
    (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt()
}

/// A point of face `second` that lies on face `first` within `reach`: of those looked at (a grid in
/// each triangle), the one nearest their middle.
fn touch_point(bodies: &[Body], first: (usize, u32), second: (usize, u32), reach: f64) -> Option<P> {
    let face = |(b, f): (usize, u32)| -> Vec<[P; 3]> {
        bodies.get(b).map_or(Vec::new(), |x| x.soup.triangles.iter().zip(&x.soup.tri_face).filter(|(_, g)| **g == f).map(|(t, _)| t.map(|v| x.soup.positions.get(v as usize).copied().unwrap_or([f64::NAN; 3]))).collect())
    };
    let (on, of) = (face(first), face(second));
    // (few triangles: a fine grid in each, for a face can lie on a small part of another)
    let n = (((20_000 / (of.len() * on.len()).max(1)) as f64).sqrt() as usize).clamp(3, 40);
    let mut hits: Vec<P> = Vec::new();
    for [a, b, c] in &of {
        for i in 1..n {
            for j in 1..n - i {
                let (u, v) = (i as f64 / n as f64, j as f64 / n as f64);
                let p: P = std::array::from_fn(|k| a[k] + u * (b[k] - a[k]) + v * (c[k] - a[k]));
                if on.iter().any(|t| norm(sub(closest_on_triangle(p, t[0], t[1], t[2]), p)) <= reach) {
                    hits.push(p);
                }
            }
        }
    }
    let mid: P = std::array::from_fn(|k| hits.iter().map(|p| p[k]).sum::<f64>() / hits.len().max(1) as f64);
    hits.into_iter().min_by(|p, q| norm(sub(*p, mid)).total_cmp(&norm(sub(*q, mid))))
}

/// The area and the rim length of face `f`.
fn face_measure(mesh: &Soup, f: u32) -> (f64, f64) {
    let at = |v: u32| mesh.positions.get(v as usize).copied().unwrap_or([0.0; 3]);
    let mut area = 0.0;
    let mut uses: BTreeMap<(u32, u32), usize> = BTreeMap::new();
    for (t, _) in mesh.triangles.iter().zip(&mesh.tri_face).filter(|(_, g)| **g == f) {
        let [a, b, c] = t.map(at);
        area += 0.5 * norm(cross(sub(b, a), sub(c, a)));
        for k in 0..3 {
            let (u, v) = (t[k], t[(k + 1) % 3]);
            *uses.entry((u.min(v), u.max(v))).or_default() += 1;
        }
    }
    let rim = uses.iter().filter(|(_, n)| **n == 1).map(|((u, v), _)| norm(sub(at(*v), at(*u)))).sum();
    (area, rim)
}

fn face_count(b: &Body) -> u32 {
    (b.analytic.len() as u32).max(b.soup.tri_face.iter().max().map_or(0, |m| m + 1))
}

/// Put one triangulation of the touching faces of `bodies` (meshed at `size`, tessellated within
/// `chordal`) into both bodies' surfaces, and say which faces to freeze.
pub fn share(bodies: &mut [Body], size: f64, chordal: f64) -> Result<Shared, String> {
    let mut out = Shared { frozen: vec![Vec::new(); bodies.len()], ..Shared::default() };
    if bodies.len() < 2 {
        return Ok(out);
    }
    // FieldCraft's bond tolerance: twice the larger chordal tolerance of the two
    let reach = 2.0 * chordal;
    let planar = |(b, f): (usize, u32)| matches!(bodies.get(b).and_then(|x| x.analytic.get(f as usize)), Some(Some(AnalyticSurface::Plane { .. })));
    let pairs = covering_pairs(bodies, reach, chordal, &planar)?;
    let unbonded = |bodies: &[Body], p: &Pair, reason: &'static str, why: String, fault: Option<P>| Unbonded {
        first: p.keep,
        second: p.drop,
        at: touch_point(bodies, p.keep, p.drop, reach).or_else(|| touch_point(bodies, p.drop, p.keep, reach)),
        reason,
        why,
        fault: fault.filter(|p| p.iter().all(|v| v.is_finite())),
    };
    let mut live = vec![true; pairs.len()];
    let mut remainders = Remainders::new();
    for (i, pair) in pairs.iter().enumerate().filter(|(_, p)| p.partial) {
        let face = |(b, f): (usize, u32)| -> (Vec<P>, Vec<[u32; 3]>) {
            let Some(x) = bodies.get(b) else { return (Vec::new(), Vec::new()) };
            let tris = x.soup.triangles.iter().zip(&x.soup.tri_face).filter(|(_, g)| **g == f).map(|(t, _)| *t).collect();
            (x.soup.positions.clone(), tris)
        };
        let ((fp, ft), (gp, gt)) = (face(pair.keep), face(pair.drop));
        let weld = bodies.iter().map(|x| x.soup.weld_distance).fold(0.0, f64::max);
        let why = match fieldcraft_mesh::shell::overlap::remainder((&fp, &ft), (&gp, &gt), weld, reach, DEFAULT_MAX_ELEMENTS) {
            Ok(Remainder::Part(points, tris)) => {
                remainders.insert(pair.drop, (points, tris));
                continue;
            }
            Ok(Remainder::Covered) => "they overlap in part, yet no part of the second is off the first".to_string(),
            Ok(Remainder::Unseparated) => "their outlines could not be put into each other (a region of the second lies both on and off the first)".to_string(),
            Err(e) => format!("putting their outlines into each other failed: {e}"),
        };
        live[i] = false;
        out.refused.push(unbonded(bodies, pair, "outlines", why, None));
    }
    if std::env::var("MECHFABER_FEM_DEBUG").is_ok() {
        eprintln!("join: {} touching pairs ({} partial)", pairs.len(), pairs.iter().filter(|p| p.partial).count());
    }
    for _ in 0..=pairs.len() {
        let chosen: Vec<Pair> = pairs.iter().zip(&live).filter(|(_, l)| **l).map(|(p, _)| *p).collect();
        if chosen.is_empty() {
            return Ok(out);
        }
        let built = match build(bodies, &chosen, &remainders, size, reach)? {
            Ok(built) => built,
            Err(failure) => {
                let near = |(b, f): (usize, u32)| {
                    bodies.get(b).is_some_and(|x| {
                        x.soup.triangles.iter().zip(&x.soup.tri_face).filter(|(_, g)| **g == f).any(|(t, _)| {
                            let [a, bb, c] = t.map(|v| x.soup.positions.get(v as usize).copied().unwrap_or([f64::NAN; 3]));
                            failure.at.iter().any(|&p| norm(sub(closest_on_triangle(p, a, bb, c), p)) <= size)
                        })
                    })
                };
                let mut hit: Vec<usize> = (0..pairs.len()).filter(|&i| live[i] && (near(pairs[i].keep) || near(pairs[i].drop))).collect();
                if hit.is_empty() {
                    let order: Vec<usize> = (0..pairs.len()).filter(|&i| live[i]).collect();
                    hit = first_failing(bodies, &pairs, &order, &remainders, size, reach)?.into_iter().collect();
                }
                if hit.is_empty() {
                    hit = (0..pairs.len()).filter(|&i| live[i]).collect();
                }
                for i in hit {
                    live[i] = false;
                    out.refused.push(unbonded(bodies, &pairs[i], "remesh", format!("remeshing them together failed ({})", failure.why), failure.at.first().copied()));
                }
                continue;
            }
        };
        let open = open_edges(&built);
        if open.is_empty() {
            install(bodies, built);
            for pair in &chosen {
                for (b, f) in [pair.keep, pair.drop] {
                    if let Some(list) = out.frozen.get_mut(b) {
                        list.push(f);
                    }
                }
            }
            for list in &mut out.frozen {
                list.sort_unstable();
                list.dedup();
            }
            out.pairs = chosen.len();
            return Ok(out);
        }
        for o in &open {
            let on = |face: (usize, u32)| face.0 == o.body && o.faces.contains(&face.1);
            let mut hit: Vec<usize> = (0..pairs.len()).filter(|&i| live[i] && (on(pairs[i].keep) || on(pairs[i].drop))).collect();
            if hit.is_empty() {
                hit = (0..pairs.len()).filter(|&i| live[i] && (pairs[i].keep.0 == o.body || pairs[i].drop.0 == o.body)).collect();
            }
            for i in hit {
                live[i] = false;
                let why = format!(
                    "with them shared, body `{}`'s boundary has an edge on {} triangles (at {:.3?}-{:.3?} mm; {} free edges were not put into the faces they lie on)",
                    bodies.get(o.body).map_or("?", |x| x.name.as_str()),
                    o.triangles,
                    o.at.0,
                    o.at.1,
                    built.left
                );
                out.refused.push(unbonded(bodies, &pairs[i], "open_boundary", why, Some(std::array::from_fn(|k| 0.5 * (o.at.0[k] + o.at.1[k])))));
            }
        }
    }
    Ok(out)
}

/// The touching pairs of faces where one covers the other whole, then those of planar faces
/// that overlap in part. A face is dropped once at most.
fn covering_pairs(bodies: &[Body], reach: f64, chordal: f64, planar: &dyn Fn((usize, u32)) -> bool) -> Result<Vec<Pair>, String> {
    let mut surfaces = Vec::with_capacity(bodies.len());
    for b in bodies {
        let options = SurfaceOptions { weld_distance: b.soup.weld_distance, ..SurfaceOptions::default() };
        let surface = BoundarySurface::new(&b.soup.positions, &b.soup.triangles, &b.soup.tri_face, &options).map_err(|e| format!("body `{}`: {e}", b.name))?;
        surfaces.push(surface);
    }
    let refs: Vec<&BoundarySurface> = surfaces.iter().collect();
    let touches = fieldcraft_fcm::touching(&refs, |_, _| reach, |_| chordal).map_err(|e| format!("finding where the bodies touch: {e}"))?;
    let measure = |(b, f): (usize, u32)| bodies.get(b).map_or((0.0, 0.0), |x| face_measure(&x.soup, f));
    let covered = |t: &fieldcraft_fcm::Touch, face: (usize, u32)| {
        let (area, rim) = measure(face);
        (t.area - area).abs() <= reach * rim
    };
    let mut kept: BTreeSet<(usize, u32)> = BTreeSet::new();
    let mut dropped: BTreeMap<(usize, u32), bool> = BTreeMap::new();
    let mut pairs = Vec::new();
    for t in &touches {
        let pair = if covered(t, t.second) {
            Pair { keep: t.first, drop: t.second, partial: false }
        } else if covered(t, t.first) {
            Pair { keep: t.second, drop: t.first, partial: false }
        } else {
            continue;
        };
        if dropped.get(&pair.keep) == Some(&false) || dropped.contains_key(&pair.drop) || kept.contains(&pair.drop) {
            continue;
        }
        kept.insert(pair.keep);
        dropped.insert(pair.drop, false);
        pairs.push(pair);
    }
    for t in touches.iter().filter(|t| !covered(t, t.first) && !covered(t, t.second) && planar(t.first) && planar(t.second)) {
        let free = |keep: (usize, u32), drop: (usize, u32)| dropped.get(&keep) != Some(&false) && !dropped.contains_key(&drop);
        let pair = if free(t.first, t.second) {
            Pair { keep: t.first, drop: t.second, partial: true }
        } else if free(t.second, t.first) {
            Pair { keep: t.second, drop: t.first, partial: true }
        } else {
            continue;
        };
        kept.insert(pair.keep);
        dropped.insert(pair.drop, true);
        pairs.push(pair);
    }
    Ok(pairs)
}

/// Of the pairs `order`, all of which together fail the joint remesh, the first whose addition to
/// those before it fails it (a binary search).
fn first_failing(bodies: &[Body], pairs: &[Pair], order: &[usize], remainders: &Remainders, size: f64, reach: f64) -> Result<Option<usize>, String> {
    let (mut lo, mut hi) = (0, order.len());
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        let prefix: Vec<Pair> = order.iter().take(mid).filter_map(|&i| pairs.get(i).copied()).collect();
        match build(bodies, &prefix, remainders, size, reach)? {
            Ok(_) => lo = mid,
            Err(_) => hi = mid,
        }
    }
    Ok(hi.checked_sub(1).and_then(|k| order.get(k).copied()))
}

/// The bodies `pairs` involve remeshed together at `size` with the covered faces left out, and
/// each body's boundary from it.
fn build(bodies: &[Body], pairs: &[Pair], remainders: &Remainders, size: f64, reach: f64) -> Result<Result<Built, Failure>, String> {
    let t0 = std::time::Instant::now();
    let r = build_inner(bodies, pairs, remainders, size, reach);
    if std::env::var("MECHFABER_FEM_DEBUG").is_ok() {
        let how = match &r {
            Ok(Ok(_)) => "built".to_string(),
            Ok(Err(f)) => format!("failed: {}", f.why),
            Err(e) => format!("error: {e}"),
        };
        eprintln!("join: remesh with {} pairs took {:.2} s: {how}", pairs.len(), t0.elapsed().as_secs_f64());
    }
    r
}

fn build_inner(bodies: &[Body], pairs: &[Pair], remainders: &Remainders, size: f64, reach: f64) -> Result<Result<Built, Failure>, String> {
    let involved: BTreeSet<usize> = pairs.iter().flat_map(|p| [p.keep.0, p.drop.0]).collect();
    let dropped: BTreeSet<(usize, u32)> = pairs.iter().map(|p| p.drop).collect();
    let too_many = || "too many points or faces to share the touching faces".to_string();
    let mut soup = Soup::default();
    let mut owner: Vec<(usize, u32)> = Vec::new();
    let mut first_face: BTreeMap<usize, u32> = BTreeMap::new();
    let mut analytic = Vec::new();
    for &b in &involved {
        let Some(x) = bodies.get(b) else { continue };
        let base = u32::try_from(soup.positions.len()).map_err(|_| too_many())?;
        let faces = face_count(x);
        let first = u32::try_from(owner.len()).map_err(|_| too_many())?;
        first_face.insert(b, first);
        soup.positions.extend(&x.soup.positions);
        for (t, &f) in x.soup.triangles.iter().zip(&x.soup.tri_face) {
            if !dropped.contains(&(b, f)) {
                soup.triangles.push(t.map(|v| v + base));
                soup.tri_face.push(first + f);
            }
        }
        for pair in pairs.iter().filter(|p| p.partial && p.drop.0 == b) {
            let Some((points, tris)) = remainders.get(&pair.drop) else { continue };
            let base = u32::try_from(soup.positions.len()).map_err(|_| too_many())?;
            soup.positions.extend(points);
            soup.triangles.extend(tris.iter().map(|t| t.map(|v| v + base)));
            soup.tri_face.extend(std::iter::repeat_n(first + pair.drop.1, tris.len()));
        }
        soup.weld_distance = soup.weld_distance.max(x.soup.weld_distance);
        owner.extend((0..faces).map(|f| (b, f)));
        let mut surfaces = x.analytic.clone();
        surfaces.resize(faces as usize, None);
        analytic.extend(surfaces);
    }
    fieldcraft_mesh::shell::overlap::split_t_junctions(&soup.positions, &mut soup.triangles, &mut soup.tri_face, reach).map_err(|e| e.to_string())?;
    let soup = stitch::stitch(&soup, reach)?;
    let shell = ShellInput {
        positions: &soup.positions,
        triangles: &soup.triangles,
        tri_face: &soup.tri_face,
        weld_distance: soup.weld_distance,
        analytic: &analytic,
        imprint_distance: reach,
    };
    let mesh = match shell_mesh(&shell, &ShellOptions { size, max_elements: DEFAULT_MAX_ELEMENTS, ..ShellOptions::default() }) {
        Ok(mesh) => mesh,
        Err(e) => {
            let at = e
                .message()
                .0
                .iter()
                .filter_map(|part| match part {
                    fieldcraft_mesh::message::Part::Point(c) => match c.as_slice() {
                        &[x, y, z] => Some([x, y, z]),
                        _ => None,
                    },
                    _ => None,
                })
                .collect();
            return Ok(Err(Failure { why: e.to_string(), at }));
        }
    };
    let point = |v: u32| mesh.points.get(v as usize).copied().unwrap_or([f64::NAN; 3]);
    let mut boundaries: BTreeMap<usize, (Vec<[u32; 3]>, Vec<u32>)> = involved.iter().map(|&b| (b, (Vec::new(), Vec::new()))).collect();
    for (t, &g) in mesh.triangles.iter().zip(&mesh.tri_face) {
        if let Some(&(b, f)) = owner.get(g as usize) {
            if let Some(x) = boundaries.get_mut(&b) {
                x.0.push(*t);
                x.1.push(f);
            }
        }
    }
    for pair in pairs {
        let (Some(&first), Some(other)) = (first_face.get(&pair.keep.0), bodies.get(pair.drop.0)) else { continue };
        let keep = first + pair.keep.1;
        let at = |v: u32| other.soup.positions.get(v as usize).copied().unwrap_or([f64::NAN; 3]);
        let covered: Vec<[P; 3]> = other.soup.triangles.iter().zip(&other.soup.tri_face).filter(|(_, f)| **f == pair.drop.1).map(|(t, _)| t.map(at)).collect();
        let on_covered = |p: P| covered.iter().any(|&[a, b, c]| norm(sub(closest_on_triangle(p, a, b, c), p)) <= reach);
        let inside: Vec<[u32; 3]> =
            mesh.triangles.iter().zip(&mesh.tri_face).filter(|(t, g)| **g == keep && t.iter().all(|&v| on_covered(point(v)))).map(|(t, _)| *t).collect();
        if let Some(x) = boundaries.get_mut(&pair.drop.0) {
            for t in inside {
                x.0.push([t[0], t[2], t[1]]);
                x.1.push(pair.drop.1);
            }
        }
    }
    Ok(Ok(Built { boundaries, left: mesh.report.imprinted.left, points: mesh.points }))
}

fn open_edges(built: &Built) -> Vec<Open> {
    let point = |v: u32| built.points.get(v as usize).copied().unwrap_or([f64::NAN; 3]);
    let mut out = Vec::new();
    for (&body, (tris, faces)) in &built.boundaries {
        let mut uses: BTreeMap<(u32, u32), Vec<u32>> = BTreeMap::new();
        for (t, &f) in tris.iter().zip(faces) {
            for k in 0..3 {
                let (u, v) = (t[k], t[(k + 1) % 3]);
                uses.entry((u.min(v), u.max(v))).or_default().push(f);
            }
        }
        for ((u, v), on) in uses {
            if on.len() != 2 {
                out.push(Open { body, triangles: on.len(), faces: on.into_iter().collect(), at: (point(u), point(v)) });
            }
        }
    }
    out
}

fn install(bodies: &mut [Body], built: Built) {
    let point = |v: u32| built.points.get(v as usize).copied().unwrap_or([f64::NAN; 3]);
    for (b, (tris, faces)) in built.boundaries {
        let Some(x) = bodies.get_mut(b) else { continue };
        let mut new: BTreeMap<u32, u32> = BTreeMap::new();
        let mut positions: Vec<P> = Vec::new();
        let mut triangles = Vec::with_capacity(tris.len());
        for t in tris {
            triangles.push(t.map(|v| {
                *new.entry(v).or_insert_with(|| {
                    positions.push(point(v));
                    (positions.len() - 1) as u32
                })
            }));
        }
        x.soup.positions = positions;
        x.soup.triangles = triangles;
        x.soup.tri_face = faces;
    }
}
