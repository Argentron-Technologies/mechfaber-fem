//! MODIFIED for MechFaber (not in FieldCraft): a large mesh worked on in blocks, each on its own
//! core. The operations of coarsening, refinement and improvement are local, but each may change
//! anything round it, so two cannot run in one mesh at once. Cut into slices across its longest
//! side, the mesh is a set of meshes that share nothing but the faces of the cuts. Those are held
//! still while the slices are worked on; the slices are joined again, and the tetrahedra round the
//! cuts are worked on in the same way, now with what is round THEM held still.
//!
//! The slices depend on the mesh alone, never on the number of cores, and are joined in order: the
//! result is the same on any machine.

use crate::Result;

use super::complex::{BoundaryTag, EDGES, IdMap, NONE, TetComplex, VertexKind, corrupt, sorted2};
use super::measure::{self, P};

/// The tag of a cut's faces (no B-rep face has it).
const CUT: u32 = NONE - 7;
/// The fewest tetrahedra worth a slice.
const LEAST: usize = 6000;
/// The thinnest slice, and how far from a cut the second round reaches, in mesh sizes.
const THIN: f64 = 4.5;
const NEAR: f64 = 1.5;
/// The most slices.
const MOST: usize = 24;

/// Where to cut: the axis and the planes across it. None where the mesh is too small for it.
pub struct Cuts {
    axis: usize,
    at: Vec<f64>,
    size: f64,
}

/// Which block each tetrahedron slot is in (`NONE`: none, it stays as it is), and how many.
pub struct Blocks {
    of: Vec<u32>,
    count: usize,
}

fn middle(cx: &TetComplex, vs: [u32; 4]) -> Result<P> {
    Ok(measure::centroid(&cx.coords(vs)?))
}

impl Cuts {
    pub fn of(cx: &TetComplex, size: f64) -> Result<Cuts> {
        let mids = cx.live_tets().map(|(_, vs)| middle(cx, vs)).collect::<Result<Vec<P>>>()?;
        let range = |k: usize| mids.iter().fold([f64::INFINITY, f64::NEG_INFINITY], |r, p| [r[0].min(p[k]), r[1].max(p[k])]);
        let spans: [[f64; 2]; 3] = std::array::from_fn(range);
        let axis = (0..3).max_by(|&a, &b| (spans[a][1] - spans[a][0]).total_cmp(&(spans[b][1] - spans[b][0]))).unwrap_or(0);
        let mut along: Vec<f64> = mids.iter().map(|p| p[axis]).collect();
        along.sort_unstable_by(f64::total_cmp);
        let n = (along.len() / LEAST).min(MOST);
        let mut at: Vec<f64> = Vec::new();
        for i in 1..n {
            let Some(&c) = along.get(i * along.len() / n) else { continue };
            let last = at.last().copied().unwrap_or(spans[axis][0]);
            if c - last >= THIN * size && spans[axis][1] - c >= THIN * size {
                at.push(c);
            }
        }
        Ok(Cuts { axis, at, size })
    }

    pub fn is_empty(&self) -> bool {
        self.at.is_empty()
    }

    /// The slices between the cuts.
    pub fn slices(&self, cx: &TetComplex) -> Result<Blocks> {
        let mut of = vec![NONE; cx.slots()];
        for (t, vs) in cx.live_tets() {
            let x = middle(cx, vs)?[self.axis];
            if let Some(o) = of.get_mut(t as usize) {
                *o = self.at.partition_point(|c| *c <= x) as u32;
            }
        }
        Ok(Blocks { of, count: self.at.len() + 1 })
    }

    /// The tetrahedra near the cuts, or holding one of the vertices `held` still in the first round,
    /// and those that touch them, in groups that share no vertex.
    pub fn seams(&self, cx: &TetComplex, held: &[bool]) -> Result<Blocks> {
        let mut near = vec![false; cx.point_count()];
        let mark = |near: &mut Vec<bool>, vs: [u32; 4]| {
            for v in vs {
                if let Some(n) = near.get_mut(v as usize) {
                    *n = true;
                }
            }
        };
        let is = |of: &[bool], vs: &[u32; 4]| vs.iter().any(|&v| of.get(v as usize) == Some(&true));
        for (_, vs) in cx.live_tets() {
            let x = middle(cx, vs)?[self.axis];
            if is(held, &vs) || self.at.iter().any(|c| (c - x).abs() < NEAR * self.size) {
                mark(&mut near, vs);
            }
        }
        // the groups: vertices joined through the tetrahedra taken
        let mut up: Vec<u32> = (0..cx.point_count() as u32).collect();
        fn root(up: &mut [u32], mut v: u32) -> u32 {
            while let Some(&u) = up.get(v as usize) {
                if u == v {
                    break;
                }
                let next = up.get(u as usize).copied().unwrap_or(u);
                if let Some(s) = up.get_mut(v as usize) {
                    *s = next;
                }
                v = next;
            }
            v
        }
        let taken: Vec<(u32, [u32; 4])> = cx.live_tets().filter(|(_, vs)| is(&near, vs)).collect();
        for (_, vs) in &taken {
            let a = root(&mut up, vs[0]);
            for &v in &vs[1..] {
                let b = root(&mut up, v);
                if let Some(s) = up.get_mut(b as usize) {
                    *s = a;
                }
            }
        }
        let mut of = vec![NONE; cx.slots()];
        let mut number: IdMap<u32, u32> = IdMap::default();
        for (t, vs) in taken {
            let next = number.len() as u32;
            let g = *number.entry(root(&mut up, vs[0])).or_insert(next);
            if let Some(o) = of.get_mut(t as usize) {
                *o = g;
            }
        }
        Ok(Blocks { of, count: number.len() })
    }
}

/// One block as a mesh of its own, and the vertex of the whole each of its vertices is.
struct Block {
    cx: TetComplex,
    whole: Vec<u32>,
}

/// The vertices in tetrahedra of more than one block (or of one and of none): held still.
fn shared(cx: &TetComplex, blocks: &Blocks) -> Vec<bool> {
    let mut owner = vec![NONE - 1; cx.point_count()];
    let mut out = vec![false; cx.point_count()];
    for (t, vs) in cx.live_tets() {
        let b = blocks.of.get(t as usize).copied().unwrap_or(NONE);
        for v in vs {
            if let (Some(o), Some(s)) = (owner.get_mut(v as usize), out.get_mut(v as usize)) {
                if *o == NONE - 1 {
                    *o = b;
                } else if *o != b {
                    *s = true;
                }
            }
        }
    }
    out
}

fn take(cx: &TetComplex, blocks: &Blocks, b: u32, tets: &[u32], held: &[bool], frozen: &[u32], cell: f64) -> Result<Block> {
    let mut id: IdMap<u32, u32> = IdMap::default();
    let (mut whole, mut points, mut kinds) = (Vec::new(), Vec::new(), Vec::new());
    let (mut own, mut boundary): (Vec<[u32; 4]>, Vec<BoundaryTag>) = (Vec::with_capacity(tets.len()), Vec::new());
    let mut curves = Vec::new();
    for &t in tets {
        let (vs, ns, tags) = (cx.tet(t)?, cx.adj(t)?, cx.tags(t)?);
        let mut mine = [0; 4];
        for (m, v) in mine.iter_mut().zip(vs) {
            *m = match id.get(&v) {
                Some(&i) => i,
                None => {
                    let i = whole.len() as u32;
                    id.insert(v, i);
                    whole.push(v);
                    points.push(cx.xyz(v)?);
                    kinds.push(if held.get(v as usize) == Some(&true) { VertexKind::Corner } else { cx.kind(v) });
                    i
                }
            };
        }
        for k in 0..4 {
            if ns[k] == NONE {
                boundary.push((own.len() as u32, k, tags[k]));
            } else if blocks.of.get(ns[k] as usize) != Some(&b) {
                boundary.push((own.len() as u32, k, CUT));
            }
        }
        for &(i, j) in &EDGES {
            if let Some(c) = cx.curve(vs[i], vs[j]) {
                curves.push((sorted2(mine[i], mine[j]), c));
            }
        }
        own.push(mine);
    }
    curves.sort_unstable();
    curves.dedup();
    let mut block = TetComplex::with_invalid(&points, kinds, &own, &boundary, &curves, cx.max_points(), cx.max_tets())?;
    block.freeze_faces(&frozen.iter().copied().chain([CUT]).collect::<Vec<u32>>());
    block.index_skin(cell)?;
    Ok(Block { cx: block, whole })
}

/// `work` done on every block at once, and the blocks joined again with what is in none. Also what
/// each returned, and the vertices that were held still.
pub fn work<R: Send>(
    cx: &TetComplex,
    blocks: &Blocks,
    frozen: &[u32],
    cell: f64,
    work: impl Fn(&mut TetComplex) -> Result<R> + Sync + Send,
) -> Result<(TetComplex, Vec<R>, Vec<bool>)> {
    let held = shared(cx, blocks);
    let mut lists: Vec<Vec<u32>> = vec![Vec::new(); blocks.count];
    let mut rest: Vec<u32> = Vec::new();
    for (t, _) in cx.live_tets() {
        let b = blocks.of.get(t as usize).copied().unwrap_or(NONE);
        lists.get_mut(b as usize).unwrap_or(&mut rest).push(t);
    }
    let done = fieldcraft_parallel::map_grained(lists.len(), 1, |b| -> Result<(Vec<u32>, super::complex::Compacted, Vec<VertexKind>, R)> {
        let mut block = take(cx, blocks, b as u32, lists.get(b).map_or(&[], Vec::as_slice), &held, frozen, cell)?;
        let said = work(&mut block.cx)?;
        let c = block.cx.compact()?;
        let kinds = c.source.iter().map(|&v| block.cx.kind(v)).collect();
        Ok((block.whole, c, kinds, said))
    });
    // the whole again: every vertex keeps its number, the new ones follow
    let n = cx.point_count() as u32;
    let mut points = (0..n).map(|v| cx.xyz(v)).collect::<Result<Vec<P>>>()?;
    let mut kinds: Vec<VertexKind> = (0..n).map(|v| cx.kind(v)).collect();
    let (mut tets, mut boundary, mut curves, mut said) = (Vec::new(), Vec::<BoundaryTag>::new(), Vec::new(), Vec::new());
    for t in rest {
        let (vs, ns, tags) = (cx.tet(t)?, cx.adj(t)?, cx.tags(t)?);
        boundary.extend((0..4).filter(|&k| ns[k] == NONE).map(|k| (tets.len() as u32, k, tags[k])));
        curves.extend(EDGES.iter().filter_map(|&(i, j)| cx.curve(vs[i], vs[j]).map(|c| (sorted2(vs[i], vs[j]), c))));
        tets.push(vs);
    }
    for one in done {
        let (whole, c, own, r) = one?;
        said.push(r);
        let mut to = Vec::with_capacity(c.points.len());
        for ((x, kind), s) in c.points.iter().zip(own).zip(&c.source) {
            let v = match whole.get(*s as usize) {
                Some(&v) => {
                    if held.get(v as usize) != Some(&true) {
                        *points.get_mut(v as usize).ok_or_else(|| corrupt("a block's vertex"))? = *x;
                        *kinds.get_mut(v as usize).ok_or_else(|| corrupt("a block's vertex"))? = kind;
                    }
                    v
                }
                None => {
                    points.push(*x);
                    kinds.push(kind);
                    points.len() as u32 - 1
                }
            };
            to.push(v);
        }
        let of = |v: u32| to.get(v as usize).copied().unwrap_or(NONE);
        let first = tets.len() as u32;
        boundary.extend(c.boundary.iter().filter(|b| b.2 != CUT).map(|&(t, k, tag)| (first + t, k, tag)));
        curves.extend(c.curves.iter().map(|&((a, b), k)| (sorted2(of(a), of(b)), k)));
        tets.extend(c.tets.iter().map(|t| t.map(of)));
    }
    curves.sort_unstable();
    curves.dedup();
    let mut whole = TetComplex::with_invalid(&points, kinds, &tets, &boundary, &curves, cx.max_points(), cx.max_tets())?;
    whole.freeze_faces(frozen);
    whole.index_skin(cell)?;
    Ok((whole, said, held))
}
