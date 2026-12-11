//! Next-edge max-regret. Rows: lines, BOS; columns: lines, EOS.
use std::cmp::Ordering;
use std::collections::BinaryHeap;

#[derive(Clone, Debug)]
pub struct Edge {
    pub source: usize,
    pub target: usize,
    pub regret: f64,
}

#[derive(Clone, Copy, Debug)]
struct Candidate {
    regret: f64,
    score: f64,
    source: usize,
    target: usize,
    version: usize,
}
impl PartialEq for Candidate {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for Candidate {}
impl PartialOrd for Candidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Candidate {
    fn cmp(&self, other: &Self) -> Ordering {
        self.regret
            .partial_cmp(&other.regret)
            .unwrap()
            .then(self.score.partial_cmp(&other.score).unwrap())
            .then(other.source.cmp(&self.source))
            .then(other.target.cmp(&self.target))
            .then(self.version.cmp(&other.version))
    }
}

struct UnionFind {
    parent: Vec<usize>,
    size: Vec<usize>,
}
impl UnionFind {
    fn root(&mut self, x: usize) -> usize {
        let p = self.parent[x];
        if p != x {
            self.parent[x] = self.root(p);
        }
        self.parent[x]
    }
    fn join(&mut self, a: usize, b: usize) {
        let (mut a, mut b) = (self.root(a), self.root(b));
        if a == b {
            return;
        }
        if self.size[a] < self.size[b] {
            std::mem::swap(&mut a, &mut b);
        }
        self.parent[b] = a;
        self.size[a] += self.size[b];
    }
}

fn allowed(s: usize, t: usize, n: usize, used: &[bool], uf: &mut UnionFind) -> bool {
    !used[t] && s != t && uf.root(s) != uf.root(if t == n { n + 1 } else { t })
}

/// Deterministic heuristic, not an exact maximum-weight Hamiltonian path solver.
/// Invalid edges may be -infinity. A constrained instance can fail even if a
/// Hamiltonian path exists: no fallback or invented edges are used.
pub fn decode(scores: &[f64], n: usize) -> Result<(Vec<usize>, Vec<Edge>), &'static str> {
    let m = n.checked_add(1).ok_or("size overflow")?;
    if m.checked_mul(m) != Some(scores.len()) {
        return Err("matrix shape");
    }
    if scores.iter().any(|s| s.is_nan() || *s == f64::INFINITY) {
        return Err("invalid score");
    }
    if n == 0 {
        if !scores[0].is_finite() {
            return Err("no path");
        }
        return Ok((
            vec![],
            vec![Edge {
                source: 0,
                target: 0,
                regret: f64::INFINITY,
            }],
        ));
    }
    let mut uf = UnionFind {
        parent: (0..n + 2).collect(),
        size: vec![1; n + 2],
    };
    // Virtual EOS -> BOS closes the final path into a cycle. Forbidding that
    // cycle until the last edge prevents a premature BOS -> ... -> EOS path.
    uf.join(n, n + 1);
    let ranked: Vec<Vec<usize>> = (0..m)
        .map(|s| {
            let mut row: Vec<_> = (0..m)
                .filter(|&t| scores[s * m + t].is_finite() && !(s == t && s < n))
                .collect();
            row.sort_unstable_by(|&a, &b| {
                scores[s * m + b]
                    .partial_cmp(&scores[s * m + a])
                    .unwrap()
                    .then(a.cmp(&b))
            });
            row
        })
        .collect();
    let mut positions = vec![0; m];
    let mut top: Vec<Option<(usize, Option<usize>)>> = vec![None; m];
    let mut versions = vec![0; m];
    let mut outgoing = vec![None; m];
    let mut incoming = vec![false; m];
    let mut heap = BinaryHeap::new();
    let mut edges = Vec::with_capacity(m);
    for step in 0..m {
        if step == n {
            let s = outgoing
                .iter()
                .position(Option::is_none)
                .ok_or("missing source")?;
            let t = incoming.iter().position(|v| !v).ok_or("missing target")?;
            if (s == t && s < n) || !scores[s * m + t].is_finite() {
                return Err("no path");
            }
            outgoing[s] = Some(t);
            edges.push(Edge {
                source: s,
                target: t,
                regret: f64::INFINITY,
            });
            break;
        }
        for s in 0..m {
            if outgoing[s].is_some() {
                continue;
            }
            if let Some((a, b)) = top[s] {
                if allowed(s, a, n, &incoming, &mut uf)
                    && b.map_or(true, |b| allowed(s, b, n, &incoming, &mut uf))
                {
                    continue;
                }
            }
            // Invalidity is monotone until the final edge. Scan each sorted
            // row amortized O(N); retain the second candidate for next time.
            let row = &ranked[s];
            let mut best =
                top[s].and_then(|(a, _)| allowed(s, a, n, &incoming, &mut uf).then_some(a));
            let mut second = None;
            let mut p = positions[s];
            while p < row.len() {
                let t = row[p];
                if allowed(s, t, n, &incoming, &mut uf) {
                    if best.is_none() {
                        best = Some(t);
                    } else {
                        second = Some(t);
                        break;
                    }
                }
                p += 1;
            }
            positions[s] = p;
            versions[s] += 1;
            top[s] = best.map(|a| (a, second));
            if let Some(t) = best {
                let score = scores[s * m + t];
                // +inf means forced, not overflow of two finite scores.
                let regret =
                    second.map_or(f64::INFINITY, |b| (score - scores[s * m + b]).min(f64::MAX));
                heap.push(Candidate {
                    regret,
                    score,
                    source: s,
                    target: t,
                    version: versions[s],
                });
            }
        }
        let chosen = loop {
            let c = heap.pop().ok_or("no path")?;
            if outgoing[c.source].is_none() && versions[c.source] == c.version {
                break c;
            }
        };
        outgoing[chosen.source] = Some(chosen.target);
        incoming[chosen.target] = true;
        uf.join(
            chosen.source,
            if chosen.target == n {
                n + 1
            } else {
                chosen.target
            },
        );
        edges.push(Edge {
            source: chosen.source,
            target: chosen.target,
            regret: chosen.regret,
        });
    }
    let mut order = Vec::with_capacity(n);
    let mut current = outgoing[n].ok_or("missing BOS")?;
    for _ in 0..n {
        if current == n {
            return Err("early EOS");
        }
        order.push(current);
        current = outgoing[current].ok_or("missing edge")?;
    }
    if current != n {
        return Err("missing EOS");
    }
    Ok((order, edges))
}

/// C ABI. Returns 0 on success, 1 on invalid input/no path, 2 on panic.
///
/// # Safety
/// scores must point to (n+1)^2 doubles; order to n usize values; sources,
/// targets and regrets to n+1 elements each. Buffers must be aligned, valid
/// and nonoverlapping. For n=0, order must still be non-null and aligned.
#[no_mangle]
pub unsafe extern "C" fn order_decode(
    n: usize,
    scores: *const f64,
    order: *mut usize,
    sources: *mut usize,
    targets: *mut usize,
    regrets: *mut f64,
) -> i32 {
    if scores.is_null()
        || order.is_null()
        || sources.is_null()
        || targets.is_null()
        || regrets.is_null()
    {
        return 1;
    }
    let Some(m) = n.checked_add(1) else {
        return 1;
    };
    let Some(len) = m.checked_mul(m) else {
        return 1;
    };
    if len > isize::MAX as usize / std::mem::size_of::<f64>() {
        return 1;
    }
    let result = std::panic::catch_unwind(|| {
        let (path, edges) = decode(std::slice::from_raw_parts(scores, len), n)?;
        std::ptr::copy_nonoverlapping(path.as_ptr(), order, n);
        for (i, edge) in edges.iter().enumerate() {
            *sources.add(i) = edge.source;
            *targets.add(i) = edge.target;
            *regrets.add(i) = edge.regret;
        }
        Ok::<_, &'static str>(())
    });
    match result {
        Ok(Ok(())) => 0,
        Ok(Err(_)) => 1,
        Err(_) => 2,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn empty_single_and_bad_input() {
        assert_eq!(decode(&[0.], 0).unwrap().0, Vec::<usize>::new());
        assert_eq!(decode(&[100., 1., 1., 100.], 1).unwrap().0, vec![0]);
        assert!(decode(&[f64::NAN], 0).is_err());
        assert!(decode(&[f64::NEG_INFINITY], 0).is_err());
        assert!(decode(&[], 1).is_err());
    }
    #[test]
    fn no_early_eos_or_subcycle() {
        let scores = [0., 20., 1., 20., 0., 1., 1., 1., 1000.];
        let (path, edges) = decode(&scores, 2).unwrap();
        assert_eq!(path.len(), 2);
        assert_ne!(path[0], path[1]);
        assert_eq!(edges.len(), 3);
        assert!(!edges.iter().any(|e| e.source == 2 && e.target == 2));
    }
}
