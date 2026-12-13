//! Looks for the kernel's filter in another shape: boxes. Three bytes of a code point give three indices of
//! six bits, each index reads a table of 64, and the code point is stopped where the three answers have a
//! bit in common. A bit is a box, a set of first indices by a set of second by a set of third, and the boxes
//! together hold every code point the rules look at. What else they hold is a false stop: allowed, and what
//! the search makes little of.
//!
//! ```sh
//! cargo run --release --example boxes -- corpus/*.txt
//! cargo run --release --example boxes -- --boxes 16 --all corpus/*.txt
//! ```
//!
//! An index is a byte, or a byte with another moved a few bits and xored in: what NEON and AVX2 both do to
//! bytes without a multiplication. Every pair of such indices is tried with the last byte as the third, or
//! with `--all` every three. For each the boxes are made by merging, then mended one block at a time, and
//! the answer is kept if it lets through as much of every text as the filter the library has today.
//!
//! With `--nibbles 4` a box is narrower, a set of low nibbles by a set of high ones for every index: six
//! tables of sixteen, which is what `pshufb` and `tbl` read in one go. With 3 or 2 the high part is the bits
//! above the low three or two, and the two parts share a bit or two. Only the bytes as they are are tried.
//!
//! With `--intervals N` no box is looked for: the filter of today is kept, a key with its one interval, and
//! `N` runs are looked for that a compare of bytes would tell, so that an interval need not reach them.
//!
//! With `--told N` the boxes are let off `N` runs of code points, which a few compares of bytes tell
//! instead, as the kernel tells Hangul and the flags: the runs whose going makes the boxes cheapest.
use std::collections::HashMap;
use std::fmt;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Mutex;

use zwj::filter::BYTES;
use zwj::ucd::{props, Sym};

/// The three bytes the filter has of a code point at its lead: the lead, the byte after it, and the last it
/// looks at, which of two bytes is the byte after again and of four the third.
fn asked(c: char) -> [u8; 3] {
    let mut b = [0u8; 4];
    let n = c.encode_utf8(&mut b).len();
    [b[0], b[1], if n == 2 { b[1] } else { b[2] }]
}

/// Whether the filter of today stops the code point of these bytes: `src/filter.rs`, a byte at a time.
fn today(b: [u8; 3]) -> bool {
    let (g, v, lo, len) = (
        &BYTES[..64],
        &BYTES[64..192],
        &BYTES[192..320],
        &BYTES[320..448],
    );
    let key = g[usize::from(b[0] & 63)];
    let slot = usize::from(
        if b[0] < 0xE0 {
            key
        } else {
            key.wrapping_add(b[1])
        } & 0x7F,
    );
    // Where the interval stops, a lead that has its runs written down is asked again by the bytes.
    v[slot] == b[0] && b[2].wrapping_sub(lo[slot]) <= len[slot] && zwj::filter::real(b[0], b[1]).unwrap_or(true)
}

/// Whether the rules look at a code point: what sticks, and what needs a partner the starts do not give.
fn looked_at(s: Sym) -> bool {
    matches!(
        s.gcb,
        "Extend" | "SpacingMark" | "ZWJ" | "Prepend" | "L" | "V" | "T" | "Regional_Indicator"
    )
}

/// What the filter can tell apart: the code points by the three bytes it asks. One of four bytes is one
/// with the 63 that share its first three.
struct Cells {
    bytes: Vec<[u8; 3]>,
    id: HashMap<[u8; 3], u32>,
    /// A code point of the cell is one the rules look at.
    stop: Vec<bool>,
    /// The cell has a code point of the first three planes that is not: a false stop there costs the floor.
    floor: Vec<bool>,
    /// How often the texts have a code point of the cell that is not, a text weighing as much as another.
    weight: Vec<f32>,
}

impl Cells {
    fn new(p: &[Sym]) -> Cells {
        let mut cells = Cells {
            bytes: Vec::new(),
            id: HashMap::new(),
            stop: Vec::new(),
            floor: Vec::new(),
            weight: Vec::new(),
        };
        for c in (0x80..0x110000).filter_map(char::from_u32) {
            let k = cells.of(c);
            if looked_at(p[c as usize]) {
                cells.stop[k] = true;
            } else if (c as u32) < 0x30000 {
                cells.floor[k] = true;
            }
        }
        cells
    }

    fn of(&mut self, c: char) -> usize {
        let b = asked(c);
        let n = self.bytes.len();
        let k = *self.id.entry(b).or_insert(n as u32) as usize;
        if k == n {
            self.bytes.push(b);
            self.stop.push(false);
            self.floor.push(false);
            self.weight.push(0.0);
        }
        k
    }
}

/// A text as the filter sees it: where its code points past ASCII start, and their cells.
struct Text {
    name: String,
    len: usize,
    chars: usize,
    at: Vec<(u32, u32)>,
}

impl Text {
    /// The part of the blocks of `n` bytes that no stopped code point starts in.
    fn through(&self, hit: &[bool], n: usize) -> f64 {
        let (mut stopped, mut last) = (0usize, usize::MAX);
        for &(at, cell) in &self.at {
            let block = at as usize / n;
            if hit[cell as usize] && block != last {
                stopped += 1;
                last = block;
            }
        }
        1.0 - stopped as f64 / (self.len / n + 1) as f64
    }

    /// False stops in a thousand code points.
    fn falses(&self, hit: &[bool], stop: &[bool]) -> f64 {
        1000.0
            * self
                .at
                .iter()
                .filter(|&&(_, c)| hit[c as usize] && !stop[c as usize])
                .count() as f64
            / self.chars as f64
    }
}

const NAMES: [&str; 3] = ["lead", "next", "last"];

/// An index of six bits: a byte of the three, or a byte with another moved and xored in.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Index {
    of: u8,
    with: Option<(u8, i8)>,
}

impl Index {
    fn at(self, b: [u8; 3]) -> u8 {
        let other = self.with.map_or(0, |(v, s)| {
            if s >= 0 {
                b[usize::from(v)] << s
            } else {
                b[usize::from(v)] >> -s
            }
        });
        (b[usize::from(self.of)] ^ other) & 63
    }
}

impl fmt::Display for Index {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", NAMES[usize::from(self.of)])?;
        match self.with {
            None => Ok(()),
            Some((v, s)) if s >= 0 => write!(f, " ^ {} << {s}", NAMES[usize::from(v)]),
            Some((v, s)) => write!(f, " ^ {} >> {}", NAMES[usize::from(v)], -s),
        }
    }
}

/// Every index that differs from the others on some cell, the plain ones first, with its value at every cell.
fn family(cells: &Cells) -> Vec<(Index, Vec<u8>)> {
    let mut all = Vec::new();
    for of in 0..3 {
        all.push(Index { of, with: None });
    }
    for s in [0i8, 1, -1, 2, -2, 3, -3, 4, -4, 5, -5] {
        for of in 0..3 {
            for v in 0..3 {
                if !(s == 0 && v <= of) {
                    all.push(Index {
                        of,
                        with: Some((v, s)),
                    });
                }
            }
        }
    }
    let mut seen = HashMap::new();
    all.into_iter()
        .filter_map(|x| {
            let at: Vec<u8> = cells.bytes.iter().map(|&b| x.at(b)).collect();
            // Two indices that part the cells alike are one: the boxes do not care what a part is called.
            let (mut names, mut next) = ([u8::MAX; 64], 0);
            let parts: Vec<u8> = at
                .iter()
                .map(|&v| {
                    let name = &mut names[usize::from(v)];
                    if *name == u8::MAX {
                        (*name, next) = (next, next + 1);
                    }
                    *name
                })
                .collect();
            seen.insert(parts, ()).is_none().then_some((x, at))
        })
        .collect()
}

/// A box: the first indices, the second and the third it has, a bit each.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug, Default)]
struct Bx {
    a: u64,
    b: u64,
    c: u64,
}

impl Bx {
    fn or(self, o: Bx) -> Bx {
        Bx {
            a: self.a | o.a,
            b: self.b | o.b,
            c: self.c | o.c,
        }
    }
}

/// The least set that has `set` and is a set of low nibbles by a set of what is left above `shift` bits:
/// what two tables of sixteen and an AND can say of an index, where a table of 64 says any set.
fn close(set: u64, shift: u8) -> u64 {
    let low = (set | set >> 16 | set >> 32 | set >> 48) & 0xFFFF;
    let run = u64::MAX >> (64 - (1u32 << shift));
    let high = bits(set).fold(0, |m, v| m | run << (v >> shift << shift));
    low * 0x0001_0001_0001_0001 & high
}

fn bits(mut m: u64) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        (m != 0).then(|| {
            let i = m.trailing_zeros() as usize;
            m &= m - 1;
            i
        })
    })
}

/// The cells by three indices: for the first two, the third of those that must be stopped, of those that
/// cost the floor and of those the texts have, and what the texts' cost.
struct Grid {
    need: Vec<u64>,
    calm: Vec<u64>,
    heavy: Vec<u64>,
    some: [u64; 64],
    weight: Vec<f32>,
}

impl Grid {
    fn new() -> Grid {
        Grid {
            need: vec![0; 4096],
            calm: vec![0; 4096],
            heavy: vec![0; 4096],
            some: [0; 64],
            weight: vec![0.0; 1 << 18],
        }
    }

    fn fill(&mut self, cells: &Cells, told: &[bool], at: [&[u8]; 3]) {
        self.need.fill(0);
        self.calm.fill(0);
        self.heavy.fill(0);
        self.some = [0; 64];
        self.weight.fill(0.0);
        for k in 0..cells.bytes.len() {
            let (a, b, c) = (
                usize::from(at[0][k]),
                usize::from(at[1][k]),
                usize::from(at[2][k]),
            );
            let i = 64 * a + b;
            if cells.stop[k] {
                // One told by its bytes is nobody's to hold: stopped anyway, and no box pays for it.
                if !told[k] {
                    self.need[i] |= 1 << c;
                }
                continue;
            }
            if cells.floor[k] {
                self.calm[i] |= 1 << c;
                self.some[a] |= 1 << b;
            }
            if cells.weight[k] > 0.0 {
                self.heavy[i] |= 1 << c;
                self.some[a] |= 1 << b;
                self.weight[64 * i + c] += cells.weight[k];
            }
        }
    }

    /// What a box costs: the texts' code points it stops for nothing, and the floor for every other place.
    fn cost(&self, x: Bx, floor: f64) -> f64 {
        let mut sum = 0.0;
        for a in bits(x.a) {
            for b in bits(x.b & self.some[a]) {
                let i = 64 * a + b;
                sum += floor * f64::from((self.calm[i] & x.c).count_ones());
                for c in bits(self.heavy[i] & x.c) {
                    sum += f64::from(self.weight[64 * i + c]);
                }
            }
        }
        sum
    }
}

/// At most `k` boxes that hold all that must be stopped, or nothing where even the finest boxes cost `bound`.
/// The finest: one for every pair of first indices, made one where two have the same third and the same
/// first or second, which costs nothing. Then the two whose union costs least more are made one until `k`
/// are left, and a block is moved to another box while that makes the sum less, `tries` times over from
/// where the last try ended.
fn solve(
    g: &Grid,
    k: usize,
    floor: f64,
    bound: f64,
    tries: usize,
    nibbles: Option<u8>,
) -> Option<Vec<Bx>> {
    let or = |x: Bx, y: Bx| {
        let u = x.or(y);
        nibbles.map_or(u, |s| Bx {
            a: close(u.a, s),
            b: close(u.b, s),
            c: close(u.c, s),
        })
    };
    let cost = |x: Bx| g.cost(x, floor);
    let mut by: HashMap<(usize, u64), u64> = HashMap::new();
    for a in 0..64 {
        for b in 0..64 {
            let c = g.need[64 * a + b];
            if c != 0 {
                *by.entry((a, c)).or_default() |= 1 << b;
            }
        }
    }
    let mut wide: HashMap<(u64, u64), u64> = HashMap::new();
    for ((a, c), b) in by {
        *wide.entry((b, c)).or_default() |= 1 << a;
    }
    let mut items: Vec<Bx> = wide.into_iter().map(|((b, c), a)| Bx { a, b, c }).collect();
    if nibbles.is_some() {
        // No union is free of itself here, so the finest are the cells, made one where that stops nothing.
        items.clear();
        for i in 0..4096 {
            for c in bits(g.need[i]) {
                items.push(Bx {
                    a: 1 << (i / 64),
                    b: 1 << (i % 64),
                    c: 1 << c,
                });
            }
        }
        let mut i = 0;
        while i < items.len() {
            let mut j = i + 1;
            while j < items.len() {
                let u = or(items[i], items[j]);
                if cost(u) == 0.0 {
                    items[i] = u;
                    items.swap_remove(j);
                    j = i + 1;
                } else {
                    j += 1;
                }
            }
            i += 1;
        }
    }
    items.sort();
    let own: Vec<f64> = items.iter().map(|&x| cost(x)).collect();
    if own.iter().sum::<f64>() >= bound {
        return None;
    }
    let n = items.len();
    let mut group: Vec<Option<(Bx, f64, Vec<usize>)>> =
        (0..n).map(|i| Some((items[i], own[i], vec![i]))).collect();
    let mut more = vec![f64::INFINITY; n * n];
    for i in 0..n {
        for j in i + 1..n {
            more[n * i + j] = cost(or(items[i], items[j])) - own[i] - own[j];
        }
    }
    for _ in k..n {
        let (mut least, mut pair) = (f64::INFINITY, (0, 0));
        for i in (0..n).filter(|&i| group[i].is_some()) {
            for j in (i + 1..n).filter(|&j| group[j].is_some()) {
                if more[n * i + j] < least {
                    (least, pair) = (more[n * i + j], (i, j));
                }
            }
        }
        let (i, j) = pair;
        let (theirs, _, members) = group[j].take().expect("two boxes are left");
        let mine = group[i].as_mut().expect("two boxes are left");
        mine.0 = or(mine.0, theirs);
        mine.1 = cost(mine.0);
        mine.2.extend(members);
        let (merged, paid) = (mine.0, mine.1);
        for o in (0..n).filter(|&o| o != i) {
            if let Some((other, theirs, _)) = &group[o] {
                more[n * o.min(i) + o.max(i)] = cost(or(merged, *other)) - paid - theirs;
            }
        }
    }
    let k = group.iter().flatten().count();
    let mut place = vec![0usize; n];
    for (g, (_, _, members)) in group.iter().flatten().enumerate() {
        for &i in members {
            place[i] = g;
        }
    }
    let union = |place: &[usize], g: usize, but: usize| {
        (0..n).filter(|&i| place[i] == g && i != but).fold(Bx::default(), |x, i| or(x, items[i]))
    };
    // A block to the box where the sum is least, until none moves; what the boxes cost then.
    let descend = |place: &mut [usize]| -> f64 {
        let mut boxes: Vec<Bx> = (0..k).map(|g| union(place, g, usize::MAX)).collect();
        let mut costs: Vec<f64> = boxes.iter().map(|&x| cost(x)).collect();
        for _ in 0..16 {
            let mut moved = false;
            for item in 0..n {
                let from = place[item];
                let rest = union(place, from, item);
                let left = cost(rest);
                let mut best: (f64, Option<(usize, Bx, f64)>) = (-1e-12, None);
                for to in (0..k).filter(|&to| to != from) {
                    let with = or(boxes[to], items[item]);
                    let paid = if with == boxes[to] { costs[to] } else { cost(with) };
                    let change = left + paid - costs[from] - costs[to];
                    if change < best.0 {
                        best = (change, Some((to, with, paid)));
                    }
                }
                if let Some((to, with, paid)) = best.1 {
                    place[item] = to;
                    (boxes[from], costs[from], boxes[to], costs[to]) = (rest, left, with, paid);
                    moved = true;
                }
            }
            if !moved {
                break;
            }
        }
        costs.iter().sum()
    };
    // And again from where it ended with three blocks thrown elsewhere, kept where that ends lower: the
    // merging is greedy, and where it ends hangs on the order it met the blocks in.
    let mut least = descend(&mut place);
    let mut seed = 0x9E37_79B9_7F4A_7C15u64 ^ n as u64;
    let mut random = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed as usize
    };
    for _ in 0..tries {
        let mut thrown = place.clone();
        for _ in 0..3 {
            thrown[random() % n] = random() % k;
        }
        let paid = descend(&mut thrown);
        if paid < least {
            (least, place) = (paid, thrown);
        }
    }
    Some((0..k).map(|g| union(&place, g, usize::MAX)).filter(|x| x.a != 0).collect())
}

/// The three tables of the boxes: for an index, the boxes that have it, a bit each.
fn tables(boxes: &[Bx]) -> [[u16; 64]; 3] {
    let mut t = [[0u16; 64]; 3];
    for (n, x) in boxes.iter().enumerate() {
        for (table, set) in t.iter_mut().zip([x.a, x.b, x.c]) {
            for i in bits(set) {
                table[i] |= 1 << n;
            }
        }
    }
    t
}

/// The cells the boxes stop or their bytes tell, and what the false ones among them cost. A cell that must be stopped and is
/// not would be a wrong answer of the library, and is the end of the search.
fn judge(
    cells: &Cells,
    told: &[bool],
    at: [&[u8]; 3],
    boxes: &[Bx],
    floor: f64,
) -> (Vec<bool>, f64) {
    let t = tables(boxes);
    let hit: Vec<bool> = (0..cells.bytes.len())
        .map(|k| {
            told[k]
                || t[0][usize::from(at[0][k])]
                    & t[1][usize::from(at[1][k])]
                    & t[2][usize::from(at[2][k])]
                    != 0
        })
        .collect();
    let mut cost = 0.0;
    for k in 0..hit.len() {
        assert!(
            hit[k] || !cells.stop[k],
            "a code point the rules look at is let through: {:02X?}",
            cells.bytes[k]
        );
        if hit[k] && !cells.stop[k] {
            cost += f64::from(cells.weight[k]) + if cells.floor[k] { floor } else { 0.0 };
        }
    }
    (hit, cost)
}

/// The runs of cells that must be stopped, each of one lead and with no other cell between its own as the
/// bytes count: what a compare of the lead and a compare of the bytes after it against two bounds tell,
/// and stop nothing else.
fn runs(cells: &Cells) -> Vec<Vec<usize>> {
    let mut order: Vec<usize> = (0..cells.bytes.len()).collect();
    order.sort_by_key(|&k| cells.bytes[k]);
    let mut runs: Vec<Vec<usize>> = Vec::new();
    let mut open = false;
    for (n, &k) in order.iter().enumerate() {
        let same = n > 0 && cells.bytes[order[n - 1]][0] == cells.bytes[k][0];
        if !cells.stop[k] {
            open = false;
        } else if open && same {
            runs.last_mut().expect("a run is open").push(k);
        } else {
            runs.push(vec![k]);
            open = true;
        }
    }
    runs
}

/// The least arc of the 64 places, around the end and on from the start if need be, that has all of `set`:
/// the interval the filter of today keeps of a key, which leaves out the widest gap.
fn arc(set: u64) -> u64 {
    if set == 0 {
        return 0;
    }
    let at: Vec<u32> = bits(set).map(|x| x as u32).collect();
    let gap = |i: usize| (at[(i + 1) % at.len()] + 64 - at[i]) % 64;
    let widest = (0..at.len()).max_by_key(|&i| gap(i)).expect("a place");
    let (first, span) = (at[(widest + 1) % at.len()], (64 - gap(widest)) % 64);
    (0..=span).fold(0, |m, d| m | 1 << ((first + d) % 64))
}

/// The filter of today with runs told by their bytes, the runs looked for: a key keeps one interval of the
/// last byte, and a run of its code points at an end of the interval is taken out and told by a compare,
/// where that lets the interval shrink off code points the texts have. One run a round, the one that
/// takes most false stops away.
fn intervals(cells: &Cells, texts: &[Text], base: &[[f64; 2]], now: &[bool], rounds: usize, floor: f64) {
    struct Key {
        stops: u64,
        told: u64,
        cost: [f64; 64],
        cell: [u32; 64],
    }
    let mut keys: HashMap<(u8, u8), Key> = HashMap::new();
    for (k, b) in cells.bytes.iter().enumerate() {
        let key = keys.entry((b[0], if b[0] < 0xE0 { 0 } else { b[1] })).or_insert(Key {
            stops: 0,
            told: 0,
            cost: [0.0; 64],
            cell: [u32::MAX; 64],
        });
        let x = usize::from(b[2] & 63);
        key.cell[x] = k as u32;
        if cells.stop[k] {
            key.stops |= 1 << x;
            // What the library tells by its bytes already.
            if zwj::filter::told(b[0], b[1]) {
                key.told |= 1 << x;
            }
        } else {
            key.cost[x] = f64::from(cells.weight[k]) + if cells.floor[k] { floor } else { 0.0 };
        }
    }
    let paid = |key: &Key, told: u64| bits(arc(key.stops & !told)).map(|x| key.cost[x]).sum::<f64>();
    let hit = |keys: &HashMap<(u8, u8), Key>| {
        let mut hit = vec![false; cells.bytes.len()];
        for key in keys.values() {
            for x in bits(arc(key.stops & !key.told) | key.told) {
                if key.cell[x] != u32::MAX {
                    hit[key.cell[x] as usize] = true;
                }
            }
        }
        hit
    };
    // The intervals as read here are the filter's own, or what follows says nothing of it.
    assert!(hit(&keys) == now, "the intervals of today are not the arcs");
    let total = |keys: &HashMap<(u8, u8), Key>| keys.values().map(|k| paid(k, k.told)).sum::<f64>();
    println!("The intervals of today cost {:.5}.\n", total(&keys));
    println!("| told by its bytes | code points | cost then | texts a point better of 64 | worse |\n|---|---|---|---|---|");
    for _ in 0..rounds {
        let mut best: (f64, (u8, u8), u64) = (1e-12, (0, 0), 0);
        for (&name, key) in &keys {
            let left = key.stops & !key.told;
            let inside = arc(left);
            if left == 0 || inside == !0 {
                continue;
            }
            // The run at each end of the arc: from the place after the gap up, and from the place before it down.
            let first = (0..64).find(|&x| inside >> x & 1 == 1 && inside >> ((x + 63) % 64) & 1 == 0).expect("an arc has an end");
            let last = (0..64).find(|&x| inside >> x & 1 == 1 && inside >> ((x + 1) % 64) & 1 == 0).expect("an arc has an end");
            for (from, step) in [(first, 1), (last, 63)] {
                let (mut run, mut x) = (0u64, from);
                while left >> x & 1 == 1 && run >> x & 1 == 0 {
                    run |= 1 << x;
                    x = (x + step) % 64;
                }
                let gain = paid(key, key.told) - paid(key, key.told | run);
                // Of two runs that take as much away, the one of fewer code points: the compare tells it as well.
                let same = (gain - best.0).abs() < 1e-12 && run.count_ones() < best.2.count_ones();
                if gain > best.0 + 1e-12 || same {
                    best = (gain, name, run);
                }
            }
        }
        let (_, name, run) = best;
        if run == 0 {
            break;
        }
        let key = keys.get_mut(&name).expect("the key was found");
        key.told |= run;
        let ends: Vec<[u8; 3]> = bits(run).map(|x| cells.bytes[key.cell[x] as usize]).collect();
        let point = |b: [u8; 3]| {
            let (l, n, t) = (u32::from(b[0]), u32::from(b[1] & 63), u32::from(b[2] & 63));
            match b[0] {
                ..0xE0 => format!("U+{:04X}", (l & 31) << 6 | t),
                0xE0..0xF0 => format!("U+{:04X}", (l & 15) << 12 | n << 6 | t),
                _ => format!("U+{:04X}..", (l & 7) << 18 | n << 12 | t << 6),
            }
        };
        let now_hit = hit(&keys);
        let moved = |sign: f64| {
            texts.iter().zip(base).filter(|(t, b)| sign * 100.0 * (t.through(&now_hit, 64) - b[1]) >= 1.0).count()
        };
        println!(
            "| {:02X} {:02X} {:02X} to {:02X} {:02X} {:02X} | {} to {}, {} | {:.5} | {} | {} |",
            ends[0][0], ends[0][1], ends[0][2],
            ends[ends.len() - 1][0], ends[ends.len() - 1][1], ends[ends.len() - 1][2],
            point(ends[0]), point(ends[ends.len() - 1]), ends.len(),
            total(&keys), moved(1.0), moved(-1.0)
        );
    }
    let hit = hit(&keys);
    println!("\n| text | false stops in 1000, today | then | through of 64, today | then |\n|---|---|---|---|---|");
    for (t, b) in texts.iter().zip(base) {
        let then = t.through(&hit, 64);
        if (then - b[1]).abs() >= 0.001 {
            println!(
                "| {} | {:.2} | {:.2} | {:.1} % | {:.1} % |",
                t.name, t.falses(now, &cells.stop), t.falses(&hit, &cells.stop), 100.0 * b[1], 100.0 * then
            );
        }
    }
}

/// What was found: the indices, as places in the family, and the boxes.
#[derive(Clone)]
struct Found {
    index: [usize; 3],
    boxes: Vec<Bx>,
    cost: f64,
}

struct Options {
    boxes: usize,
    all: bool,
    floor: f64,
    tolerance: f64,
    threads: usize,
    tries: usize,
    told: usize,
    intervals: usize,
    nibbles: Option<u8>,
    files: Vec<String>,
}

fn options() -> Options {
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let mut o = Options {
        boxes: 8,
        all: false,
        floor: 1e-8,
        tolerance: 0.1,
        threads,
        tries: 16,
        told: 0,
        intervals: 0,
        nibbles: None,
        files: Vec::new(),
    };
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut value = |what: &str| {
            args.next()
                .unwrap_or_else(|| panic!("{what} wants a value"))
        };
        match a.as_str() {
            "--boxes" => o.boxes = value("--boxes").parse().expect("--boxes: a number"),
            "--floor" => o.floor = value("--floor").parse().expect("--floor: a number"),
            "--tolerance" => {
                o.tolerance = value("--tolerance")
                    .parse()
                    .expect("--tolerance: points of a percent")
            }
            "--threads" => o.threads = value("--threads").parse().expect("--threads: a number"),
            "--tries" => o.tries = value("--tries").parse().expect("--tries: a number"),
            "--intervals" => {
                o.intervals = value("--intervals").parse().expect("--intervals: a number")
            }
            "--told" => o.told = value("--told").parse().expect("--told: a number"),
            "--nibbles" => {
                o.nibbles = Some(value("--nibbles").parse().expect("--nibbles: a shift"))
            }
            "--all" => o.all = true,
            _ => o.files.push(a),
        }
    }
    assert!(
        (1..=16).contains(&o.boxes),
        "a table has sixteen bits a byte pair at most"
    );
    assert!(!o.files.is_empty(), "the texts to weigh by: corpus/*.txt");
    o
}

fn main() {
    let o = options();
    let p = props();
    let mut cells = Cells::new(&p);
    let texts: Vec<Text> = o
        .files
        .iter()
        .map(|f| {
            let text = std::fs::read_to_string(f).unwrap_or_else(|e| panic!("{f}: {e}"));
            let chars = text.chars().count();
            let at: Vec<(u32, u32)> = text
                .char_indices()
                .filter(|(_, c)| !c.is_ascii())
                .map(|(i, c)| {
                    let k = cells.of(c);
                    if !cells.stop[k] {
                        cells.weight[k] += 1.0 / chars as f32;
                    }
                    (i as u32, k as u32)
                })
                .collect();
            Text {
                name: std::path::Path::new(f)
                    .file_stem()
                    .map_or_else(|| f.clone(), |s| s.to_string_lossy().into_owned()),
                len: text.len(),
                chars,
                at,
            }
        })
        .collect();
    let cells = cells;
    // The filter of today, which every answer is held against. It stops all it must, or it was read wrong here.
    let now: Vec<bool> = cells.bytes.iter().map(|&b| today(b)).collect();
    for k in 0..now.len() {
        assert!(
            now[k] || !cells.stop[k],
            "the filter of today lets {:02X?} through",
            cells.bytes[k]
        );
    }
    let base: Vec<[f64; 2]> = texts
        .iter()
        .map(|t| [t.through(&now, 16), t.through(&now, 64)])
        .collect();
    let passes = |hit: &[bool]| {
        texts.iter().zip(&base).all(|(t, b)| {
            [16, 64]
                .iter()
                .zip(b)
                .all(|(&n, &was)| 100.0 * (was - t.through(hit, n)) <= o.tolerance)
        })
    };

    if o.intervals > 0 {
        intervals(&cells, &texts, &base, &now, o.intervals, o.floor);
        return;
    }

    let fam = family(&cells);
    let plain = |of: u8| {
        fam.iter()
            .position(|(x, _)| *x == Index { of, with: None })
            .expect("the plain indices are of the family")
    };
    let mut tried: Vec<[usize; 3]> = Vec::new();
    for i in 0..fam.len() {
        for j in i + 1..fam.len() {
            if o.all {
                for l in j + 1..fam.len() {
                    tried.push([i, j, l]);
                }
            } else if i != plain(2) && j != plain(2) {
                tried.push([i, j, plain(2)]);
            }
        }
    }
    if o.nibbles.is_some() && !o.all {
        tried.clear();
    }
    eprintln!(
        "{} cells, {} that must be stopped; {} indices, {} ways to try, {} boxes, {} threads",
        cells.bytes.len(),
        cells.stop.iter().filter(|&&s| s).count(),
        fam.len(),
        tried.len(),
        o.boxes,
        o.threads
    );

    let at = |index: [usize; 3]| index.map(|i| fam[i].1.as_slice());
    // What is told by its bytes and not by the boxes: of all the runs the one without which the boxes of the
    // bytes as they are cost least, and again with that one gone, as many times as was asked.
    let bare = [plain(0), plain(1), plain(2)];
    let runs = runs(&cells);
    let mut told = vec![false; cells.bytes.len()];
    for _ in 0..o.told {
        let (least, next) = (Mutex::new((f64::INFINITY, usize::MAX)), AtomicUsize::new(0));
        std::thread::scope(|s| {
            for _ in 0..o.threads {
                s.spawn(|| {
                    let (mut grid, mut mine) = (Grid::new(), told.clone());
                    loop {
                        let n = next.fetch_add(1, Ordering::Relaxed);
                        let Some(run) = runs.get(n) else { break };
                        if told[run[0]] {
                            continue;
                        }
                        run.iter().for_each(|&k| mine[k] = true);
                        grid.fill(&cells, &mine, at(bare));
                        let boxes = solve(&grid, o.boxes, o.floor, f64::INFINITY, 0, o.nibbles)
                            .expect("no bound, so an answer");
                        let cost = judge(&cells, &mine, at(bare), &boxes, o.floor).1;
                        run.iter().for_each(|&k| mine[k] = false);
                        let mut least = least.lock().expect("no thread panics with the lock");
                        if (cost, n) < *least {
                            *least = (cost, n);
                        }
                    }
                });
            }
        });
        let (cost, n) = least.into_inner().expect("the threads are done");
        let Some(run) = runs.get(n) else { break };
        run.iter().for_each(|&k| told[k] = true);
        let (first, last) = (cells.bytes[run[0]], cells.bytes[run[run.len() - 1]]);
        println!(
            "Told by its bytes: {:02X} {:02X} {:02X} to {:02X} {:02X} {:02X}, {} cells; the boxes of the bytes as they are then cost {cost:.5}",
            first[0], first[1], first[2], last[0], last[1], last[2], run.len()
        );
    }
    let told = told;

    let report = |title: &str, found: &Found| {
        let (hit, cost) = judge(&cells, &told, at(found.index), &found.boxes, o.floor);
        println!(
            "\n{title}: `{}`, `{}`, `{}`; {} boxes, cost {cost:.5}, {}\n",
            fam[found.index[0]].0,
            fam[found.index[1]].0,
            fam[found.index[2]].0,
            found.boxes.len(),
            if passes(&hit) {
                "as good as today everywhere"
            } else {
                "worse than today somewhere"
            }
        );
        println!("| text | false stops in 1000, today | boxes | through of 16, today | boxes | through of 64, today | boxes |\n|---|---|---|---|---|---|---|");
        for (t, b) in texts.iter().zip(&base) {
            println!(
                "| {} | {:.2} | {:.2} | {:.1} % | {:.1} % | {:.1} % | {:.1} % |",
                t.name,
                t.falses(&now, &cells.stop),
                t.falses(&hit, &cells.stop),
                100.0 * b[0],
                100.0 * t.through(&hit, 16),
                100.0 * b[1],
                100.0 * t.through(&hit, 64)
            );
        }
        let t = tables(&found.boxes);
        if let Some(s) = o.nibbles {
            // The tables of sixteen, two an index: the boxes that have the nibble in some index of theirs.
            for (name, set) in ["first", "second", "third"]
                .iter()
                .zip([|x: &Bx| x.a, |x: &Bx| x.b, |x: &Bx| x.c])
            {
                for (part, of) in [("high", s), ("low", 0)] {
                    let mut table = [0u16; 16];
                    for (n, x) in found.boxes.iter().enumerate() {
                        for v in bits(set(x)) {
                            table[(v >> of) & 15] |= 1 << n;
                        }
                    }
                    println!("\n{name}, {part}: {table:04x?}");
                }
            }
            return;
        }
        let width = if found.boxes.len() > 8 { 4 } else { 2 };
        for (name, table) in ["first", "second", "third"].iter().zip(&t) {
            println!(
                "\n{name}: {}",
                table
                    .iter()
                    .map(|x| format!("{x:0width$x}"))
                    .collect::<Vec<_>>()
                    .join(" ")
            );
        }
    };

    // The bytes as they are, to hold the rest against.
    let mut grid = Grid::new();
    grid.fill(&cells, &told, at(bare));
    let boxes = solve(&grid, o.boxes, o.floor, f64::INFINITY, o.tries, o.nibbles).expect("no bound, so an answer");
    let cost = judge(&cells, &told, at(bare), &boxes, o.floor).1;
    report(
        "The bytes as they are",
        &Found {
            index: bare,
            boxes,
            cost,
        },
    );

    // The best that passes and the best of all, which is shown where nothing passes; and the cost to beat, which
    // lets a way be dropped before its boxes are made.
    let (good, any): (Mutex<Option<Found>>, Mutex<Option<Found>>) =
        (Mutex::new(None), Mutex::new(None));
    let (next, beat) = (AtomicUsize::new(0), AtomicU64::new(f64::INFINITY.to_bits()));
    let better = |slot: &Mutex<Option<Found>>, found: &Found| {
        let mut slot = slot.lock().expect("no thread panics with the lock");
        let is = slot.as_ref().is_none_or(|old| found.cost < old.cost);
        if is {
            *slot = Some(found.clone());
        }
        is
    };
    std::thread::scope(|s| {
        for _ in 0..o.threads {
            s.spawn(|| {
                let mut grid = Grid::new();
                loop {
                    let n = next.fetch_add(1, Ordering::Relaxed);
                    let Some(&index) = tried.get(n) else { break };
                    grid.fill(&cells, &told, at(index));
                    let Some(boxes) = solve(
                        &grid,
                        o.boxes,
                        o.floor,
                        f64::from_bits(beat.load(Ordering::Relaxed)),
                        o.tries,
                        o.nibbles,
                    ) else {
                        continue;
                    };
                    let (hit, cost) = judge(&cells, &told, at(index), &boxes, o.floor);
                    let found = Found { index, boxes, cost };
                    better(&any, &found);
                    if cost < f64::from_bits(beat.load(Ordering::Relaxed))
                        && passes(&hit)
                        && better(&good, &found)
                    {
                        beat.fetch_min(cost.to_bits(), Ordering::Relaxed);
                        eprintln!(
                            "  {cost:.5}: {}, {}, {}",
                            fam[index[0]].0, fam[index[1]].0, fam[index[2]].0
                        );
                    }
                }
            });
        }
        loop {
            std::thread::sleep(std::time::Duration::from_secs(10));
            let done = next.load(Ordering::Relaxed).min(tried.len());
            eprintln!("{done} of {} tried", tried.len());
            if done == tried.len() {
                break;
            }
        }
    });
    let (good, any) = (
        good.into_inner().expect("the threads are done"),
        any.into_inner().expect("the threads are done"),
    );
    match (&good, &any) {
        (Some(found), _) => report("The best that is as good as today", found),
        (None, Some(found)) => report("Nothing as good as today; the least cost", found),
        (None, None) => {}
    }
}
