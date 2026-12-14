//! The line breaking rules of UAX #14 as they are written, and the tables `wraps` reads them from.
//!
//! [`breaks`] is the rules, looking back and ahead as far as each wants: the reference, held to
//! LineBreakTest.txt by the tests. [`table_bytes`] makes of them a machine that reads from the left. What
//! it has to keep of what it has read is the last thing that is no mark and no space, whether spaces came
//! after it, whether the very last was a ZWJ, and a bit or two of what stood before; the states that can be
//! reached are found, those nothing after them tells apart are put together, and the table of a state and
//! the kind of the next code point is asked of the rules, cell by cell. The tables of the kernel are made
//! of that table. Reads the files `fetch-ucd.sh` puts in `ucd/`.
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};

use crate::wraps::{CAP, DEEP, DIGIT, HARD, LINK, MARK, RARE, SPACE, WITHIN, YET};

pub const NAMES: [&str; 44] = ["AL", "BA", "BB", "B2", "BK", "CB", "CL", "CP", "CR", "EX", "GL", "HH", "HL", "HY", "ID", "IN", "IS", "LF", "NL", "NS", "NU", "OP", "PO", "PR", "QU", "SP", "SY", "WJ", "ZW", "ZWJ", "CM", "RI", "EB", "EM", "JL", "JV", "JT", "H2", "H3", "AK", "AP", "AS", "VF", "VI"];
const AL: u8 = 0; const BA: u8 = 1; const BB: u8 = 2; const B2: u8 = 3; const BK: u8 = 4; const CB: u8 = 5; const CL: u8 = 6; const CP: u8 = 7; const CR: u8 = 8; const EX: u8 = 9;
const GL: u8 = 10; const HH: u8 = 11; const HL: u8 = 12; const HY: u8 = 13; const ID: u8 = 14; const IN: u8 = 15; const IS: u8 = 16; const LF: u8 = 17; const NL: u8 = 18; const NS: u8 = 19;
const NU: u8 = 20; const OP: u8 = 21; const PO: u8 = 22; const PR: u8 = 23; const QU: u8 = 24; const SP: u8 = 25; const SY: u8 = 26; const WJ: u8 = 27; const ZW: u8 = 28; const ZWJ: u8 = 29;
const CM: u8 = 30; const RI: u8 = 31; const EB: u8 = 32; const EM: u8 = 33; const JL: u8 = 34; const JV: u8 = 35; const JT: u8 = 36; const H2: u8 = 37; const H3: u8 = 38; const AK: u8 = 39;
const AP: u8 = 40; const AS: u8 = 41; const VF: u8 = 42; const VI: u8 = 43;
const SOT: u8 = 255;

/// What the rules of the lines ask of a code point: its class, whether it is East Asian (wide, full or half width),
/// for a quotation mark whether it is an initial (1) or a final (2) one, whether it is the dotted circle,
/// and whether it is a pictograph not yet assigned.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub struct Sym { pub c: u8, pub ea: bool, pub q: u8, pub dot: bool, pub xp: bool }

pub fn name(s: Sym) -> String {
    let mut n = if s.c == SOT { "sot".to_string() } else { NAMES[s.c as usize].to_string() };
    if s.ea { n += "+ea"; }
    if s.q == 1 { n += "+Pi"; }
    if s.q == 2 { n += "+Pf"; }
    if s.dot { n += "+dot"; }
    if s.xp { n += "+xp"; }
    n
}

fn ranges(file: &str, mut each: impl FnMut(u32, u32, &str)) {
    let text = std::fs::read_to_string(file).unwrap();
    let parse = |line: &str, each: &mut dyn FnMut(u32, u32, &str)| {
        let mut f = line.split(';');
        let (Some(r), Some(v)) = (f.next(), f.next()) else { return };
        let (r, v) = (r.trim(), v.split('#').next().unwrap().trim());
        let (a, b) = r.split_once("..").unwrap_or((r, r));
        let (Ok(a), Ok(b)) = (u32::from_str_radix(a, 16), u32::from_str_radix(b, 16)) else { return };
        each(a, b, v);
    };
    for line in text.lines() { if let Some(rest) = line.strip_prefix("# @missing:") { parse(rest, &mut each); } }
    for line in text.lines() { if !line.starts_with('#') { parse(line, &mut each); } }
}

pub fn syms() -> Vec<Sym> {
    let dir = "ucd";
    let n = 0x110000;
    let (mut lb, mut gc, mut ea, mut xp) = (vec![String::new(); n], vec![String::new(); n], vec![false; n], vec![false; n]);
    ranges(&format!("{dir}/LineBreak.txt"), |a, b, v| for c in a..=b { lb[c as usize] = v.to_string(); });
    ranges(&format!("{dir}/DerivedGeneralCategory.txt"), |a, b, v| for c in a..=b { gc[c as usize] = v.to_string(); });
    ranges(&format!("{dir}/EastAsianWidth.txt"), |a, b, v| for c in a..=b { ea[c as usize] = matches!(v, "W" | "F" | "H" | "Wide" | "Fullwidth" | "Halfwidth"); });
    ranges(&format!("{dir}/emoji-data.txt"), |a, b, v| if v == "Extended_Pictographic" { for c in a..=b { xp[c as usize] = true; } });
    (0..n).map(|c| {
        let g = gc[c].as_str();
        let class = match lb[c].as_str() {
            "AI" | "SG" | "XX" | "Unknown" | "" => "AL",
            "SA" => if g == "Mn" || g == "Mc" { "CM" } else { "AL" },
            "CJ" => "NS",
            "Ideographic" => "ID",
            "Prefix_Numeric" => "PR",
            other => other,
        };
        let k = NAMES.iter().position(|&x| x == class).unwrap_or_else(|| panic!("class {class} at {c:X}")) as u8;
        Sym { c: k, ea: ea[c], q: if k == QU { match g { "Pi" => 1, "Pf" => 2, _ => 0 } } else { 0 }, dot: c == 0x25CC, xp: xp[c] && (g == "Cn" || g.is_empty()) && k != EM && k != EB }
    }).collect()
}

fn is(x: u8, set: &[u8]) -> bool { set.contains(&x) }

/// Where a line may break: for every place but the first, 0 for no and 1 for yes.
pub fn breaks(s: &[Sym]) -> Vec<u8> {
    let n = s.len();
    let mut out = vec![0u8; n];
    // LB9, LB10: a mark goes with what is before it, and where nothing can carry it, it is a letter.
    let mut e: Vec<Sym> = Vec::with_capacity(n);
    let mut at: Vec<usize> = Vec::with_capacity(n);
    for (i, &x) in s.iter().enumerate() {
        if is(x.c, &[CM, ZWJ]) {
            if let Some(b) = e.last() { if !is(b.c, &[BK, CR, LF, NL, SP, ZW]) { continue; } }
            e.push(Sym { c: AL, ea: x.ea, q: 0, dot: false, xp: false });
        } else { e.push(x); }
        at.push(i);
    }
    let m = e.len();
    let akish = |x: Sym| is(x.c, &[AK, AS]) || x.dot;
    let alpha = |x: Sym| is(x.c, &[AL, HL]);
    for k in 1..m {
        let (a, b) = (e[k - 1], e[k]);
        let after = |d: usize| if k + d < m { Some(e[k + d]) } else { None };
        // What stands before the spaces before this place.
        let mut j = k - 1;
        while j > 0 && e[j].c == SP { j -= 1; }
        let base = e[j];
        // Whether the place `i` ends a number so far: NU (SY | IS)*.
        let number = |mut i: usize| { while i > 0 && is(e[i].c, &[SY, IS]) { i -= 1; } e[i].c == NU };
        let hangul = [JL, JV, JT, H2, H3];
        let ris = (0..k).rev().take_while(|&i| e[i].c == RI).count();
        let yes = 'rules: {
            if a.c == BK { break 'rules true; }
            if a.c == CR && b.c == LF { break 'rules false; }
            if is(a.c, &[CR, LF, NL]) { break 'rules true; }
            if is(b.c, &[BK, CR, LF, NL]) { break 'rules false; }
            if is(b.c, &[SP, ZW]) { break 'rules false; }
            if base.c == ZW { break 'rules true; }
            if s[at[k] - 1].c == ZWJ { break 'rules false; }
            if b.c == WJ || a.c == WJ { break 'rules false; }
            if a.c == GL { break 'rules false; }
            if b.c == GL && !is(a.c, &[SP, HY, HH]) { break 'rules false; }
            if is(b.c, &[CL, CP, EX, SY]) { break 'rules false; }
            if base.c == OP { break 'rules false; }
            if base.c == QU && base.q == 1 && (j == 0 || is(e[j - 1].c, &[BK, CR, LF, NL, OP, QU, GL, SP, ZW])) { break 'rules false; }
            if b.c == QU && b.q == 2 && after(1).is_none_or(|x| is(x.c, &[SP, GL, WJ, CL, QU, CP, EX, IS, SY, BK, CR, LF, NL, ZW])) { break 'rules false; }
            if a.c == SP && b.c == IS && after(1).is_some_and(|x| x.c == NU) { break 'rules true; }
            if b.c == IS { break 'rules false; }
            if is(base.c, &[CL, CP]) && b.c == NS { break 'rules false; }
            if base.c == B2 && b.c == B2 { break 'rules false; }
            if a.c == SP { break 'rules true; }
            if b.c == QU && b.q != 1 { break 'rules false; }
            if a.c == QU && a.q != 2 { break 'rules false; }
            if !a.ea && b.c == QU { break 'rules false; }
            if b.c == QU && after(1).is_none_or(|x| !x.ea) { break 'rules false; }
            if a.c == QU && !b.ea { break 'rules false; }
            if a.c == QU && (k == 1 || !e[k - 2].ea) { break 'rules false; }
            if b.c == CB || a.c == CB { break 'rules true; }
            if is(a.c, &[HY, HH]) && alpha(b) && (k == 1 || is(e[k - 2].c, &[BK, CR, LF, NL, SP, ZW, CB, GL])) { break 'rules false; }
            if is(b.c, &[BA, HH, HY, NS]) || a.c == BB { break 'rules false; }
            if k >= 2 && e[k - 2].c == HL && is(a.c, &[HY, HH]) && b.c != HL { break 'rules false; }
            if a.c == SY && b.c == HL { break 'rules false; }
            if b.c == IN { break 'rules false; }
            if (alpha(a) && b.c == NU) || (a.c == NU && alpha(b)) { break 'rules false; }
            if (a.c == PR && is(b.c, &[ID, EB, EM])) || (is(a.c, &[ID, EB, EM]) && b.c == PO) { break 'rules false; }
            if (is(a.c, &[PR, PO]) && alpha(b)) || (alpha(a) && is(b.c, &[PR, PO])) { break 'rules false; }
            if is(a.c, &[CL, CP]) && k >= 2 && number(k - 2) && is(b.c, &[PO, PR]) { break 'rules false; }
            if number(k - 1) && is(b.c, &[PO, PR]) { break 'rules false; }
            if is(a.c, &[PO, PR]) && b.c == OP && after(1).is_some_and(|x| x.c == NU) { break 'rules false; }
            if is(a.c, &[PO, PR]) && b.c == OP && after(1).is_some_and(|x| x.c == IS) && after(2).is_some_and(|x| x.c == NU) { break 'rules false; }
            if is(a.c, &[PO, PR, HY, IS]) && b.c == NU { break 'rules false; }
            if number(k - 1) && b.c == NU { break 'rules false; }
            if a.c == JL && is(b.c, &[JL, JV, H2, H3]) { break 'rules false; }
            if is(a.c, &[JV, H2]) && is(b.c, &[JV, JT]) { break 'rules false; }
            if is(a.c, &[JT, H3]) && b.c == JT { break 'rules false; }
            if (is(a.c, &hangul) && b.c == PO) || (a.c == PR && is(b.c, &hangul)) { break 'rules false; }
            if alpha(a) && alpha(b) { break 'rules false; }
            if a.c == AP && akish(b) { break 'rules false; }
            if akish(a) && is(b.c, &[VF, VI]) { break 'rules false; }
            if k >= 2 && akish(e[k - 2]) && a.c == VI && (b.c == AK || b.dot) { break 'rules false; }
            if akish(a) && akish(b) && after(1).is_some_and(|x| x.c == VF) { break 'rules false; }
            if a.c == IS && alpha(b) { break 'rules false; }
            if (alpha(a) || a.c == NU) && b.c == OP && !b.ea { break 'rules false; }
            if a.c == CP && !a.ea && (alpha(b) || b.c == NU) { break 'rules false; }
            if a.c == RI && b.c == RI && ris % 2 == 1 { break 'rules false; }
            if a.c == EB && b.c == EM { break 'rules false; }
            if a.xp && b.c == EM { break 'rules false; }
            true
        };
        out[at[k]] = yes as u8;
    }
    out
}

/// What a machine keeps of what it has read: the last thing that is no mark and no space, whether spaces
/// came after it, whether the very last was a ZWJ, and a little of what stood before that last thing.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
struct State { p: Sym, sp: bool, zwj: bool, f: u8 }

const START: State = State { p: Sym { c: SOT, ea: false, q: 0, dot: false, xp: false }, sp: false, zwj: false, f: 0 };

fn next(st: State, mut x: Sym) -> State {
    let mut zwj = false;
    if is(x.c, &[CM, ZWJ]) {
        if st.p.c != SOT && !st.sp && !is(st.p.c, &[BK, CR, LF, NL, ZW]) { return State { zwj: x.c == ZWJ, ..st }; }
        zwj = x.c == ZWJ;
        x = Sym { c: AL, ea: x.ea, q: 0, dot: false, xp: false };
    }
    if x.c == SP { return State { sp: true, zwj: false, ..st }; }
    let before = if st.sp { SP } else { st.p.c };
    let before_ea = !st.sp && st.p.c != SOT && st.p.ea;
    let akish = !st.sp && (is(st.p.c, &[AK, AS]) || st.p.dot);
    let number = !st.sp && (st.p.c == NU || (is(st.p.c, &[SY, IS]) && st.f & 1 == 1));
    let f = match x.c {
        QU => is(before, &[SOT, BK, CR, LF, NL, OP, QU, GL, SP, ZW]) as u8 | (!before_ea as u8) << 1,
        HY | HH => is(before, &[SOT, BK, CR, LF, NL, SP, ZW, CB, GL]) as u8 | ((before == HL) as u8) << 1,
        VI => akish as u8,
        SY | IS | CL | CP => number as u8,
        RI => !(before == RI && st.f & 1 == 1) as u8,
        _ => 0,
    };
    State { p: x, sp: false, zwj, f }
}

/// The kind of every code point, a kind its place in the sorted list of what a code point can be to the
/// rules, and the list.
pub fn kinds(syms: &[Sym]) -> (Vec<u8>, Vec<Sym>) {
    let mut letters: Vec<Sym> = syms.iter().enumerate().filter(|&(c, _)| !(0xD800..0xE000).contains(&c)).map(|(_, &s)| s).collect();
    letters.sort_unstable();
    letters.dedup();
    (syms.iter().map(|s| letters.binary_search(s).unwrap() as u8).collect(), letters)
}

/// The table of the machine as the plain loop reads it.
struct Plain {
    index: Vec<u16>,
    rows: Vec<u8>,
    /// By state and kind: the next state, bit 8 a break before the code point, bit 9 that what follows
    /// has to be asked, and from bit 10 which asking it is.
    trans: Vec<u16>,
    /// By asking and the two code points after that are no marks: whether a line may break. 63 is the end.
    look: Vec<u8>,
    /// By kind: 1 a mark, 2 what no mark holds on to, and the kind a mark is where it holds on to nothing.
    flags: [u8; 64],
    alone: [u8; 64],
    start: u8,
}

/// The machine: its states, and the table of a state and a kind.
fn plain(syms: &[Sym]) -> (Plain, Vec<String>) {
    let (kind, letters) = kinds(syms);
    // The states that can be reached, each with the shortest text that leaves it.
    let mut witness: BTreeMap<State, Vec<Sym>> = BTreeMap::new();
    let mut queue = VecDeque::from([START]);
    witness.insert(START, Vec::new());
    while let Some(st) = queue.pop_front() {
        for &x in &letters {
            let to = next(st, x);
            if !witness.contains_key(&to) { let mut w = witness[&st].clone(); w.push(x); witness.insert(to, w); queue.push_back(to); }
        }
    }
    let states: Vec<State> = witness.keys().copied().collect();
    let index: HashMap<State, usize> = states.iter().enumerate().map(|(i, &s)| (s, i)).collect();
    // States that nothing after them tells apart are one. First by where the breaks fall in up to three
    // code points after the state, then by where each kind leads, until nothing more comes apart.
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(8);
    let sig: Vec<u64> = std::thread::scope(|s| {
        let hands: Vec<_> = states.chunks(states.len().div_ceil(threads)).map(|part| { let (letters, witness) = (&letters, &witness); s.spawn(move || part.iter().map(|st| {
            let mut text = witness[st].clone();
            let k = text.len();
            let mut h = 0xCBF2_9CE4_8422_2325u64;
            let mut add = |text: &[Sym]| { let b = breaks(text); for &x in &b[k.max(1)..] { h = (h ^ x as u64).wrapping_mul(0x100_0000_01B3); } h = (h ^ 7).wrapping_mul(0x100_0000_01B3); };
            for &a in letters { text.push(a); add(&text); for &b in letters { text.push(b); add(&text); for &c in letters { text.push(c); add(&text); text.pop(); } text.pop(); } text.pop(); }
            h
        }).collect::<Vec<u64>>()) }).collect();
        hands.into_iter().flat_map(|h| h.join().unwrap()).collect()
    });
    let to: Vec<Vec<usize>> = states.iter().map(|&st| letters.iter().map(|&x| index[&next(st, x)]).collect()).collect();
    let mut class: Vec<usize> = { let mut ids: HashMap<u64, usize> = HashMap::new(); sig.iter().map(|&h| { let n = ids.len(); *ids.entry(h).or_insert(n) }).collect() };
    loop {
        let mut ids: HashMap<(usize, Vec<usize>), usize> = HashMap::new();
        let new: Vec<usize> = (0..states.len()).map(|i| { let key = (class[i], to[i].iter().map(|&j| class[j]).collect()); let n = ids.len(); *ids.entry(key).or_insert(n) }).collect();
        let same = ids.len() == class.iter().collect::<HashSet<_>>().len();
        class = new;
        if same { break; }
    }
    let count = class.iter().max().unwrap() + 1;
    let mut first: Vec<Option<usize>> = vec![None; count];
    for (i, &c) in class.iter().enumerate() { if first[c].is_none() { first[c] = Some(i); } }
    // The table of pairs: what was read, as its state, against the next code point. A cell is 0 where no
    // line breaks whatever follows, 1 where one does whatever follows, and 2 where what follows says.
    let reps: Vec<Vec<Sym>> = (0..count).map(|c| witness[&states[first[c].unwrap()]].clone()).collect();
    let cells: Vec<Vec<u8>> = std::thread::scope(|s| {
        let hands: Vec<_> = reps.chunks(reps.len().div_ceil(threads)).map(|part| { let letters = &letters; s.spawn(move || part.iter().map(|rep| {
            letters.iter().map(|&b| {
                if rep.is_empty() { return 0u8; }
                let mut text = rep.clone();
                let k = text.len();
                text.push(b);
                let (mut any, mut all) = (0u8, 1u8);
                let mut see = |text: &[Sym]| { let y = breaks(text)[k]; any |= y; all &= y; };
                see(&text);
                for &x in letters { text.push(x); see(&text); for &y in letters { text.push(y); see(&text); text.pop(); } text.pop(); }
                if any == all { any } else { 2 }
            }).collect::<Vec<u8>>()
        }).collect::<Vec<_>>()) }).collect();
        hands.into_iter().flat_map(|h| h.join().unwrap()).collect()
    });
    let start = class[index[&START]];
    let mut trans = vec![0u16; count * 64];
    let mut asks: Vec<(usize, usize)> = Vec::new();
    for c in 0..count { for l in 0..letters.len() {
        let mut e = class[to[first[c].unwrap()][l]] as u16;
        match cells[c][l] { 1 => e |= 0x100, 2 => { e |= 0x200 | (asks.len() as u16) << 10; asks.push((c, l)); } _ => {} }
        trans[c << 6 | l] = e;
    } }
    assert!(count <= 128 && letters.len() <= 62 && asks.len() < 64);
    let mut look = vec![0u8; asks.len() * 64 * 64];
    for (a, &(c, l)) in asks.iter().enumerate() {
        let mut text = reps[c].clone();
        let k = text.len();
        text.push(letters[l]);
        for x in 0..64 { for y in 0..64 {
            if (x >= letters.len() && x != 63) || (y >= letters.len() && y != 63) || (x == 63 && y != 63) { continue; }
            let mut t = text.clone();
            if x != 63 { t.push(letters[x]); if y != 63 { t.push(letters[y]); } }
            look[(a * 64 + x) * 64 + y] = breaks(&t)[k];
        } }
    }
    let (mut flags, mut alone) = ([0u8; 64], [0u8; 64]);
    for (l, x) in letters.iter().enumerate() {
        flags[l] = is(x.c, &[CM, ZWJ]) as u8 | (is(x.c, &[BK, CR, LF, NL, SP, ZW]) as u8) << 1;
        alone[l] = letters.binary_search(&Sym { c: AL, ea: x.ea, q: 0, dot: false, xp: false }).unwrap() as u8;
    }
    // The two kinds of Hangul syllable are one in the rows, so that the rows of Hangul are one row: which
    // of the two a syllable is, its number says, and whoever has to know asks that.
    let of = |n: &str| letters.iter().position(|&x| name(x) == n).unwrap() as u8;
    let (h2, h3) = (of("H2+ea"), of("H3+ea"));
    for (c, &k) in kind.iter().enumerate() { assert!((k != h2 && k != h3) || ((0xAC00..0xD7A4).contains(&c) && (k == h2) == ((c - 0xAC00) % 28 == 0))); }
    let kind: Vec<u8> = kind.iter().map(|&k| if k == h3 { h2 } else { k }).collect();
    let mut rows_of: HashMap<&[u8], u16> = HashMap::new();
    let (mut block, mut rows) = (Vec::new(), Vec::new());
    for b in kind.chunks(64) { let n = rows_of.len() as u16; let r = *rows_of.entry(b).or_insert_with(|| { rows.extend_from_slice(b); n }); block.push(r); }
    (Plain { index: block, rows, trans, look, flags, alone, start: start as u8 }, letters.iter().map(|&x| name(x)).collect())
}

/// The cells of 1 covered by rectangles that hold no cell of 0: 2 is a cell that may be either. Greedy, and
/// of many tries that pick by chance among the best the shortest is kept.
fn cover(m: &[Vec<u8>]) -> Vec<(Vec<bool>, Vec<bool>)> {
    let (rows, cols) = (m.len(), m[0].len());
    let rows_of = |c: &[bool]| (0..rows).map(|i| (0..cols).all(|j| !c[j] || m[i][j] != 0)).collect::<Vec<bool>>();
    let cols_of = |r: &[bool]| (0..cols).map(|j| (0..rows).all(|i| !r[i] || m[i][j] != 0)).collect::<Vec<bool>>();
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut chance = |n: usize| { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; (seed >> 33) as usize % n };
    let mut best: Option<Vec<(Vec<bool>, Vec<bool>)>> = None;
    for round in 0..120 {
        let mut open: Vec<Vec<bool>> = m.iter().map(|r| r.iter().map(|&c| c == 1).collect()).collect();
        let mut out = Vec::new();
        loop {
            let mut offers: Vec<(usize, Vec<bool>, Vec<bool>)> = Vec::new();
            let mut offer = |r: Vec<bool>, c: Vec<bool>| {
                let gain = (0..rows).filter(|&i| r[i]).map(|i| (0..cols).filter(|&j| c[j] && open[i][j]).count()).sum::<usize>();
                if gain > 0 { offers.push((gain, r, c)); }
            };
            for i in 0..rows {
                if !open[i].iter().any(|&x| x) { continue; }
                let wide: Vec<bool> = (0..cols).map(|j| m[i][j] != 0).collect();
                let r = rows_of(&wide);
                offer(r, wide);
                let r = rows_of(&open[i]);
                let c = cols_of(&r);
                offer(r, c);
            }
            for j in 0..cols {
                if !(0..rows).any(|i| open[i][j]) { continue; }
                let tall: Vec<bool> = (0..rows).map(|i| m[i][j] != 0).collect();
                let c = cols_of(&tall);
                offer(tall, c);
                let short: Vec<bool> = (0..rows).map(|i| open[i][j]).collect();
                let c = cols_of(&short);
                let r = rows_of(&c);
                offer(r, c);
            }
            if offers.is_empty() { break; }
            let top = offers.iter().map(|o| o.0).max().unwrap();
            // The first try takes the best every time; the others one of those near it.
            let near: Vec<usize> = (0..offers.len()).filter(|&o| if round == 0 { offers[o].0 == top } else { offers[o].0 * 10 >= top * 7 }).collect();
            let (_, r, c) = offers.swap_remove(near[if round == 0 { 0 } else { chance(near.len()) }]);
            for i in 0..rows { if r[i] { for j in 0..cols { if c[j] { open[i][j] = false; } } } }
            out.push((r, c));
            if best.as_ref().is_some_and(|b| out.len() >= b.len()) { break; }
        }
        if best.as_ref().is_none_or(|b| out.len() < b.len()) && m.iter().enumerate().all(|(i, r)| r.iter().enumerate().all(|(j, &c)| c != 1 || out.iter().any(|(rr, cc): &(Vec<bool>, Vec<bool>)| rr[i] && cc[j]))) { best = Some(out); }
    }
    best.unwrap_or_default()
}

/// The tables `wraps` is built with, as `src/wraps.bin` holds them; the layout is read by `wraps::Tables`.
/// And what the kernel's tables came to, to be told.
pub fn table_bytes(syms: &[Sym]) -> (Vec<u8>, String) {
    let (t, names) = plain(syms);
    let ascii: Vec<u8> = { let (kind, _) = kinds(syms); kind[..128].to_vec() };
    let kinds = names.len();
    let states = t.trans.len() / 64;
    assert!(kinds <= 62 && states <= 128);
    let of = |n: &str| names.iter().position(|x| x == n).unwrap() as u8;
    let (h2, h3, zwj, space) = (of("H2+ea"), of("H3+ea"), of("ZWJ"), of("SP"));
    let next = |s: usize, k: usize| (t.trans[s << 6 | k] & 0xFF) as u8;
    let mut told = String::new();
    // The rows, the leads and the pairs of bytes whose code points are of one kind, the syllables as one.
    let rows = &t.rows;
    let row = |block: usize| &rows[t.index[block] as usize * 64..][..64];
    let mut under = vec![[YET; 64]; 16];
    for block in 0..1024 { let r = row(block); if r.iter().all(|&k| k == r[0]) { under[block >> 6][block & 63] = r[0]; } }
    let mut whole = [YET; 16];
    for lead in 0..16 { if under[lead][0] != YET && under[lead].iter().all(|&k| k == under[lead][0]) { whole[lead] = under[lead][0]; } }
    // What a kind is to the kernel.
    let (mut flags, mut reset, mut field, mut offset) = ([0u8; 64], [0u8; 64], [0u8; 64], [0u8; 64]);
    let (mut class, mut new) = ([0u8; 128], [0u8; 128]);
    let links = ["SP", "HY", "CL", "CL+ea", "CP", "IS", "SY", "QU+Pi", "QU+Pf"];
    let mut groups: Vec<(Vec<u8>, u32, u32)> = Vec::new();
    let (mut used, mut shift) = ([false; 128], 0u32);
    let (mut fast, mut rare) = (Vec::new(), Vec::new());
    for k in 0..kinds {
        flags[k] = t.flags[k] & (MARK | HARD);
        if k as u8 == space { flags[k] |= SPACE; }
        if flags[k] & MARK != 0 { if k as u8 == zwj { flags[k] |= RARE; rare.push(names[k].clone()); } continue; }
        if (1..states).all(|s| next(s, k) == next(0, k)) { reset[k] = next(0, k); }
        else {
            // Which states a kind tells apart: its classes, numbered as they are met.
            let mut ids: Vec<u8> = Vec::new();
            let part: Vec<u8> = (0..states).map(|s| { let n = next(s, k); ids.iter().position(|&x| x == n).unwrap_or_else(|| { ids.push(n); ids.len() - 1 }) as u8 }).collect();
            let known = groups.iter().position(|g| (0..states).all(|a| (0..states).all(|b| (g.0[a] == g.0[b]) == (part[a] == part[b]))));
            let g = match known {
                Some(g) => g,
                None if links.contains(&names[k].as_str()) => {
                    let width = (ids.len() as u32).next_power_of_two().trailing_zeros();
                    groups.push((part.clone(), shift, width));
                    for s in 0..states { class[s] |= part[s] << shift; }
                    shift += width;
                    assert!(shift <= 8);
                    groups.len() - 1
                }
                None => { flags[k] |= RARE; rare.push(names[k].clone()); continue; }
            };
            let (ref parted, sh, width) = groups[g];
            let mask = ((1u32 << width) - 1) << sh;
            // The classes of the group, as this kind sends them.
            let many = *parted.iter().max().unwrap() as u32 + 1;
            let to: Vec<u8> = (0..many).map(|c| next((0..states).find(|&s| parted[s] as u32 == c).unwrap(), k)).collect();
            // The bits of the group are kept, and one that would be the eighth is brought down to the
            // seven below it by a minimum: the index is then below 128, one table of two registers.
            let at = |c: u32| (c << sh).min(CAP as u32);
            let o = (0..128u32).find(|&o| { let v: Vec<u32> = (0..many).map(|c| o | at(c)).collect(); (0..many as usize).all(|i| !used[v[i] as usize] && v[..i].iter().all(|&x| x != v[i])) }).expect("no room for a kind");
            for c in 0..many { used[(o | at(c)) as usize] = true; new[(o | at(c)) as usize] = to[c as usize]; }
            flags[k] |= LINK;
            field[k] = mask as u8;
            offset[k] = o as u8;
            fast.push(names[k].clone());
        }
    }
    // The bits a link asks of the state before it, by the kind that left that state: every group but one
    // is told by that kind alone. The one is whether a number is on, which a kind either starts, or
    // ends, or hands on as it found it.
    let (mut left, mut number) = ([0u8; 64], 0u8);
    for j in 0..kinds {
        if flags[j] & (MARK | RARE) != 0 { continue; }
        for (parted, sh, width) in &groups {
            let seen: Vec<u8> = { let mut v: Vec<u8> = (0..states).map(|s| parted[next(s, j) as usize]).collect(); v.sort_unstable(); v.dedup(); v };
            if seen.len() == 1 { left[j] |= seen[0] << sh; continue; }
            if !(*width == 1 && (0..states).all(|s| parted[next(s, j) as usize] == parted[s])) {
                let users: Vec<&str> = (0..kinds).filter(|&k| flags[k] & LINK != 0 && field[k] as u32 == ((1u32 << width) - 1) << sh).map(|k| names[k].as_str()).collect();
                let same = (0..states).all(|s| parted[next(s, j) as usize] == parted[s]);
                // A space after a space is not there to ask: it was taken out. After any other, the state is asked.
                if !(same && j as u8 == space && users == [names[j].as_str()]) { flags[j] |= DEEP; }
                continue;
            }
            assert!(number == 0 || number == 1 << sh);
            number = 1 << sh;
            flags[j] |= WITHIN;
        }
    }
    assert!(number != 0);
    for j in 0..kinds {
        if flags[j] & (MARK | RARE | WITHIN) != 0 { continue; }
        // A kind that leaves the bit other than what hands it on is left with starts a number.
        let off = (0..kinds).find(|&e| flags[e] & WITHIN != 0).map(|e| left[e] & number).unwrap();
        if left[j] & number != off { flags[j] |= DIGIT; }
    }
    told += &format!("kinds whose state is looked at by the link after them: {}\n", (0..kinds).filter(|&j| flags[j] & DEEP != 0).map(|j| names[j].as_str()).collect::<Vec<_>>().join(" "));
    told += &format!("a number is started by {} and carried on by {}\n", (0..kinds).filter(|&j| flags[j] & DIGIT != 0).map(|j| names[j].as_str()).collect::<Vec<_>>().join(" "), (0..kinds).filter(|&j| flags[j] & WITHIN != 0).map(|j| names[j].as_str()).collect::<Vec<_>>().join(" "));
    for n in ["JL+ea", "JV", "JT"] { flags[of(n) as usize] |= RARE; rare.push(n.to_string()); }
    told += &format!("kinds that ask the state before them: {} ({} bits of a state); kinds that go one by one: {}\n", fast.join(" "), shift, rare.join(" "));
    // The table of breaks as rectangles. A cell nothing asks is free: of a mark, of a kind that goes one by one,
    // and where what follows says.
    let cell = |s: usize, k: usize| -> u8 {
        if k >= kinds || flags[k] & (MARK | RARE) != 0 { return 2; }
        let e = t.trans[s << 6 | k];
        if e & 0x200 != 0 { 2 } else { (e >> 8 & 1) as u8 }
    };
    let m: Vec<Vec<u8>> = (0..states).map(|s| (0..64).map(|k| cell(s, k)).collect()).collect();
    let rects = cover(&m);
    let asked: Vec<Vec<u8>> = (0..states).map(|s| (0..64).map(|k| (k < kinds && flags[k] & (MARK | RARE) == 0 && t.trans[s << 6 | k] & 0x200 != 0) as u8).collect()).collect();
    let asks = cover(&asked);
    told += &format!("the breaks are {} rectangles, the cells that ask what follows {}\n", rects.len(), asks.len());
    // The rectangles of both, eight a pair of tables, and which bits of a pair are of which.
    let all: Vec<&(Vec<bool>, Vec<bool>)> = rects.iter().chain(&asks).collect();
    let mut pairs = Vec::new();
    for (p, eight) in all.chunks(8).enumerate() {
        let (mut a, mut b, mut of_breaks, mut of_asks) = ([0u8; 128], [0u8; 64], 0u8, 0u8);
        for (bit, (r, c)) in eight.iter().enumerate() {
            for st in 0..states { if r[st] { a[st] |= 1 << bit; } }
            for k in 0..64 { if c[k] { b[k] |= 1 << bit; } }
            if 8 * p + bit < rects.len() { of_breaks |= 1 << bit } else { of_asks |= 1 << bit }
        }
        pairs.push((a, b, of_breaks, of_asks));
    }
    assert!(pairs.len() <= 4);
    let mut out = Vec::new();
    for n in [t.rows.len(), states, t.look.len() / 4096, 0] { out.extend_from_slice(&(n as u32).to_le_bytes()); }
    out.extend_from_slice(&ascii);
    for part in [&t.flags, &t.alone, &flags, &reset, &field, &offset, &left] { out.extend_from_slice(part); }
    out.extend_from_slice(&class);
    out.extend_from_slice(&new);
    out.extend_from_slice(&whole);
    for u in &under { out.extend_from_slice(u); }
    for j in 0..4 { match pairs.get(j) { Some(p) => { out.extend_from_slice(&p.0); out.extend_from_slice(&p.1); } None => out.extend_from_slice(&[0; 192]) } }
    for j in 0..4 { out.push(pairs.get(j).map_or(0, |p| p.2)); }
    for j in 0..4 { out.push(pairs.get(j).map_or(0, |p| p.3)); }
    out.extend_from_slice(&[t.start, number, h2, h3, zwj, pairs.len() as u8, 0, 0]);
    for &x in &t.index { out.extend_from_slice(&x.to_le_bytes()); }
    out.extend_from_slice(&t.rows);
    out.extend(t.trans.iter().map(|&e| e as u8));
    out.extend(t.trans.iter().map(|&e| (e >> 8) as u8));
    // What follows says: a bit by the two code points after, 64 words of 64 bits an asking.
    for word in t.look.chunks(64) { out.extend_from_slice(&word.iter().enumerate().fold(0u64, |w, (y, &b)| w | (b as u64) << y).to_le_bytes()); }
    (out, told)
}
