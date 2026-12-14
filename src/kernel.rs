//! Boundaries in one pass over the bytes, with no code point decoded and
//! no class written down. A code point is a key: its lead, and of a lead
//! of three or four bytes the byte after. A perfect hash gives the key a
//! slot of 128, and the slot a block of 64 code points, a byte of
//! properties each. Two blocks last seen are kept in registers, a bit a
//! code point a property, so a chunk asks its rows with one bit shuffle a
//! question. The rules are closed forms over the masks: a mark takes its
//! boundary away, a conjunct is an addition that passes a run, regional
//! indicators go by twos, a pictograph after a ZWJ is another addition.
//!
//! Before any of that a filter asks whether the chunk has anything the
//! rules would look at: the slot says one interval of the next byte, and
//! a chunk with no code point in its interval has its boundaries at the
//! starts of its code points. Exact for every script, with no state.
//!
//! Hangul is told by its bytes. A syllable is three phases, and a class
//! starts at one and ends at one: L 0 to 0, V 1 to 1, T 2 to 2, LV 0 to 1,
//! LVT 0 to 2. Two neighbours are one cluster where the right one starts
//! at the phase the left one ends at, or the next. All of it but five
//! vowels is three bytes, so the neighbour on the left is three bytes
//! back. And LV from LVT is a sum of bytes: a syllable is LV where its
//! number is a multiple of 28, and 4096 and 64 are both 8 modulo 28.
use core::arch::x86_64::*;
use std::collections::BTreeMap;

use crate::ucd::Sym;

// A bit of a code point's byte a row: stick, the gate, linker, consonant, a conjunct's mark, a control.
// Prepend is the gate and a control at once, which nothing else is.
// The regional indicators have no bit: they are told by their bytes.
const STICK: u8 = 1; const GATE: u8 = 2; const LNK: u8 = 4; const CONS: u8 = 8; const IEXT: u8 = 16; const CTRL: u8 = 32;
// Extend, as GB11 means it: what stands between a pictograph and a ZWJ.
const GEXT: u8 = 64;
// Of a page of four-byte code points, asked by the third byte: the block of that byte has rows of its own.
const DEEP: u8 = 128;

/// The phases a code point of Hangul starts and ends at, by its number alone.
fn hangul(c: u32) -> Option<(u8, u8)> {
    match c {
        0x1100..=0x115F | 0xA960..=0xA97C => Some((0, 0)),
        0x1160..=0x11A7 | 0xD7B0..=0xD7C6 | 0x16D63 | 0x16D67..=0x16D6A => Some((1, 1)),
        0x11A8..=0x11FF | 0xD7CB..=0xD7FB => Some((2, 2)),
        0xAC00..=0xD7A3 => Some((0, if (c - 0xAC00) % 28 == 0 { 1 } else { 2 })),
        _ => None,
    }
}
/// LV from LVT. With `x0`, `x1`, `x2` the bits of the three bytes, a syllable is LV where `x2` is a
/// multiple of 4 and `x2 / 4 + 2 * (x0 + x1)` is 4 modulo 7. One table says the residue the sum asks
/// for, a bit of seven; the other the residue the last byte has, or nothing.
const LV_SUM: [u8; 128] = { let mut t = [0u8; 128]; let mut u = 0; while u < 128 { t[u] = 1 << ((4 + 7 * 40 - 2 * u) % 7); u += 1; } t };
const LV_LAST: [u8; 64] = { let mut t = [0u8; 64]; let mut x = 0; while x < 64 { if x % 4 == 0 { t[x] = 1 << (x / 4 % 7); } x += 1; } t };

/// The tables of the kernel, from the properties of every code point.
#[derive(Debug)]
pub struct Tables {
    /// The hash: a lead's offset, by its low six bits, and whose lead a slot is, 0xFF nobody's.
    g: [u8; 64], v: [u8; 128],
    /// The second level, for a page of four-byte code points: a first slot's offset.
    h: [u8; 128],
    /// A byte a code point of a block: 128 slots, and 128 of the second level.
    props: Vec<[u8; 64]>,
    /// The filter: a slot's interval of the next byte, its first and its length less one.
    lo: [u8; 128], len: [u8; 128],
    /// The pictographs of U+2000..2FFF and U+1F000..1FFFF: a block's row, and the rows.
    pict_a: [u8; 128], pict_b: [u8; 128], pict_rows: [u8; 384],
    /// The bytes of ZWJ and of a variation selector, which are told by their bytes.
    zwj: u8, vs: u8,
    /// A bit a code point, for the few asked one by one: Extend, pictograph, control.
    cp_gext: Vec<u8>, cp_pict: Vec<u8>, cp_ctrl: Vec<u8>,
}

/// An offset for every key's lead so that no two keys share a slot of 128: `(lead, mid)` goes to
/// `(mid + offset[lead]) % 128`. Greedy, the leads with most keys first, the rest in an order that a
/// seed shuffles until one fits. Uses a 128-bit occupancy mask so each offset test is one rotate and AND.
fn fit<L: Copy + Ord>(by: &BTreeMap<L, Vec<u8>>) -> (BTreeMap<L, u8>, [Option<(L, u8)>; 128]) {
    let entries: Vec<(L, &[u8], u128)> = by
        .iter()
        .map(|(&l, ms)| {
            let mask = ms.iter().fold(0u128, |acc, &m| acc | (1u128 << (m as u32 & 127)));
            (l, ms.as_slice(), mask)
        })
        .collect();
    let mut order: Vec<(usize, u64, L, usize)> = Vec::with_capacity(entries.len());
    let mut picked: Vec<(usize, u8)> = Vec::with_capacity(entries.len());
    for seed in 1..20000u64 {
        let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let mut rnd = move || { x ^= x << 13; x ^= x >> 7; x ^= x << 17; x };
        order.clear();
        for (idx, &(l, ms, _)) in entries.iter().enumerate() {
            order.push((usize::MAX - ms.len(), rnd(), l, idx));
        }
        order.sort_unstable();
        let mut used = 0u128;
        picked.clear();
        let mut ok = true;
        for &(_, _, _, idx) in &order {
            let mask = entries[idx].2;
            let first = (rnd() % 128) as u8;
            let mut found = None;
            for step in 0..128u8 {
                let d = (first + step) & 127;
                let shifted = mask.rotate_left(d as u32);
                if used & shifted == 0 {
                    used |= shifted;
                    found = Some(d);
                    break;
                }
            }
            let Some(d) = found else { ok = false; break };
            picked.push((idx, d));
        }
        if ok {
            let (mut slots, mut off) = ([None; 128], BTreeMap::new());
            for &(idx, d) in &picked {
                let (l, ms, _) = entries[idx];
                off.insert(l, d);
                for &m in ms { slots[(m as usize + d as usize) & 127] = Some((l, m)); }
            }
            return (off, slots);
        }
    }
    panic!("the keys do not fit 128 slots");
}

impl Tables {
    /// The tables of the filter, as `src/filter.bin` has them for a machine without the kernel.
    pub fn filter_bytes(&self) -> Vec<u8> {
        [&self.g[..], &self.v, &self.lo, &self.len].concat()
    }

    /// From the tables of the classifier, which know every code point's class by name and deduplicate
    /// 64-code-point blocks into ~100 rows. Builds directly from the rows without unpacking all 1.1M
    /// code points.
    pub fn from_classes(t: &crate::classify::Tables) -> Tables {
        let syms: Vec<Sym> = t.names.iter().map(|line| {
            let f: Vec<&str> = line.split(' ').collect();
            Sym { gcb: crate::ucd::intern(f[0], &crate::ucd::GCBS), pict: f[1] == "1", incb: crate::ucd::intern(f[2], &crate::ucd::INCBS) }
        }).collect();
        let sym_kinds = |s: &Sym| {
            let mut k = 0u8;
            if matches!(s.gcb, "Prepend" | "L" | "V" | "T" | "Regional_Indicator" | "ZWJ") { k |= GATE; }
            if matches!(s.gcb, "Control" | "Prepend") { k |= CTRL; }
            if s.gcb == "Extend" { k |= GEXT; }
            if matches!(s.gcb, "Extend" | "SpacingMark" | "ZWJ") { k |= STICK; }
            if s.incb == "Linker" { k |= LNK; }
            if s.incb == "Consonant" { k |= CONS; }
            if s.incb == "Extend" { k |= IEXT; }
            k
        };
        let c_kinds: Vec<u8> = syms.iter().map(sym_kinds).collect();
        let c_stop: Vec<bool> = syms.iter().map(|s| matches!(s.gcb, "Extend" | "SpacingMark" | "ZWJ" | "Prepend" | "L" | "V" | "T" | "Regional_Indicator")).collect();
        let c_gext: Vec<bool> = syms.iter().map(|s| s.gcb == "Extend").collect();
        let c_pict: Vec<bool> = syms.iter().map(|s| s.pict).collect();
        let c_ctrl: Vec<bool> = syms.iter().map(|s| s.gcb == "Control").collect();

        // Precompute per deduplicated 64-code-point row (~100 rows instead of 1,114,112 code points).
        let nr = t.rows.len();
        let mut row_kinds = vec![[0u8; 64]; nr];
        let mut row_has_kinds = vec![false; nr];
        let mut row_all_ctrl = vec![false; nr];
        let mut row_stops = vec![0u64; nr];
        let mut row_gext = vec![0u64; nr];
        let mut row_pict = vec![0u64; nr];
        let mut row_ctrl = vec![0u64; nr];
        for (r, row) in t.rows.iter().enumerate() {
            let (mut any, mut all_c) = (false, true);
            let (mut st, mut ge, mut pi, mut ct) = (0u64, 0u64, 0u64, 0u64);
            for (x, &cid) in row.iter().enumerate() {
                let id = cid as usize;
                let k = c_kinds[id];
                row_kinds[r][x] = k;
                any |= k != 0;
                all_c &= k == CTRL;
                if c_stop[id] { st |= 1u64 << x; }
                if c_gext[id] { ge |= 1u64 << x; }
                if c_pict[id] { pi |= 1u64 << x; }
                if c_ctrl[id] { ct |= 1u64 << x; }
            }
            row_has_kinds[r] = any;
            row_all_ctrl[r] = all_c;
            row_stops[r] = st;
            row_gext[r] = ge;
            row_pict[r] = pi;
            row_ctrl[r] = ct;
        }

        let key = |c: usize| if c < 0x800 { ((0xC0 | c >> 6) as u8, 0u8) } else if c < 0x10000 { ((0xE0 | c >> 12) as u8, (c >> 6 & 63) as u8) } else { ((0xF0 | c >> 18) as u8, (c >> 12 & 63) as u8) };
        let mut rows: BTreeMap<(u8, u8), [u8; 64]> = BTreeMap::new();
        let mut rows2: BTreeMap<((u8, u8), u8), [u8; 64]> = BTreeMap::new();
        let mut pure: Vec<((u8, u8), u8)> = Vec::new();
        let mut sets: BTreeMap<(u8, u8), u64> = BTreeMap::new();
        let mut cp_gext = vec![0u8; 0x110000 / 8 + 1];
        let mut cp_pict = vec![0u8; 0x110000 / 8 + 1];
        let mut cp_ctrl = vec![0u8; 0x110000 / 8 + 1];

        for block in 0..2usize {
            let r = t.block_row[block] as usize;
            if row_gext[r] != 0 { cp_gext[8 * block..8 * block + 8].copy_from_slice(&row_gext[r].to_le_bytes()); }
            if row_pict[r] != 0 { cp_pict[8 * block..8 * block + 8].copy_from_slice(&row_pict[r].to_le_bytes()); }
        }
        for block in 2..t.block_row.len() {
            let r = t.block_row[block] as usize;
            if row_has_kinds[r] {
                let k = key(block << 6);
                if block < 1024 {
                    rows.insert(k, row_kinds[r]);
                } else if k.0 >= 0xF1 && row_all_ctrl[r] {
                    pure.push((k, (block & 63) as u8));
                } else {
                    rows2.insert((k, (block & 63) as u8), row_kinds[r]);
                }
            }
            if row_stops[r] != 0 {
                let k = key(block << 6);
                if block < 1024 {
                    *sets.entry(k).or_insert(0) |= row_stops[r];
                } else {
                    *sets.entry(k).or_insert(0) |= 1u64 << (block & 63);
                }
            }
            if row_gext[r] != 0 { cp_gext[8 * block..8 * block + 8].copy_from_slice(&row_gext[r].to_le_bytes()); }
            if row_pict[r] != 0 { cp_pict[8 * block..8 * block + 8].copy_from_slice(&row_pict[r].to_le_bytes()); }
            if row_ctrl[r] != 0 { cp_ctrl[8 * block..8 * block + 8].copy_from_slice(&row_ctrl[r].to_le_bytes()); }
        }

        for &(k, _) in rows2.keys() { rows.entry(k).or_insert([0; 64]); }
        let mut by: BTreeMap<u8, Vec<u8>> = BTreeMap::new();
        for &(l, m) in rows.keys() { by.entry(l).or_default().push(m); }
        let (off, used) = fit(&by);
        let (mut g, mut v, mut props) = ([0u8; 64], [0xFFu8; 128], vec![[0u8; 64]; 256]);
        for (&l, &d) in &off { g[(l & 63) as usize] = d; }
        let slot = |k: (u8, u8)| (k.1 as usize + off[&k.0] as usize) % 128;
        for (s, u) in used.iter().enumerate() { if let Some(k) = *u { v[s] = k.0; props[s] = rows[&k]; } }

        let mut by2: BTreeMap<u8, Vec<u8>> = BTreeMap::new();
        for &(k, m) in rows2.keys() { by2.entry(slot(k) as u8).or_default().push(m); }
        let (off2, used2) = fit(&by2);
        let mut h = [0u8; 128];
        for (&s, &d) in &off2 { h[s as usize] = d; }
        for (s2, u) in used2.iter().enumerate() {
            if let Some((s, m)) = *u { props[128 + s2] = rows2[&(used[s as usize].unwrap(), m)]; }
        }
        for &(k, m) in rows2.keys() { props[slot(k)][m as usize] = GATE | DEEP; }
        for &(k, m) in &pure { assert!(rows.contains_key(&k), "a page of controls and nothing else"); props[slot(k)][m as usize] = CTRL; }

        let page = (0xF0u8, 0x1Fu8);
        let mine: Vec<u8> = rows2.keys().filter(|k| k.0 == page).map(|k| k.1).collect();
        assert_eq!(mine, [0x07, 0x0F], "the blocks of U+1Fxxx that have rows");
        for m in mine { props[slot(page)][m as usize] = GATE; }
        let at = |c: usize| props[slot(key(c))][c & 63];
        let (zwj, vs) = (at(0x200D), at(0xFE0F));

        let (mut lo, mut len) = ([0u8; 128], [0u8; 128]);
        for (&k, &mask) in &sets {
            let mut xs = [0u8; 64];
            let mut n = 0usize;
            let mut left = mask;
            while left != 0 {
                xs[n] = left.trailing_zeros() as u8;
                n += 1;
                left &= left - 1;
            }
            let gap = (0..n).max_by_key(|&i| (xs[(i + 1) % n] + 64 - xs[i]) % 64).unwrap();
            let (first, span) = (xs[(gap + 1) % n], (xs[gap] + 64 - xs[(gap + 1) % n]) % 64);
            let s = slot(k);
            assert_eq!(v[s], k.0);
            lo[s] = 0x80 | first;
            len[s] = if first + span < 64 { span } else { span + 192 };
        }

        let mut blocks = [0u64; 128];
        for m in 0..64 {
            blocks[m] = row_pict[t.block_row[(0x2000 >> 6) + m] as usize];
            blocks[64 + m] = row_pict[t.block_row[(0x1F000 >> 6) + m] as usize];
        }
        let mut pool = blocks.to_vec();
        pool.sort_unstable();
        pool.dedup();
        assert!(pool.len() <= 48, "{} rows of pictographs", pool.len());
        let (mut pict_a, mut pict_b, mut pict_rows) = ([0u8; 128], [0u8; 128], [0u8; 384]);
        for (i, r) in blocks.iter().enumerate() {
            let n = pool.binary_search(r).unwrap();
            pict_a[i] = (n as u8 & 15) * 8;
            pict_b[i] = [0, 0x80, 0x40][n >> 4];
        }
        for (n, r) in pool.iter().enumerate() { pict_rows[8 * n..8 * n + 8].copy_from_slice(&r.to_le_bytes()); }

        #[cfg(debug_assertions)]
        {
            for block in 0..t.block_row.len() {
                let row = &t.rows[t.block_row[block] as usize];
                let base = block << 6;
                for x in 0..64 {
                    let c = base | x;
                    let s = &syms[row[x] as usize];
                    let want = match s.gcb { "L" => Some((0, 0)), "V" => Some((1, 1)), "T" => Some((2, 2)), "LV" => Some((0, 1)), "LVT" => Some((0, 2)), _ => None };
                    assert_eq!(hangul(c as u32), want, "U+{c:04X}");
                    if c >= 0x80 && c < 0x800 {
                        if let Some(real) = crate::filter::real(0xC0 | (c >> 6) as u8, 0x80 | (c & 63) as u8) {
                            assert_eq!(real, c_stop[row[x] as usize], "U+{c:04X}");
                        }
                    }
                }
            }
            assert!((0xFE00..0xFE10).all(|c| at(c) == at(0xFE0F)));
        }

        Tables { g, v, h, props, lo, len, pict_a, pict_b, pict_rows, zwj, vs, cp_gext, cp_pict, cp_ctrl }
    }

    /// From the properties of every code point, as [`crate::ucd::props`] reads them.
    pub fn new(p: &[Sym]) -> Tables {
        // Hangul is told by its bytes: the ranges are written down, and here they are the data's.
        for c in 0..0x110000 {
            let want = match p[c].gcb { "L" => Some((0, 0)), "V" => Some((1, 1)), "T" => Some((2, 2)), "LV" => Some((0, 1)), "LVT" => Some((0, 2)), _ => None };
            assert_eq!(hangul(c as u32), want, "U+{c:04X}");
        }
        let left = |c: usize| matches!(p[c].gcb, "Extend" | "SpacingMark" | "ZWJ");
        let kinds = |c: usize| {
            let (s, mut k) = (&p[c], 0u8);
            // The gate: what is not a matter of every chunk: the kinds left to another, ZWJ, a regional indicator.
            if matches!(s.gcb, "Prepend" | "L" | "V" | "T" | "Regional_Indicator" | "ZWJ") { k |= GATE; }
            if matches!(s.gcb, "Control" | "Prepend") { k |= CTRL; }
            if s.gcb == "Extend" { k |= GEXT; }
            if left(c) { k |= STICK; }
            if s.incb == "Linker" { k |= LNK; }
            if s.incb == "Consonant" { k |= CONS; }
            if s.incb == "Extend" { k |= IEXT; }
            k
        };
        // A key and the six bits it is asked by. Of four bytes the key is the page, asked by the third byte.
        let key = |c: usize| if c < 0x800 { ((0xC0 | c >> 6) as u8, 0u8) } else if c < 0x10000 { ((0xE0 | c >> 12) as u8, (c >> 6 & 63) as u8) } else { ((0xF0 | c >> 18) as u8, (c >> 12 & 63) as u8) };
        let mut rows: BTreeMap<(u8, u8), [u8; 64]> = BTreeMap::new();
        // Four bytes: at the first level the key only; the rows at a second, a key (page, third byte).
        let mut rows2: BTreeMap<((u8, u8), u8), [u8; 64]> = BTreeMap::new();
        for c in 0x80..0x110000 {
            let ks = kinds(c);
            if ks == 0 { continue; }
            if c < 0x10000 { rows.entry(key(c)).or_insert([0; 64])[c & 63] = ks; } else { rows2.entry((key(c), (c >> 6 & 63) as u8)).or_insert([0; 64])[c & 63] = ks; }
        }
        // Of the planes from the fourth on, a block that is all Control has no rows: its page says so.
        let pure: Vec<((u8, u8), u8)> = rows2.iter().filter(|(k, r)| k.0.0 >= 0xF1 && r.iter().all(|&x| x == CTRL)).map(|(&k, _)| k).collect();
        for k in &pure { rows2.remove(k); }
        for &(k, _) in rows2.keys() { rows.entry(k).or_insert([0; 64]); }
        let mut by: BTreeMap<u8, Vec<u8>> = BTreeMap::new();
        for &(l, m) in rows.keys() { by.entry(l).or_default().push(m); }
        let (off, used) = fit(&by);
        let (mut g, mut v, mut props) = ([0u8; 64], [0xFFu8; 128], vec![[0u8; 64]; 256]);
        for (&l, &d) in &off { g[(l & 63) as usize] = d; }
        let slot = |k: (u8, u8)| (k.1 as usize + off[&k.0] as usize) % 128;
        for (s, u) in used.iter().enumerate() { if let Some(k) = *u { v[s] = k.0; props[s] = rows[&k]; } }
        // The second level: the same again, a key (first slot, third byte), the place (h[first slot] + third byte) mod 128.
        let mut by: BTreeMap<u8, Vec<u8>> = BTreeMap::new();
        for &(k, m) in rows2.keys() { by.entry(slot(k) as u8).or_default().push(m); }
        let (off2, used2) = fit(&by);
        let mut h = [0u8; 128];
        for (&s, &d) in &off2 { h[s as usize] = d; }
        for (s2, u) in used2.iter().enumerate() {
            if let Some((s, m)) = *u { props[128 + s2] = rows2[&(used[s as usize].unwrap(), m)]; }
        }
        // A page is a block as any other, asked by the third byte: nothing where the block of that byte has
        // no rows, the gate and DEEP where it has, a control where it was all Control.
        for &(k, m) in rows2.keys() { props[slot(k)][m as usize] = GATE | DEEP; }
        for &(k, m) in &pure { assert!(rows.contains_key(&k), "a page of controls and nothing else"); props[slot(k)][m as usize] = CTRL; }
        // The page U+1F000..1FFFF has two things only, and both are told by their bytes: the flags and the
        // skin tones. Its two blocks are the gate alone, and the kernel compares.
        let page = (0xF0u8, 0x1Fu8);
        let mine: Vec<u8> = rows2.keys().filter(|k| k.0 == page).map(|k| k.1).collect();
        assert_eq!(mine, [0x07, 0x0F], "the blocks of U+1Fxxx that have rows");
        for c in 0x1F1C0..0x1F200 { assert_eq!(kinds(c), if c >= 0x1F1E6 { GATE } else { 0 }, "{c:X}"); }
        for c in 0x1F3C0..0x1F400 { assert_eq!(kinds(c), if c >= 0x1F3FB { STICK | IEXT | GEXT } else { 0 }, "{c:X}"); }
        for m in mine { props[slot(page)][m as usize] = GATE; }
        let at = |c: usize| props[slot(key(c))][c & 63];
        assert!((0xFE00..0xFE10).all(|c| at(c) == at(0xFE0F)));
        let (zwj, vs) = (at(0x200D), at(0xFE0F));
        // The filter. What a chunk gone the fast way may not have: what sticks, and what needs a partner
        // that the starts do not give. Of a key one interval of the next byte, which may go around the end
        // of the block: on past 0xBF and back at 0x80 after 192 bytes that no later byte is.
        let mut sets: BTreeMap<(u8, u8), Vec<u8>> = BTreeMap::new();
        for c in 0x80..0x110000 {
            let stop = left(c) || matches!(p[c].gcb, "Prepend" | "L" | "V" | "T" | "Regional_Indicator");
            // A lead whose interval reaches over what it need not is asked again by the bytes where it stops:
            // the two runs written down with it are its code points here, all of them and no other.
            if c < 0x800 { if let Some(real) = crate::filter::real(0xC0 | (c >> 6) as u8, 0x80 | (c & 63) as u8) { assert_eq!(real, stop, "U+{c:04X}"); } }
            if stop {
                sets.entry(key(c)).or_default().push((if c < 0x10000 { c & 63 } else { c >> 6 & 63 }) as u8);
            }
        }
        let (mut lo, mut len) = ([0u8; 128], [0u8; 128]);
        for (&k, x) in &mut sets {
            x.dedup();
            let n = x.len();
            let gap = (0..n).max_by_key(|&i| (x[(i + 1) % n] + 64 - x[i]) % 64).unwrap();
            let (first, span) = (x[(gap + 1) % n], (x[gap] + 64 - x[(gap + 1) % n]) % 64);
            assert_eq!(v[slot(k)], k.0);
            lo[slot(k)] = 0x80 | first;
            len[slot(k)] = if first + span < 64 { span } else { span + 192 };
        }
        // The pictographs of the two pages that have nearly all of them: a row a block of 64, and the rows
        // that differ are few. A block's byte gives its row, the row and three bits of the last byte a byte
        // of it, the last three bits a bit: so every code point of a chunk is asked at once.
        let prow = |base: usize| (0..64).fold(0u64, |r, x| r | (p[base + x].pict as u64) << x);
        let blocks: Vec<u64> = (0..64).map(|m| prow(0x2000 + 64 * m)).chain((0..64).map(|m| prow(0x1F000 + 64 * m))).collect();
        let mut pool = blocks.clone();
        pool.sort(); pool.dedup();
        assert!(pool.len() <= 48, "{} rows of pictographs", pool.len());
        let (mut pict_a, mut pict_b, mut pict_rows) = ([0u8; 128], [0u8; 128], [0u8; 384]);
        for (i, r) in blocks.iter().enumerate() {
            let n = pool.binary_search(r).unwrap();
            pict_a[i] = (n as u8 & 15) * 8;
            pict_b[i] = [0, 0x80, 0x40][n >> 4];
        }
        for (n, r) in pool.iter().enumerate() { pict_rows[8 * n..8 * n + 8].copy_from_slice(&r.to_le_bytes()); }
        let rest: Vec<usize> = (0..0x110000).filter(|&c| p[c].pict && !((0x2000..0x3000).contains(&c) || (0x1F000..0x20000).contains(&c))).collect();
        assert_eq!(rest, [0xA9, 0xAE, 0x3030, 0x303D, 0x3297, 0x3299], "the pictographs that live elsewhere");
        let bits = |f: &dyn Fn(usize) -> bool| { let mut b = vec![0u8; 0x110000 / 8 + 1]; for c in (0..0x110000).filter(|&c| f(c)) { b[c >> 3] |= 1 << (c & 7); } b };
        Tables {
            g, v, h, props, lo, len, pict_a, pict_b, pict_rows, zwj, vs,
            cp_gext: bits(&|c| p[c].gcb == "Extend"), cp_pict: bits(&|c| p[c].pict), cp_ctrl: bits(&|c| c >= 0x80 && p[c].gcb == "Control"),
        }
    }
}

/// The tables as the chunks read them.
#[derive(Clone, Copy)]
struct K<'a> { t: &'a Tables, start: *const u8, lo: [__m512i; 2], len: [__m512i; 2], g: __m512i, v: [__m512i; 2] }

/// The slot of the code point at `i`, and the low bits of the byte it is asked by: the last, or of four bytes
/// the third, the slot being the page's.
#[inline(always)]
unsafe fn slot_at(k: &K, p: *const u8, i: usize) -> (usize, u8) {
    unsafe {
        let b0 = *p.add(i);
        let g = *k.t.g.get_unchecked((b0 & 63) as usize);
        let s = ((if b0 >= 0xE0 { g.wrapping_add(*p.add(i + 1)) } else { g }) & 127) as usize;
        (s, *p.add(i + 1 + (b0 >= 0xE0) as usize) & 63)
    }
}
/// The byte of the code point of four bytes at `i`, from the rows of its own block.
#[inline(always)]
unsafe fn deep_at(k: &K, p: *const u8, i: usize) -> u8 {
    unsafe {
        let (s, _) = slot_at(k, p, i);
        k.t.props[128 | (k.t.h.get_unchecked(s).wrapping_add(*p.add(i + 2)) & 127) as usize][(*p.add(i + 3) & 63) as usize]
    }
}

#[inline(always)]
fn has(b: &[u8], c: u32) -> bool { b.get((c >> 3) as usize).is_some_and(|x| x >> (c & 7) & 1 == 1) }
/// The code point at a lead, with no branch: the lead's ones say how many bytes, and those bytes' own bits
/// are packed to one number.
#[inline(always)]
unsafe fn decode(p: *const u8) -> u32 {
    const KEEP: [u32; 5] = [0x7F00_0000, 0, 0x1F3F_0000, 0x0F3F_3F00, 0x073F_3F3F];
    unsafe {
        let w = (p as *const u32).read_unaligned().swap_bytes();
        _pext_u32(w, *KEEP.get_unchecked((!w).leading_zeros().min(4) as usize))
    }
}
/// Where the code point before `q` starts, with no branch: of the four bytes before, the last that is no
/// later byte of a code point.
#[inline(always)]
unsafe fn back(q: *const u8) -> *const u8 {
    unsafe {
        let w = (q.sub(4) as *const u32).read_unaligned();
        let lead = ((w ^ 0x8080_8080) & 0xC0C0_C0C0) | 0x40;      // a byte is not zero where it is no later byte; the lowest always, to stop
        let lead = (lead | lead >> 1) & 0x4040_4040;
        q.sub(1 + (lead.leading_zeros() / 8) as usize)
    }
}

/// A block last seen: its slot in every byte, and a byte a code point of it, with all that is asked of one.
#[derive(Clone, Copy)]
struct Block { slot: __m512i, props: __m512i, row: [__m512i; 5], indic: bool, idle: u32 }
impl Block {
    #[inline(always)]
    unsafe fn of(k: &K, s: usize) -> Block {
        let props = unsafe { _mm512_loadu_si512(k.t.props[s].as_ptr().cast()) };
        // The same as rows, a bit a code point in every quadword: the chunk with no emoji asks those.
        let row = |r: u8| unsafe { _mm512_set1_epi64(_mm512_test_epi8_mask(props, _mm512_set1_epi8(r as i8)) as i64) };
        Block { slot: unsafe { _mm512_set1_epi8(s as i8) }, props, row: [row(STICK), row(GATE | CTRL), row(LNK), row(CONS), row(IEXT)], indic: unsafe { _mm512_test_epi8_mask(props, _mm512_set1_epi8((LNK | CONS) as i8)) } != 0, idle: 0 }
    }
}
/// The two blocks last seen, by name and not by number: so they stay in registers.
#[derive(Clone, Copy)]
struct Seen { a: Block, b: Block, armed: bool, join: u64, odd: u64, ctl: bool, pre: bool, jam: bool, fast: bool, prev: bool, until: *const u8, step: usize }

/// A chunk with all its ways gone: the emoji's, a new block's. Not inlined: what it needs stays its own.
#[cold]
#[inline(never)]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512bitalg,bmi1,bmi2,popcnt,lzcnt")]
unsafe fn whole(k: &K, seen: &mut Seen, p: *const u8, carried: u64) -> u64 {
    unsafe {
        let ld = |d: isize| _mm512_loadu_si512(p.offset(d).cast());
        let (before, v0) = (ld(-1), ld(0));
        let b = |x: u8| _mm512_set1_epi8(x as i8);
        // A line feed after a carriage return: the two bytes at once.
        let crlf = _mm512_testn_epi8_mask(_mm512_or_si512(_mm512_xor_si512(before, b(13)), _mm512_xor_si512(v0, b(10))), b(0xFF));
        let (v1, v2) = (ld(1), ld(2));
        // Emoji come into a text by three leads, and what asks for their ways is told by the bytes as they
        // are: a lead of four bytes, or a ZWJ, E2 80 8D. So the one branch that the text decides has its
        // answer before any table is asked, and here a whole chunk before: a wrong guess costs little.
        let f0 = _mm512_cmpge_epu8_mask(v0, b(0xF0));
        let zraw = _mm512_mask_cmpeq_epi8_mask(_mm512_mask_cmpeq_epi8_mask(_mm512_cmpeq_epi8_mask(v0, b(0xE2)), v1, b(0x80)), v2, b(0x8D));
        let two = _mm512_cmplt_epu8_mask(v0, b(0xE0));
        let g = _mm512_permutexvar_epi8(v0, k.g);
        let slot = _mm512_and_si512(_mm512_mask_add_epi8(g, !two, g, v1), b(0x7F));
        let last = _mm512_mask_blend_epi8(two, v2, v1);
        let live = _mm512_cmpeq_epi8_mask(_mm512_permutex2var_epi8(k.v[0], slot, k.v[1]), v0);
        let mut eq0 = _mm512_mask_cmpeq_epi8_mask(live, slot, seen.a.slot);
        let mut eq1 = _mm512_mask_cmpeq_epi8_mask(live, slot, seen.b.slot);
        let mut left = live & !(eq0 | eq1);
        // What the seldom ways find: a byte a code point, as the blocks have them.
        let indic;
        // A mask a row, each by its own name: as an array they are moved about through vector registers.
        let (mut m0, mut m1, mut m2, mut m3, mut m4, mut m5, mut m6, mut m7): (u64, u64, u64, u64, u64, u64, u64, u64);
        let low = b(0x3F);
        {
            let zw = zraw & left;
            let vs = _mm512_mask_cmplt_epu8_mask(_mm512_mask_cmpeq_epi8_mask(_mm512_mask_cmpeq_epi8_mask(left, v0, b(0xEF)), v1, b(0xB8)), v2, b(0x90));
            left &= !(zw | vs);
            let fixed = |r: u32| (if k.t.zwj >> r & 1 == 1 { zw } else { 0 }) | (if k.t.vs >> r & 1 == 1 { vs } else { 0 });
            m0 = fixed(0); m1 = fixed(1); m2 = fixed(2); m3 = fixed(3); m4 = fixed(4); m5 = fixed(5); m6 = fixed(6); m7 = fixed(7);
            if left != 0 {
            // A block not seen takes the place of the one this chunk has not used; a second likewise.
            if eq0 == 0 {
                seen.a = Block::of(k, slot_at(k, p, left.trailing_zeros() as usize).0);
                eq0 = _mm512_mask_cmpeq_epi8_mask(live, slot, seen.a.slot); left &= !eq0;
            }
            if left != 0 && eq1 == 0 {
                seen.b = Block::of(k, slot_at(k, p, left.trailing_zeros() as usize).0);
                eq1 = _mm512_mask_cmpeq_epi8_mask(live, slot, seen.b.slot); left &= !eq1;
            }
            // A third block in the chunk: its code points one by one.
            while left != 0 {
                let i = left.trailing_zeros() as usize; left &= left - 1;
                let (s, x) = slot_at(k, p, i);
                let byte = k.t.props[s][x as usize] as u64;
                m0 |= (byte >> 0 & 1) << i; m1 |= (byte >> 1 & 1) << i; m2 |= (byte >> 2 & 1) << i; m3 |= (byte >> 3 & 1) << i; m4 |= (byte >> 4 & 1) << i; m5 |= (byte >> 5 & 1) << i; m6 |= (byte >> 6 & 1) << i; m7 |= (byte >> 7 & 1) << i;
            }
            }
            indic = m2 | m3 != 0;
        }
        // The byte of every code point of the two blocks, by one lookup: the second block's are the upper half.
        let idx = _mm512_mask_add_epi8(_mm512_and_si512(last, low), eq1, _mm512_and_si512(last, low), b(0x40));
        let (props, both) = (_mm512_permutex2var_epi8(seen.a.props, idx, seen.b.props), eq0 | eq1);
        macro_rules! ask { ($r:expr) => { (match $r { 1 => m0, 2 => m1, 4 => m2, 8 => m3, 16 => m4, 32 => m5, 64 => m6, _ => m7 }) | _mm512_mask_test_epi8_mask(both, props, b($r)) } }
        let (mut stick, gate) = (ask!(STICK), ask!(GATE));
        // The bit of a control: with the gate Prepend, without it a control.
        let (prep, nctl) = { let c = ask!(CTRL); (c & gate, c & !gate) };
        let starts = _mm512_cmpgt_epi8_mask(v0, b(0xBF));       // as signed bytes: all but 0x80..0xBF
        let mut join = carried;
        // The jamo, by their gate: of three bytes, and the five vowels of four.
        let (mut jam, zwj) = (0, zraw);
        // Of the code points whose own block was asked: linker, consonant, a conjunct's mark, flag, Extend.
        let (mut dl, mut dc) = (0u64, 0u64);
        let (mut di, mut dg, dr): (u64, u64, u64);
        // The controls of four bytes whose own block was asked.
        let (mut dx, mut dp) = (0u64, 0u64);
        {
            // A code point of four bytes whose own block has rows: the gate stands for it. Its byte is read
            // from those rows, one code point at a time: the skin tones, the flags, the scripts of the
            // first plane, the tags.
            // The page U+1F000..1FFFF: the gate stands for its two blocks that have anything, and what they
            // have is told by the bytes: F0 9F 87 A6.. a flag, F0 9F 8F BB.. a skin tone, which is a mark.
            let page = _mm512_mask_cmpeq_epi8_mask(gate & f0, v1, b(0x9F));
            let gate = {
                let v3 = ld(3);
                let tone = _mm512_mask_cmpge_epu8_mask(_mm512_mask_cmpeq_epi8_mask(page, v2, b(0x8F)), v3, b(0xBB));
                dr = _mm512_mask_cmpge_epu8_mask(_mm512_mask_cmpeq_epi8_mask(page, v2, b(0x87)), v3, b(0xA6));
                stick |= tone; (di, dg) = (tone, tone);
                gate & !page | dr
            };
            let mut deep = ask!(DEEP);
            let gate = if deep == 0 { gate } else {
                let (shallow, mut own) = (gate & !deep, [0u64; 7]);
                while deep != 0 {
                    let i = deep.trailing_zeros() as usize; deep &= deep - 1;
                    let byte = deep_at(k, p, i) as u64;
                    for r in 0..7 { own[r] |= (byte >> r & 1) << i; }
                }
                stick |= own[0];
                dl = own[2]; dc = own[3]; di |= own[4]; dx = own[5] & !own[1]; dp = own[5] & own[1]; dg |= own[6];
                shallow | own[1]
            };
            // Regional indicators go by twos from where their run begins: no boundary before the second of two.
            // A bit a code point, so that a run is a run of bits; then as the backslashes of a string are told
            // apart, the ones that escape from the ones escaped; then a bit a byte again.
            let ri = dr;
            jam |= gate & !zwj & !ri & !(prep | dp);
            {
                const ODD: u64 = 0xAAAA_AAAA_AAAA_AAAA;
                let r = _pext_u64(ri, starts);
                let first = r & !seen.odd;
                let y = (((first << 1) | ODD).wrapping_sub(first)) ^ ODD;
                join |= _pdep_u64((y ^ (r | seen.odd)) & r, starts);
                seen.odd = (y & r) >> (starts.count_ones() - 1) & 1;
            }
        }
        // A conjunct: a linker, marks a conjunct may have, a consonant: no boundary before the consonant. The
        // linker's and the marks' bytes are one run of bytes to pass; an addition passes it and lands after.
        if (eq0 != 0 && seen.a.indic) | (eq1 != 0 && seen.b.indic) | indic | (dl | dc != 0) | seen.armed {
            let lnk = ask!(LNK) | dl;
            let pass = !starts | lnk | ask!(IEXT) | di;
            let (a, d1) = lnk.overflowing_add(pass);
            let (a, d2) = a.overflowing_add(seen.armed as u64);
            seen.armed = d1 | d2;
            join |= a & !pass & (ask!(CONS) | dc);
        }
        // Pictograph, Extend, ZWJ, pictograph: no boundary before the second. What stands before the Extend is
        // the last code point before the ZWJ that is not Extend: the highest bit under the ZWJ's, and one
        // count of zeros finds it. Then two code points are asked whether they are pictographs.
        if zwj != 0 {
            let gx = ask!(GEXT) | dg;
            let stop = starts & !gx;
            // Which code points are pictographs, all of the chunk at once. Of the two pages that have them a
            // block's byte gives its row, the row and three bits of the last byte a byte, three more a bit.
            let at = |t: &[u8], i: usize| _mm512_loadu_si512(t.as_ptr().add(64 * i).cast());
            let (e2, f0) = (_mm512_cmpeq_epi8_mask(v0, b(0xE2)), _mm512_cmpeq_epi8_mask(v0, b(0xF0)));
            let v3 = ld(3);
            let (blk, lst) = (_mm512_mask_blend_epi8(f0, v1, v2), _mm512_mask_blend_epi8(f0, v2, v3));
            let blk = _mm512_and_si512(blk, low);
            let blk = _mm512_mask_add_epi8(blk, f0, blk, b(0x40));
            let (base, sel) = (_mm512_permutex2var_epi8(at(&k.t.pict_a, 0), blk, at(&k.t.pict_a, 1)), _mm512_permutex2var_epi8(at(&k.t.pict_b, 0), blk, at(&k.t.pict_b, 1)));
            let idx = _mm512_or_si512(base, _mm512_and_si512(_mm512_srli_epi16(lst, 3), b(7)));
            let row = _mm512_permutex2var_epi8(at(&k.t.pict_rows, 0), idx, at(&k.t.pict_rows, 1));
            let row = _mm512_mask_mov_epi8(row, _mm512_movepi8_mask(sel) as u64, _mm512_permutex2var_epi8(at(&k.t.pict_rows, 2), idx, at(&k.t.pict_rows, 3)));
            let row = _mm512_mask_mov_epi8(row, _mm512_test_epi8_mask(sel, b(0x40)), _mm512_permutex2var_epi8(at(&k.t.pict_rows, 4), idx, at(&k.t.pict_rows, 5)));
            let bit = _mm512_shuffle_epi8(_mm512_set1_epi64(0x8040_2010_0804_0201u64 as i64), _mm512_and_si512(lst, b(7)));
            let mut pict = _mm512_mask_test_epi8_mask(e2 | _mm512_mask_cmpeq_epi8_mask(f0, v1, b(0x9F)), row, bit);
            // The six that live elsewhere: U+A9, U+AE, U+3030, U+303D, U+3297, U+3299.
            let (c2, e3) = (_mm512_cmpeq_epi8_mask(v0, b(0xC2)), _mm512_cmpeq_epi8_mask(v0, b(0xE3)));
            if c2 | e3 != 0 {
                let eq = |m: u64, v: __m512i, x: u8| _mm512_mask_cmpeq_epi8_mask(m, v, b(x));
                let (p, q) = (eq(e3, v1, 0x80), eq(e3, v1, 0x8A));
                pict |= eq(c2, v1, 0xA9) | eq(c2, v1, 0xAE) | eq(p, v2, 0xB0) | eq(p, v2, 0xBD) | eq(q, v2, 0x97) | eq(q, v2, 0x99);
            }
            // Pictograph, Extend, ZWJ, pictograph: no boundary before the second. The pictograph's bytes and
            // the Extend are one run of bytes to pass; an addition passes it, and where it lands on a ZWJ, the
            // code point three bytes on is asked.
            let run = !starts | gx | pict;
            let t = pict.wrapping_add(run) & !run & zwj;
            join |= (t << 3) & pict;
            // What that does not see: a ZWJ with nothing before it in the chunk but Extend, and one whose
            // next code point is in the next chunk. Those one by one: scan-cut, what stands before the Extend
            // is the highest bit under the ZWJ's. (The ZWJ is itself the lowest of what is no Extend, or under it.)
            let mut zwj = zwj & (stop ^ stop.wrapping_sub(1) | 7 << 61);
            while zwj != 0 {
                let i = zwj.trailing_zeros() as usize; zwj &= zwj - 1;
                let under = stop & ((1u64 << i) - 1);
                let c = if under != 0 { decode(p.add(63 - under.leading_zeros() as usize)) } else {
                    let mut q = p.add(i);
                    // Not past the start of the text: what is before it is not the text's.
                    loop { if q <= k.start { break 0; } q = back(q); let c = decode(q); if !has(&k.t.cp_gext, c) { break c; } }
                };
                if has(&k.t.cp_pict, c) & has(&k.t.cp_pict, decode(p.add(i + 3))) { if i + 3 < 64 { join |= 1 << (i + 3); } else { seen.join |= 1 << (i + 3 - 64); } }
            }
        }
        let mut gone = stick;
        {
            // After an ASCII control a mark does not stick: a byte under 0x20, or 0x7F.
            let ctrl = _mm512_min_epu8(_mm512_and_si512(before, b(0xE0)), _mm512_xor_si512(before, b(0x7F)));
            gone &= !_mm512_mask_testn_epi8_mask(stick, ctrl, b(0xFF));
        }
        // Nor after a control that is not ASCII. The control's bytes are a run to pass: an addition passes
        // it and lands on the code point after, and what it carries out of the chunk the next chunk adds.
        // Controls one after another are one run, and each adds its own bit: the bits that fall inside the
        // run are not what is asked.
        let (nctl, prep) = (nctl | dx, prep | dp);
        if (nctl != 0) | seen.ctl {
            let pass = !starts | nctl;
            let (a, d1) = nctl.overflowing_add(pass);
            let (a, d2) = a.overflowing_add(seen.ctl as u64);
            seen.ctl = d1 | d2;
            // The chunk that is handed a control is not the filter's: said where the filter looks anyway.
            if seen.ctl && seen.until < p.add(128) { seen.until = p.add(128); }
            gone &= !(a & !pass);
        }
        // After Prepend there is no boundary, but before a control. A bit a code point, the bits moved up
        // by one, a bit a byte again; the last code point's bit is the next chunk's first.
        if (prep != 0) | seen.pre {
            let r = _pext_u64(prep, starts);
            let after = _pdep_u64(r << 1 | seen.pre as u64, starts);
            seen.pre = r >> (starts.count_ones() - 1) & 1 == 1;
            if seen.pre && seen.until < p.add(128) { seen.until = p.add(128); }
            let ascii = _mm512_cmplt_epu8_mask(v0, b(0x20)) | _mm512_cmpeq_epi8_mask(v0, b(0x7F));
            join |= after & !(ascii | nctl);
        }
        // The first code point of the chunk, a mark, after a control that is not ASCII and that began in a chunk gone
        // the fast way: nobody saw the control.
        if seen.prev { let first = starts & starts.wrapping_neg(); if stick & first != 0 && has(&k.t.cp_ctrl, decode(back(p.add(first.trailing_zeros() as usize)))) { gone &= !first; } }
        // Hangul. The classes from the bytes, of the code points that start here and of the ones three
        // bytes back; the right one starts where the left one ends, or a phase on.
        if (jam != 0) | seen.jam {
            let classes = |a0: __m512i, a1: __m512i, a2: __m512i| {
                let eq = |m: u64, v: __m512i, x: u8| _mm512_mask_cmpeq_epi8_mask(m, v, b(x));
                let within = |m: u64, v: __m512i, lo: u8, hi: u8| _mm512_mask_cmple_epu8_mask(_mm512_mask_cmpge_epu8_mask(m, v, b(lo)), v, b(hi));
                // Three bytes of a code point, and the low byte of its number.
                let three = _mm512_cmplt_epi8_mask(a1, b(0xC0)) & _mm512_cmplt_epi8_mask(a2, b(0xC0));
                let low = _mm512_or_si512(_mm512_and_si512(_mm512_slli_epi16(a1, 6), b(0xC0)), _mm512_and_si512(a2, b(0x3F)));
                // U+1100..11FF, U+A960..A97C, U+D780..D7FF.
                let (e1, ea, ed) = (eq(eq(three, a0, 0xE1), _mm512_and_si512(a1, b(0xFC)), 0x84), eq(eq(three, a0, 0xEA), a1, 0xA5), eq(eq(three, a0, 0xED), _mm512_and_si512(a1, b(0xFE)), 0x9E));
                let l = within(e1, low, 0x00, 0x5F) | within(ea, a2, 0xA0, 0xBC);
                let v = within(e1, low, 0x60, 0xA7) | within(ed, low, 0xB0, 0xC6);
                let t = within(e1, low, 0xA8, 0xFF) | within(ed, low, 0xCB, 0xFB);
                // U+AC00..D7A3, and which of them are LV.
                let d = eq(three, a0, 0xED);
                let syl = _mm512_mask_cmpge_epu8_mask(eq(three, a0, 0xEA), a1, b(0xB0)) | eq(three, a0, 0xEB) | eq(three, a0, 0xEC) | _mm512_mask_cmplt_epu8_mask(d, a1, b(0x9E)) | within(eq(d, a1, 0x9E), a2, 0x80, 0xA3);
                let sum = _mm512_add_epi8(_mm512_and_si512(a0, b(0x0F)), _mm512_and_si512(a1, b(0x3F)));
                let asks = _mm512_permutex2var_epi8(_mm512_loadu_si512(LV_SUM.as_ptr().cast()), sum, _mm512_loadu_si512(LV_SUM.as_ptr().add(64).cast()));
                let has = _mm512_permutexvar_epi8(a2, _mm512_loadu_si512(LV_LAST.as_ptr().cast()));
                let lv = _mm512_mask_test_epi8_mask(syl, asks, has);
                (l, v, t, lv, syl & !lv)
            };
            let (l, v, t, lv, lvt) = classes(v0, v1, v2);
            let (pl, pv, pt, plv, plvt) = classes(ld(-3), ld(-2), before);
            join |= (pl & (l | v | lv | lvt)) | ((pv | plv) & (v | t)) | ((pt | plvt) & t);
            // The vowels of four bytes, one by one: the code point before, and the one after.
            let mut four = jam & f0;
            while four != 0 {
                let i = four.trailing_zeros() as usize; four &= four - 1;
                let q = p.add(i);
                if q > k.start && hangul(decode(back(q))).is_some_and(|(_, end)| end <= 1) { join |= 1 << i; }
                if hangul(decode(q.add(4))).is_some_and(|(start, _)| start >= 1) { if i + 4 < 64 { join |= 1 << (i + 4); } else { seen.join |= 1 << (i + 4 - 64); } }
            }
            // A chunk that ends with a jamo: the next chunk is not the filter's.
            seen.jam = (l | v | t) >> 61 != 0;
            if seen.jam && seen.until < p.add(128) { seen.until = p.add(128); }
        }
        starts & !gone & !crlf & !join
    }
}

/// The code points the filter stopped, less those of the leads of [`crate::filter::TOLD`] that it stopped
/// for nothing: of such a lead the code points the rules look at are two runs, written out here, and the
/// interval is the one that reaches over both and the Arabic digits or the comma between them.
/// Asked of a chunk the filter stopped and of no other: a compare more in every chunk costs a text of
/// English a tenth of its speed, and here it costs a text of Kurdish nothing it had.
#[inline(always)]
unsafe fn precise(stops: u64, v0: __m512i, v1: __m512i) -> u64 {
    const { assert!(matches!(crate::filter::TOLD, [(0xD8, [0x80, 0x85], [0x90, 0x9A]), (0xD9, [0xB0, 0xB0], [0x8B, 0x9F])])) };
    unsafe {
        let b = |x: u8| _mm512_set1_epi8(x as i8);
        let either = _mm512_mask_cmpeq_epi8_mask(stops, _mm512_and_si512(v0, b(0xFE)), b(0xD8));
        if either == 0 { return stops; }
        let first = _mm512_mask_cmpeq_epi8_mask(either, v0, b(0xD8));
        let within = |m: u64, lo: u8, hi: u8| _mm512_mask_cmple_epu8_mask(_mm512_mask_cmpge_epu8_mask(m, v1, b(lo)), v1, b(hi));
        let real = _mm512_mask_cmplt_epu8_mask(first, v1, b(0x86)) | within(first, 0x90, 0x9A) | _mm512_mask_cmpeq_epi8_mask(either & !first, v1, b(0xB0)) | within(either & !first, 0x8B, 0x9F);
        stops & !(either & !real)
    }
}

/// The code points the filter stopped in a chunk, asked one by one: the marks among them that stick, or
/// nothing where one of them is more than a mark, a linker or a jamo or what else the gate is for. A mark
/// after a control does not stick, which is asked of the code point before it. Inlined: a call would have
/// the chunk put away all it keeps in vector registers, which costs a text of Arabic more than half of
/// what this way gains it.
#[inline(always)]
unsafe fn sparse(k: &K, p: *const u8, stops: u64) -> Option<u64> {
    unsafe {
        let (mut left, mut gone) = (stops, 0u64);
        while left != 0 {
            let i = left.trailing_zeros() as usize;
            left &= left - 1;
            let (s, x) = slot_at(k, p, i);
            let byte = *k.t.props.get_unchecked(s).get_unchecked(x as usize);
            if byte & (GATE | LNK | CTRL | DEEP) != 0 { return None; }
            if byte & STICK == 0 { continue; }
            let q = p.add(i);
            // The first of the text has nothing before it, and starts a cluster whatever it is.
            if q > k.start {
                let c = decode(back(q));
                if !(c < 0x20 || c == 0x7F || has(&k.t.cp_ctrl, c)) { gone |= 1 << i; }
            }
        }
        Some(gone)
    }
}

/// The most code points the filter may stop in a chunk for them to be asked one by one.
const SPARSE: u32 = 4;

/// A chunk. Emoji come into a text by three leads, and what asks for their ways is told by the bytes as they
/// are: a lead of four bytes, or a ZWJ, E2 80 8D. So the one branch that the text decides has its answer
/// before any table is asked: a wrong guess costs little. What is left here is two blocks
/// last seen and nothing of the emoji.
#[inline(always)]
unsafe fn chunk(k: &K, seen: &mut Seen, p: *const u8) -> u64 {
    unsafe {
        let ld = |d: isize| _mm512_loadu_si512(p.offset(d).cast());
        let (before, v0) = (ld(-1), ld(0));
        let b = |x: u8| _mm512_set1_epi8(x as i8);
        let crlf = _mm512_testn_epi8_mask(_mm512_or_si512(_mm512_xor_si512(before, b(13)), _mm512_xor_si512(v0, b(10))), b(0xFF));
        let carried = core::mem::take(&mut seen.join);
        // The fast way: a chunk where nothing sticks and nothing needs a partner has its boundaries at the
        // starts of its code points. A control is no matter of it: around one there is a boundary anyway.
        let prev = core::mem::take(&mut seen.fast);
        // The key's slot and whose it is: asked once, for the filter and for the rows after it.
        let (v1, v2) = (ld(1), ld(2));
        let two = _mm512_cmplt_epu8_mask(v0, b(0xE0));
        let g = _mm512_permutexvar_epi8(v0, k.g);
        let slot = _mm512_and_si512(_mm512_mask_add_epi8(g, !two, g, v1), b(0x7F));
        let last = _mm512_mask_blend_epi8(two, v2, v1);
        let whose = _mm512_xor_si512(_mm512_permutex2var_epi8(k.v[0], slot, k.v[1]), v0);
        // A text that the filter does not let through is not asked every chunk. A chunk that fails soon after
        // the last wait makes the next wait twice as long; one that fails after a long run let through, none.
        // Kept by the place in the text, so that a chunk let through writes nothing.
        if !seen.armed && p >= seen.until {
            // The filter: the slot says an interval of the next byte too. A byte of the answer is zero where
            // a code point may be one that sticks: what is over the interval's length by a saturating
            // subtraction, and with it the slot's owner xor the lead.
            let at = |t: &[__m512i; 2]| _mm512_permutex2var_epi8(t[0], slot, t[1]);
            let out = _mm512_or_si512(_mm512_subs_epu8(_mm512_sub_epi8(last, at(&k.lo)), at(&k.len)), whose);
            // The answer a bit a byte: the code points stopped, and not only whether there is one.
            let stops = _mm512_testn_epi8_mask(out, b(0xFF));
            if stops == 0 {
                seen.odd = 0; seen.fast = true;
                return _mm512_cmpgt_epi8_mask(v0, b(0xBF)) & !crlf & !carried;
            }
            // A few stopped, and each a mark that sticks and no more than that: a mark or two in a line of
            // Arabic. Their boundaries are taken away and the chunk is as one let through, whatever blocks
            // it has: nothing here is kept from chunk to chunk, and no chunk that needs what is kept comes
            // here. More than a few may be the digits that the interval of an Arabic lead reaches over,
            // a table of numbers in Kurdish: asked again by the bytes, and then there are few or none.
            let stops = if stops.count_ones() <= SPARSE { stops } else { precise(stops, v0, v1) };
            if stops.count_ones() <= SPARSE {
                if let Some(gone) = sparse(k, p, stops) {
                    seen.odd = 0; seen.fast = true;
                    return _mm512_cmpgt_epi8_mask(v0, b(0xBF)) & !gone & !crlf & !carried;
                }
            }
            seen.step = if (p as usize).wrapping_sub(seen.until as usize) < 64 * 4 { (2 * seen.step + 1).min(255) } else { 0 };
            seen.until = p.add(64 + 64 * seen.step);
        }
        seen.prev = prev;
        let z = _mm512_ternarylogic_epi64(_mm512_xor_si512(v0, b(0xE2)), _mm512_xor_si512(v1, b(0x80)), _mm512_xor_si512(v2, b(0x8D)), 0xFE);
        let emo = _mm512_testn_epi8_mask(_mm512_min_epu8(z, _mm512_andnot_si512(v0, b(0xF0))), b(0xFF)) != 0;
        if emo | seen.ctl | seen.pre | seen.jam { return whole(k, seen, p, carried); }
        let live = _mm512_testn_epi8_mask(whose, b(0xFF));
        let mut eq0 = _mm512_mask_cmpeq_epi8_mask(live, slot, seen.a.slot);
        let mut eq1 = _mm512_mask_cmpeq_epi8_mask(live, slot, seen.b.slot);
        let mut left = live & !(eq0 | eq1);
        if left != 0 {
            // A block not seen takes the place of the one this chunk has not used; a second likewise. A third
            // block in the chunk is the whole chunk's matter.
            if eq0 == 0 {
                seen.a = Block::of(k, slot_at(k, p, left.trailing_zeros() as usize).0);
                eq0 = _mm512_mask_cmpeq_epi8_mask(live, slot, seen.a.slot); left &= !eq0;
            }
            if left != 0 && eq1 == 0 {
                seen.b = Block::of(k, slot_at(k, p, left.trailing_zeros() as usize).0);
                eq1 = _mm512_mask_cmpeq_epi8_mask(live, slot, seen.b.slot); left &= !eq1;
            }
            if left != 0 { return whole(k, seen, p, carried); }
        }
        macro_rules! ask { ($r:expr) => { { let r = ($r as u8).trailing_zeros() as usize; _mm512_mask_bitshuffle_epi64_mask(eq0, seen.a.row[r], last) | _mm512_mask_bitshuffle_epi64_mask(eq1, seen.b.row[r], last) } } }
        // With no emoji the gate is a jamo, Prepend or a control: seldom, and the whole chunk's matter.
        let (stick, gate) = (ask!(STICK), ask!(GATE));
        if gate != 0 { return whole(k, seen, p, carried); }
        seen.odd = 0;
        let starts = _mm512_cmpgt_epi8_mask(v0, b(0xBF));
        let mut join = carried;
        // Whether the conjuncts are asked is the block's matter and not the chunk's: a chunk of a script with
        // conjuncts that happens to have none of its letters would be a wrong guess every time. A block with
        // conjuncts that the text has left is let go: its slot alone, which no code point has then.
        if seen.a.indic | seen.b.indic | seen.armed {
            if seen.a.indic { seen.a.idle = if eq0 != 0 { 0 } else { seen.a.idle + 1 }; if seen.a.idle == 8 { seen.a.slot = b(0xFF); seen.a.indic = false; } }
            if seen.b.indic { seen.b.idle = if eq1 != 0 { 0 } else { seen.b.idle + 1 }; if seen.b.idle == 8 { seen.b.slot = b(0xFF); seen.b.indic = false; } }
            let lnk = ask!(LNK);
            let pass = !starts | lnk | ask!(IEXT);
            let (a, d1) = lnk.overflowing_add(pass);
            let (a, d2) = a.overflowing_add(seen.armed as u64);
            seen.armed = d1 | d2;
            join |= a & !pass & ask!(CONS);
        }
        let mut gone = stick;
        // After an ASCII control a mark does not stick. Asked always: a branch on whether the chunk has a
        // mark is a wrong guess every other chunk in Thai or Tamil.
        {
            let ctrl = _mm512_min_epu8(_mm512_and_si512(before, b(0xE0)), _mm512_xor_si512(before, b(0x7F)));
            gone &= !_mm512_mask_testn_epi8_mask(stick, ctrl, b(0xFF));
        }
        // The first code point of the chunk, a mark, after a control that is not ASCII and that began in a chunk gone
        // the fast way: nobody saw the control.
        if prev { let first = starts & starts.wrapping_neg(); if stick & first != 0 && has(&k.t.cp_ctrl, decode(back(p.add(first.trailing_zeros() as usize)))) { gone &= !first; } }
        starts & !gone & !crlf & !join
    }
}


/// The boundaries of the chunks `0..chunks` of the text at `buf[before..]`, a bit a byte into `bounds`.
///
/// Reads 4 bytes before the text and, after the last chunk, 8 bytes. What the bytes before the text
/// are matters to the bit of byte 0 alone.
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512bitalg,bmi1,bmi2,popcnt,lzcnt")]
pub unsafe fn kernel(t: &Tables, buf: &[u8], before: usize, chunks: usize, bounds: &mut [u64]) {
    assert!(before >= 4 && buf.len() >= before + 64 * chunks + 8 && bounds.len() >= chunks);
    unsafe {
        let two = |a: &[u8; 128]| [_mm512_loadu_si512(a.as_ptr().cast()), _mm512_loadu_si512(a.as_ptr().add(64).cast())];
        let k = K { t, start: buf.as_ptr().add(before), lo: two(&t.lo), len: two(&t.len), g: _mm512_loadu_si512(t.g.as_ptr().cast()), v: two(&t.v) };
        let none = Block { slot: _mm512_set1_epi8(-1), props: _mm512_setzero_si512(), row: [_mm512_setzero_si512(); 5], indic: false, idle: 0 };
        let mut seen = Seen { a: none, b: none, armed: false, join: 0, odd: 0, ctl: false, pre: false, jam: false, fast: false, prev: false, until: core::ptr::null(), step: 0 };
        let text = buf.as_ptr().add(before);
        for (c, out) in bounds.iter_mut().enumerate().take(chunks) { *out = chunk(&k, &mut seen, text.add(64 * c)); }
    }
}

/// The boundaries of `len` bytes of the text at `buf[before..]`, written `shift` bits up into `bounds`
/// (`shift` in `1..64`), with bits past `shift + len` zeroed; returns how many bits are set.
///
/// Initializes every word of `bounds`. Reads 4 bytes before the text and, after the last chunk, 8 bytes.
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512bitalg,bmi1,bmi2,popcnt,lzcnt")]
pub(crate) unsafe fn kernel_shifted(
    t: &Tables,
    buf: &[u8],
    before: usize,
    len: usize,
    shift: usize,
    bounds: &mut [core::mem::MaybeUninit<u64>],
) -> usize {
    let chunks = len.div_ceil(64);
    assert!(
        len > 0
            && (1..64).contains(&shift)
            && before >= 4
            && buf.len() >= before + 64 * chunks + 8
            && bounds.len() >= (shift + len).div_ceil(64)
    );
    unsafe {
        let two = |a: &[u8; 128]| [_mm512_loadu_si512(a.as_ptr().cast()), _mm512_loadu_si512(a.as_ptr().add(64).cast())];
        let k = K { t, start: buf.as_ptr().add(before), lo: two(&t.lo), len: two(&t.len), g: _mm512_loadu_si512(t.g.as_ptr().cast()), v: two(&t.v) };
        let none = Block { slot: _mm512_set1_epi8(-1), props: _mm512_setzero_si512(), row: [_mm512_setzero_si512(); 5], indic: false, idle: 0 };
        let mut seen = Seen { a: none, b: none, armed: false, join: 0, odd: 0, ctl: false, pre: false, jam: false, fast: false, prev: false, until: core::ptr::null(), step: 0 };
        let text = buf.as_ptr().add(before);
        let rshift = 64 - shift;
        let (mut carry, mut last, mut count) = (0u64, 0u64, 0usize);
        for (c, slot) in bounds[..chunks].iter_mut().enumerate() {
            let raw = chunk(&k, &mut seen, text.add(64 * c));
            last = (raw << shift) | carry;
            slot.write(last);
            count += last.count_ones() as usize;
            carry = raw >> rshift;
        }
        let end = shift + len;
        if end <= 64 * chunks {
            if end % 64 != 0 {
                let masked = last & ((1u64 << (end % 64)) - 1);
                bounds[chunks - 1].write(masked);
                count = count - last.count_ones() as usize + masked.count_ones() as usize;
            }
            bounds[chunks..].fill(core::mem::MaybeUninit::new(0));
        } else {
            let tail = carry & ((1u64 << (end - 64 * chunks)) - 1);
            bounds[chunks].write(tail);
            count += tail.count_ones() as usize;
            bounds[chunks + 1..].fill(core::mem::MaybeUninit::new(0));
        }
        count
    }
}

/// The bitmap of a short text where the filter lets every chunk of it through, which is most short texts
/// that are not ASCII: the filter of `chunk` alone, with none of what a pass keeps from chunk to chunk made
/// for it, and the text read where it lies. A byte the text has not is not read: the load is masked, and it
/// is zero. Nothing where it lets the text through. Where the filter stops, what the caller picks its way
/// by: how many code points of four bytes the text has, the byte of the first code point stopped, and how
/// many are stopped; and then `bounds` are the starts of the code points, which are the clusters' up to the
/// first stop and no further. Once more than `enough` are stopped they are counted no more. The bits past
/// the text are not to be used.
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512bitalg,bmi1,bmi2,popcnt,lzcnt")]
pub unsafe fn calm(t: &Tables, text: &[u8], enough: usize, bounds: &mut [u64]) -> Option<(usize, usize, usize)> {
    assert!(bounds.len() >= text.len().div_ceil(64));
    unsafe {
        // The 64 bytes from byte `at` of the text, which may be before its start or past its end.
        let from = |at: isize| {
            let (lo, hi) = ((-at).clamp(0, 64), (text.len() as isize - at).clamp(0, 64));
            let mask = if hi > lo { (!0u64 >> (64 - (hi - lo))) << lo } else { 0 };
            _mm512_maskz_loadu_epi8(mask, text.as_ptr().wrapping_offset(at).cast())
        };
        let b = |x: u8| _mm512_set1_epi8(x as i8);
        let two = |a: &[u8; 128]| [_mm512_loadu_si512(a.as_ptr().cast()), _mm512_loadu_si512(a.as_ptr().add(64).cast())];
        let (g, v, lo, len) = (_mm512_loadu_si512(t.g.as_ptr().cast()), two(&t.v), two(&t.lo), two(&t.len));
        // A chunk asked: the code points stopped, a bit at the lead, and the starts of its code points.
        let ask = |c: usize| {
            let at = 64 * c as isize;
            let (before, v0, v1, v2) = (from(at - 1), from(at), from(at + 1), from(at + 2));
            let lead = _mm512_cmplt_epu8_mask(v0, b(0xE0));
            let key = _mm512_permutexvar_epi8(v0, g);
            let slot = _mm512_and_si512(_mm512_mask_add_epi8(key, !lead, key, v1), b(0x7F));
            let last = _mm512_mask_blend_epi8(lead, v2, v1);
            let of = |t: &[__m512i; 2]| _mm512_permutex2var_epi8(t[0], slot, t[1]);
            let stopped = _mm512_or_si512(_mm512_subs_epu8(_mm512_sub_epi8(last, of(&lo)), of(&len)), _mm512_xor_si512(of(&v), v0));
            let crlf = _mm512_testn_epi8_mask(_mm512_or_si512(_mm512_xor_si512(before, b(13)), _mm512_xor_si512(v0, b(10))), b(0xFF));
            (_mm512_testn_epi8_mask(stopped, b(0xFF)), _mm512_cmpgt_epi8_mask(v0, b(0xBF)) & !crlf)
        };
        let chunks = text.len().div_ceil(64);
        for c in 0..chunks {
            let (stops, starts) = ask(c);
            bounds[c] = starts;
            if stops != 0 {
                // The answer is a bit a byte already: where the first is, and not only that there is one. And
                // how many, of this chunk and of those after it while the caller still asks.
                let mut count = stops.count_ones() as usize;
                for c in c + 1..chunks {
                    if count > enough { break; }
                    count += ask(c).0.count_ones() as usize;
                }
                let fours = (0..chunks).map(|c| _mm512_cmpge_epu8_mask(from(64 * c as isize), b(0xF0)).count_ones() as usize).sum();
                return Some((fours, 64 * c + stops.trailing_zeros() as usize, count));
            }
        }
        None
    }
}

/// Where the filter stops a text: a bit at the lead of every code point that may be one the rules look at,
/// a word of `stops` a chunk. What [`calm`] asks, and the answer kept: a chunk with no bit is one it lets
/// through. A chunk in the middle of the text is read where it lies, and one at its end by a masked load.
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512bitalg,bmi1,bmi2,popcnt,lzcnt")]
pub unsafe fn stops(t: &Tables, text: &[u8], stops: &mut [u64]) {
    assert!(stops.len() >= text.len().div_ceil(64));
    unsafe {
        let b = |x: u8| _mm512_set1_epi8(x as i8);
        let two = |a: &[u8; 128]| [_mm512_loadu_si512(a.as_ptr().cast()), _mm512_loadu_si512(a.as_ptr().add(64).cast())];
        let (g, v, lo, len) = (_mm512_loadu_si512(t.g.as_ptr().cast()), two(&t.v), two(&t.lo), two(&t.len));
        for (c, out) in stops.iter_mut().enumerate().take(text.len().div_ceil(64)) {
            let at = 64 * c;
            let from = |d: usize| {
                if at + d + 64 <= text.len() { return _mm512_loadu_si512(text.as_ptr().add(at + d).cast()); }
                let left = text.len().saturating_sub(at + d);
                _mm512_maskz_loadu_epi8(if left == 0 { 0 } else { !0u64 >> (64 - left) }, text.as_ptr().wrapping_add(at + d).cast())
            };
            let (v0, v1, v2) = (from(0), from(1), from(2));
            let lead = _mm512_cmplt_epu8_mask(v0, b(0xE0));
            let key = _mm512_permutexvar_epi8(v0, g);
            let slot = _mm512_and_si512(_mm512_mask_add_epi8(key, !lead, key, v1), b(0x7F));
            let last = _mm512_mask_blend_epi8(lead, v2, v1);
            let of = |t: &[__m512i; 2]| _mm512_permutex2var_epi8(t[0], slot, t[1]);
            let stopped = _mm512_or_si512(_mm512_subs_epu8(_mm512_sub_epi8(last, of(&lo)), of(&len)), _mm512_xor_si512(of(&v), v0));
            *out = _mm512_testn_epi8_mask(stopped, b(0xFF));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every code point alone and after a letter, a mark and a space, against the rules as a machine.
    #[test]
    fn every_code_point_in_four_places() {
        if !(is_x86_feature_detected!("avx512vbmi") && is_x86_feature_detected!("avx512bitalg") && is_x86_feature_detected!("bmi2")) { return; }
        let p = crate::ucd::props();
        let t = Tables::new(&p);
        let mut text = String::new();
        for c in (0x80..0x110000u32).filter_map(char::from_u32) {
            for lead in ["a", "\u{301}", " ", ""] { text.push_str(lead); text.push(c); }
            text.push('.');
        }
        let chunks = text.len().div_ceil(64);
        let mut buf = vec![0u8; 4];
        buf.extend_from_slice(text.as_bytes());
        buf.resize(4 + 64 * chunks + 128, 0);
        let mut bounds = vec![0u64; chunks];
        unsafe { kernel(&t, &buf, 4, chunks, &mut bounds) };
        let syms: Vec<Sym> = text.chars().map(|c| p[c as usize]).collect();
        for ((i, ch), want) in text.char_indices().zip(crate::ucd::automaton_breaks(&syms)) {
            assert_eq!(bounds[i / 64] >> (i % 64) & 1 == 1, want, "U+{:04X} at byte {i}", ch as u32);
        }
    }
}
