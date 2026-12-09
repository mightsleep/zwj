//! The second pass on byte lanes: a word of 64 classes in, the breaks
//! before them out. Three lookups of the class, one of them read a lane
//! late, and the scans of `hakmem::Bits` where a word needs them.
//!
//! The pairwise rules (GB3 to GB9b) are a table of prev by cur, and the
//! table is six rectangles: a rule is a set of classes before and a set
//! after. So a class has a byte of the rules it can stand before in and
//! a byte of those it can stand after in, and two classes join where the
//! bytes meet. No bit of a table is picked out by data, which is the one
//! thing byte lanes do not do.

use hakmem::Lanes;
use hakmem::isa::Isa;

use hakmem::Bits;

/// The class before the first code point of a text.
pub const SOT: u8 = 19;

/// Per class id: the pairwise rules it is the left side of, those it is
/// the right side of, and the scan classes it is in.
pub struct Classes { pub before: [u8; 64], pub after: [u8; 64], pub sets: [u8; 64] }

/// Bits of `Classes::sets`.
pub const RI: u8 = 1 << 0;
pub const PICT: u8 = 1 << 1;
pub const EXT: u8 = 1 << 2;
pub const ZWJ: u8 = 1 << 3;
pub const LNK: u8 = 1 << 4;
pub const IEXT: u8 = 1 << 5;
pub const CONS: u8 = 1 << 6;

/// From the class names of the tables, "GCB pict InCB" a line.
pub fn classes(names: &[String]) -> Classes {
    assert!(names.len() <= SOT as usize);
    let mut c = Classes { before: [0; 64], after: [0; 64], sets: [0; 64] };
    for (id, line) in names.iter().enumerate() {
        let f: Vec<&str> = line.split(' ').collect();
        let (g, pict, incb) = (f[0], f[1] == "1", f[2]);
        let ctl = matches!(g, "CR" | "LF" | "Control");
        let rules: [(bool, bool); 6] = [
            (g == "CR", g == "LF"),                                              // GB3
            (g == "L", matches!(g, "L" | "V" | "LV" | "LVT")),                   // GB6
            (matches!(g, "LV" | "V"), matches!(g, "V" | "T")),                   // GB7
            (matches!(g, "LVT" | "T"), g == "T"),                                // GB8
            (!ctl, matches!(g, "Extend" | "ZWJ" | "SpacingMark")),               // GB9, GB9a
            (g == "Prepend", !ctl),                                              // GB9b
        ];
        for (r, (b, a)) in rules.into_iter().enumerate() {
            c.before[id] |= (b as u8) << r;
            c.after[id] |= (a as u8) << r;
        }
        let sets = [(RI, g == "Regional_Indicator"), (PICT, pict), (EXT, g == "Extend"), (ZWJ, g == "ZWJ"),
            (LNK, incb == "Linker"), (IEXT, incb == "Extend"), (CONS, incb == "Consonant")];
        c.sets[id] = sets.into_iter().filter(|s| s.1).fold(0, |a, s| a | s.0);
    }
    c
}

/// What a word hands the next.
#[derive(Default)]
struct Carry { ri: bool, pict: bool, lnk: bool, emo: bool, c_emo: bool, c_lnk: bool }

impl Carry {
    fn any(&self) -> bool { self.ri | self.pict | self.lnk | self.emo | self.c_emo | self.c_lnk }
}

/// The lanes of `v` with every bit of `bits` set.
#[inline(always)]
fn plane<B: Lanes<Bitmask = u64>>(v: B, bits: u8) -> u64 {
    let b = B::splat(v.isa(), bits);
    v.and(b).cmp_eq(b).to_bitmask()
}

/// The breaks before the `n` code points whose classes are `cps[..n]`,
/// a bit a code point, into `brk`. `prev` is the class before the first
/// and becomes the last. `cps` is readable to the next multiple of 64;
/// `fast` counts the words that needed no scan.
#[inline(always)]
pub fn breaks<I: Isa>(cpu: I, q: &Classes, cps: &[u8], n: usize, brk: &mut [u64], fast: &mut u64, prev: &mut u8) {
    let (before, after, sets) = (I::U8x64::load(cpu, &q.before), I::U8x64::load(cpu, &q.after), I::U8x64::load(cpu, &q.sets));
    let zero = I::U8x64::zero(cpu);
    let mut left_before = I::U8x64::splat(cpu, q.before[*prev as usize]);
    // A text can be entered after a pictograph, or after a linker that is no mark: the two scans
    // that read the class before.
    let mut k = Carry { pict: q.sets[*prev as usize] & PICT != 0, lnk: q.sets[*prev as usize] & LNK != 0, ..Carry::default() };
    for (i, out) in brk.iter_mut().enumerate().take(n.div_ceil(64)) {
        let valid = if n - 64 * i >= 64 { !0u64 } else { (1u64 << (n - 64 * i)) - 1 };
        let cls = I::U8x64::load(cpu, &cps[64 * i..64 * i + 64]);
        // Two classes join where the rules of the left meet the rules of the right.
        let left = before.permute(cls);
        let pnb = !left_before.concat_shift(left, 63).and(after.permute(cls)).cmp_eq(zero).to_bitmask();
        left_before = left;
        let s = sets.permute(cls);
        let any = !s.cmp_eq(zero).to_bitmask() & valid;
        if any == 0 && !k.any() {
            *fast += 1;
            *out = !pnb;
            continue;
        }
        let set = |bits: u8| plane(s, bits) & valid;
        // No RI or Pict in the word and none carried in: only the conjunct scan is live.
        if !(k.ri | k.pict | k.emo | k.c_emo) && plane_any(s, RI | PICT) & valid == 0 {
            let lnk_land = set(LNK).delay(&mut k.lnk).scan_thru(set(IEXT), &mut k.c_lnk);
            *out = !(pnb | (lnk_land & set(CONS)));
            continue;
        }
        let (ri, pict, ext) = (set(RI), set(PICT), set(EXT));
        let emo_z = pict.delay(&mut k.pict).scan_thru(ext, &mut k.c_emo) & set(ZWJ);
        let lnk_land = set(LNK).delay(&mut k.lnk).scan_thru(set(IEXT), &mut k.c_lnk);
        *out = !(pnb | (lnk_land & set(CONS)) | (emo_z.delay(&mut k.emo) & pict) | ri.odd_in_runs(&mut k.ri));
    }
    if n > 0 { *prev = cps[n - 1]; }
}

/// The lanes of `v` with any bit of `bits` set.
#[inline(always)]
fn plane_any<B: Lanes<Bitmask = u64>>(v: B, bits: u8) -> u64 {
    !v.and(B::splat(v.isa(), bits)).cmp_eq(B::zero(v.isa())).to_bitmask()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A class of every kind the rules tell apart, named as the tables name them.
    fn names() -> Vec<String> {
        ["CR 0 None", "LF 0 None", "Control 0 None", "Extend 0 None", "Extend 0 Extend", "Extend 0 Linker", "ZWJ 0 Extend",
            "Regional_Indicator 0 None", "Prepend 0 None", "SpacingMark 0 None", "L 0 None", "V 0 None", "T 0 None", "LV 0 None",
            "LVT 0 None", "Other 0 None", "Other 1 None", "Other 0 Consonant", "Prepend 0 Consonant"].map(String::from).to_vec()
    }

    /// GB3 to GB9b as the standard orders them: the first rule that applies.
    fn joins(a: &str, c: &str) -> bool {
        let ctl = |x: &str| matches!(x, "CR" | "LF" | "Control");
        if a == "CR" && c == "LF" { return true; }
        if ctl(a) || ctl(c) { return false; }
        (a == "L" && matches!(c, "L" | "V" | "LV" | "LVT")) || (matches!(a, "LV" | "V") && matches!(c, "V" | "T"))
            || (matches!(a, "LVT" | "T") && c == "T") || matches!(c, "Extend" | "ZWJ" | "SpacingMark") || a == "Prepend"
    }

    #[test]
    fn six_rectangles_are_the_pair_table() {
        let n = names();
        let q = classes(&n);
        let g = |i: usize| n[i].split(' ').next().unwrap();
        for a in 0..n.len() {
            for c in 0..n.len() {
                assert_eq!(q.before[a] & q.after[c] != 0, joins(g(a), g(c)), "{} before {}", n[a], n[c]);
            }
            assert_eq!(q.before[SOT as usize] & q.after[a], 0, "the start of text before {}", n[a]);
        }
    }

    #[test]
    fn every_level_gives_the_same_breaks() {
        let q = classes(&names());
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        let mut rnd = |m: u64| { x ^= x << 13; x ^= x >> 7; x ^= x << 17; x % m };
        for len in [0usize, 1, 63, 64, 65, 200, 1000] {
            let mut cps = vec![0u8; len.next_multiple_of(64) + 64];
            // Runs, so that the scans have something to carry.
            let mut c = 0;
            for b in cps.iter_mut() { if rnd(3) == 0 { c = rnd(19) as u8 } *b = c; }
            let mut all = Vec::new();
            for level in hakmem::isa::available() {
                let (mut brk, mut prev) = (vec![0u64; len / 64 + 2], SOT);
                hakmem::dispatch!(level, |cpu| breaks(cpu, &q, &cps, len, &mut brk, &mut 0, &mut prev));
                if len % 64 != 0 { brk[len / 64] &= (1 << (len % 64)) - 1; }
                all.push((level, brk, prev));
            }
            for w in all.windows(2) { assert!(w[0].1 == w[1].1 && w[0].2 == w[1].2, "{:?} and {:?}, {len} code points", w[0].0, w[1].0); }
        }
    }
}
