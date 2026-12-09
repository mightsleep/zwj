//! The grapheme break formula over words of 64 code points:
//! the second pass, and the only one that knows the rules.

use crate::scan::{delay, runs_from, scan_thru};

/// Class masks of one word of 64 code points, bit i = code point i.
#[derive(Default, Clone, Copy)]
pub struct Masks { pub cr: u64, pub lf: u64, pub ctl: u64, pub ext: u64, pub zwj: u64, pub ri: u64, pub pre: u64, pub sm: u64, pub l: u64, pub v: u64, pub t: u64, pub lv: u64, pub lvt: u64, pub pict: u64, pub lnk: u64, pub cons: u64, pub iext: u64 }

/// What one word hands the next: the last bit of each stream that is
/// read one position later, and the carries of the three additions.
#[derive(Default, Clone, Copy)]
pub struct Carry {
    pub ri: bool, pub pict: bool, pub lnk: bool, pub cr: bool, pub ctl: bool, pub l: bool, pub lvv: bool, pub lvtt: bool, pub pre: bool, pub emo: bool,
    pub c_ri: bool, pub c_emo: bool, pub c_lnk: bool,
}

pub const EVEN: u64 = 0x5555_5555_5555_5555;

/// GB12 and GB13: the regional indicators that are the second of a pair,
/// the odd places of each run counted from zero. A run that begins on an
/// even position has its odd places on odd positions, and the runs that
/// begin on even positions are one addition.
#[inline(always)]
pub fn second_of_pair(ri: u64, last: &mut bool, carry: &mut bool) -> u64 {
    let first = ri & !delay(ri, last);
    ri & (runs_from(ri, first & EVEN, carry) ^ EVEN)
}

/// Break-before mask of one word. Three additions, the rest is bitwise.
pub fn breaks(m: &Masks, k: &mut Carry, first: bool) -> u64 {
    let ctl_any = m.cr | m.lf | m.ctl;
    // GB11: after Pict Extend*, the first non-Extend must be ZWJ.
    let emo_z = scan_thru(delay(m.pict, &mut k.pict), m.ext, &mut k.c_emo) & m.zwj;
    // GB9c: after Linker InCB-Extend*, a Consonant joins.
    let lnk_land = scan_thru(delay(m.lnk, &mut k.lnk), m.iext, &mut k.c_lnk);

    let join = (delay(m.l, &mut k.l) & (m.l | m.v | m.lv | m.lvt))
        | (delay(m.lv | m.v, &mut k.lvv) & (m.v | m.t))
        | (delay(m.lvt | m.t, &mut k.lvtt) & m.t)
        | m.ext | m.zwj | m.sm
        | delay(m.pre, &mut k.pre)
        | (lnk_land & m.cons)
        | (delay(emo_z, &mut k.emo) & m.pict)
        | second_of_pair(m.ri, &mut k.ri, &mut k.c_ri);
    let nobreak = (delay(m.cr, &mut k.cr) & m.lf) | (!delay(ctl_any, &mut k.ctl) & !ctl_any & join);
    let b = !nobreak;
    if first { b | 1 } else { b }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hakmem::Bits;

    /// simdjson's escaped characters are the same scan: the position after
    /// a run of backslashes of odd length follows a first of a pair.
    #[test]
    fn second_of_pair_is_find_escaped() {
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        let mut rnd = || { x ^= x << 13; x ^= x >> 7; x ^= x << 17; x };
        let (mut last, mut carry, mut first_last, mut odd) = (false, false, false, false);
        for i in 0..100_000 {
            // Long runs now and then, so that they cross words.
            let run = match i % 5 { 0 => rnd() | rnd() | rnd(), 1 => !0, _ => rnd() & rnd() };
            let first = run & !second_of_pair(run, &mut last, &mut carry);
            let (escaped, o) = run.find_escaped(odd);
            odd = o;
            assert_eq!(delay(first, &mut first_last) & !run, escaped, "word {i}");
        }
    }
}
