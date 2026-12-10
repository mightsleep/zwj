//! The grapheme break formula over words of 64 code points:
//! the second pass, and the only one that knows the rules.

use hakmem::Bits;

/// Class masks of one word of 64 code points, bit i = code point i.
#[derive(Default, Clone, Copy)]
#[derive(Debug)]
pub struct Masks { pub cr: u64, pub lf: u64, pub ctl: u64, pub ext: u64, pub zwj: u64, pub ri: u64, pub pre: u64, pub sm: u64, pub l: u64, pub v: u64, pub t: u64, pub lv: u64, pub lvt: u64, pub pict: u64, pub lnk: u64, pub cons: u64, pub iext: u64 }

/// What one word hands the next: the last bit of each stream that is
/// read one position later, the carries of the two additions, and
/// whether a run of regional indicators is half way through a pair.
#[derive(Default, Clone, Copy)]
#[derive(Debug)]
pub struct Carry {
    pub ri: bool, pub pict: bool, pub lnk: bool, pub cr: bool, pub ctl: bool, pub l: bool, pub lvv: bool, pub lvtt: bool, pub pre: bool, pub emo: bool,
    pub c_emo: bool, pub c_lnk: bool,
}

pub const EVEN: u64 = 0x5555_5555_5555_5555;

/// Break-before mask of one word. Three additions, the rest is bitwise.
/// GB12 and GB13 are the regional indicators that are the second of a
/// pair, the odd places of each run.
pub fn breaks(m: &Masks, k: &mut Carry, first: bool) -> u64 {
    let ctl_any = m.cr | m.lf | m.ctl;
    // GB11: after Pict Extend*, the first non-Extend must be ZWJ.
    let emo_z = m.pict.delay(&mut k.pict).scan_thru(m.ext, &mut k.c_emo) & m.zwj;
    // GB9c: after Linker InCB-Extend*, a Consonant joins.
    let lnk_land = m.lnk.delay(&mut k.lnk).scan_thru(m.iext, &mut k.c_lnk);

    let join = (m.l.delay(&mut k.l) & (m.l | m.v | m.lv | m.lvt))
        | ((m.lv | m.v).delay(&mut k.lvv) & (m.v | m.t))
        | ((m.lvt | m.t).delay(&mut k.lvtt) & m.t)
        | m.ext | m.zwj | m.sm
        | m.pre.delay(&mut k.pre)
        | (lnk_land & m.cons)
        | (emo_z.delay(&mut k.emo) & m.pict)
        | m.ri.odd_in_runs(&mut k.ri);
    let nobreak = (m.cr.delay(&mut k.cr) & m.lf) | (!ctl_any.delay(&mut k.ctl) & !ctl_any & join);
    let b = !nobreak;
    if first { b | 1 } else { b }
}
