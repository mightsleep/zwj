//! The grapheme break formula over words of 64 code points:
//! the second pass, and the only one that knows the rules.

/// Class masks of one word of 64 code points, bit i = code point i.
#[derive(Default, Clone, Copy)]
pub struct Masks { pub cr: u64, pub lf: u64, pub ctl: u64, pub ext: u64, pub zwj: u64, pub ri: u64, pub pre: u64, pub sm: u64, pub l: u64, pub v: u64, pub t: u64, pub lv: u64, pub lvt: u64, pub pict: u64, pub lnk: u64, pub cons: u64, pub iext: u64 }

/// What one word hands the next: the top bit of each stream that is read
/// shifted by one, and the carries of the three additions.
#[derive(Default, Clone, Copy)]
pub struct Carry { pub prev: u64, pub c_ri: bool, pub c_emo: bool, pub c_lnk: bool }

pub const EVEN: u64 = 0x5555_5555_5555_5555;

pub fn add_c(a: u64, b: u64, c: &mut bool) -> u64 {
    let (s1, o1) = a.overflowing_add(b);
    let (s2, o2) = s1.overflowing_add(*c as u64);
    *c = o1 | o2;
    s2
}

/// Break-before mask of one word. Three additions, the rest is bitwise.
pub fn breaks(m: &Masks, k: &mut Carry, first: bool) -> u64 {
    // Streams read at i - 1, packed so one carry word holds their top bits.
    let ctl_any = m.cr | m.lf | m.ctl;
    // RI: fill the runs that start on an even position (GB12/13 parity).
    let ri_start = m.ri & !((m.ri << 1) | (k.prev >> 0 & 1));
    let fill_even = m.ri & !add_c(m.ri, ri_start & EVEN, &mut k.c_ri);
    let ri_odd = m.ri & !(fill_even ^ EVEN);
    // GB11: after Pict Extend*, the first non-Extend must be ZWJ.
    let pict_adv = (m.pict << 1) | (k.prev >> 1 & 1);
    let emo_z = add_c(pict_adv & m.ext, m.ext, &mut k.c_emo) & !m.ext & m.zwj | pict_adv & !m.ext & m.zwj;
    // GB9c: after Linker InCB-Extend*, a Consonant joins.
    let lnk_adv = (m.lnk << 1) | (k.prev >> 2 & 1);
    let lnk_land = add_c(lnk_adv & m.iext, m.iext, &mut k.c_lnk) & !m.iext | lnk_adv & !m.iext;

    let sh = |x: u64, bit: u32| (x << 1) | (k.prev >> bit & 1);
    let p_cr = sh(m.cr, 3);
    let p_ctl = sh(ctl_any, 4);
    let p_l = sh(m.l, 5);
    let p_lvv = sh(m.lv | m.v, 6);
    let p_lvtt = sh(m.lvt | m.t, 7);
    let p_pre = sh(m.pre, 8);
    let p_emo = sh(emo_z, 9);
    let p_riodd = sh(ri_odd, 10);

    let join = (p_l & (m.l | m.v | m.lv | m.lvt))
        | (p_lvv & (m.v | m.t))
        | (p_lvtt & m.t)
        | m.ext | m.zwj | m.sm
        | p_pre
        | (lnk_land & m.cons)
        | (p_emo & m.pict)
        | (p_riodd & m.ri);
    let nobreak = (p_cr & m.lf) | (!p_ctl & !ctl_any & join);
    let tops = |x: u64, bit: u32| (x >> 63) << bit;
    k.prev = tops(m.ri, 0) | tops(m.pict, 1) | tops(m.lnk, 2) | tops(m.cr, 3) | tops(ctl_any, 4)
        | tops(m.l, 5) | tops(m.lv | m.v, 6) | tops(m.lvt | m.t, 7) | tops(m.pre, 8) | tops(emo_z, 9) | tops(ri_odd, 10);
    let b = !nobreak;
    if first { b | 1 } else { b }
}
