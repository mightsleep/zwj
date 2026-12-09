//! The pass before the first. Most classes break on both sides whatever
//! stands next to them: letters, ideographs, syllables, a pictograph alone.
//! Where every code point of a chunk is one of those, the boundaries are
//! the code point starts and nothing else is worth computing. ASCII is the
//! cheapest case of it, not a case of its own.
//!
//! The question is a bit a code point, asked from the lead byte forward,
//! and most of the time the lead byte answers it: D0 and D1 are Cyrillic
//! letters, E4 to E9 ideographs, EB and EC syllables. What it leaves has a
//! table of every bit for the two-byte code points; for the three-byte
//! ones a bit a block of 64, set where the whole block breaks always, and
//! for eight of the blocks that are mixed a bit a code point. Those eight
//! are found the way a byte is found in a set by its two nibbles, with the
//! three bytes of the code point for nibbles: each byte looks up the
//! blocks it could belong to, and the code point breaks always where the
//! three agree on one. Nothing is kept from one chunk to the next.

use crate::classify::Tables;
use core::arch::x86_64::*;

/// A code point is plain where it breaks on both sides always and, from
/// U+0800 up, is no control; a mark where nothing but a control can stand
/// before it and break. `lead`: by the low six bits of a lead byte,
/// whether all under it is plain. `two`, `e0`: a bit a code point of
/// U+0000..07FF and of U+0800..0FFF, plain; in `two_marks` and `e0_marks`
/// a mark, in `two_ctl` a control. `bmp`, `sup`: a bit a block of 64,
/// plain, for the three-byte code points and for U+10000..1FFFF.
/// `in_lead`, `in_second`, `in_last`: by the low six bits of each byte of a
/// three-byte code point, which of the eight mixed blocks it can be in; in
/// the last, where it is plain there, and in `in_last_marks` a mark. `han`:
/// planes 2 and 3 are plain, all of them. `marks`: per class id.
pub struct Plain {
    pub lead: u64, pub two: [u8; 256], pub two_marks: [u8; 256], pub two_ctl: [u8; 256], pub e0: [u8; 256], pub e0_marks: [u8; 256], pub bmp: [u8; 128], pub sup: [u8; 128],
    pub in_lead: [u8; 64], pub in_second: [u8; 64], pub in_last: [u8; 64], pub in_last_marks: [u8; 64], pub han: bool, pub marks: Vec<bool>,
}

/// The mixed three-byte blocks outside E0 that are looked up by the three
/// bytes, a bit each: punctuation and its format controls, CJK punctuation,
/// the kana with their voicing marks, the variation selectors, halfwidth
/// forms, the last syllables. Which eight is a guess at what text is
/// written in; nothing in the tables says it.
pub const MIXED: [usize; 8] = [0x2000, 0x2040, 0x3000, 0x3080, 0xD780, 0xFE00, 0xFEC0, 0xFF80];

/// Per class id: whether it breaks on both sides whatever stands there,
/// which is every class no rule joins and no scan reads. CR and LF count:
/// the scout takes the one pair back itself.
pub fn always(t: &Tables) -> Vec<bool> {
    t.names.iter().map(|n| {
        let f: Vec<&str> = n.split(' ').collect();
        !matches!(f[0], "Extend" | "ZWJ" | "SpacingMark" | "Prepend" | "L" | "V" | "T" | "Regional_Indicator") && f[2] != "Linker"
    }).collect()
}

/// Per class id: whether it is a mark, GB9 and GB9a and nothing else. No
/// scan starts or ends on one: the linkers and ZWJ are not marks.
pub fn marks(t: &Tables) -> Vec<bool> {
    t.names.iter().map(|n| {
        let f: Vec<&str> = n.split(' ').collect();
        matches!(f[0], "Extend" | "SpacingMark") && f[2] != "Linker"
    }).collect()
}

/// The tables of the scout, from the class names of the tables.
pub fn plain(t: &Tables) -> Plain {
    let (always, marks) = (always(t), marks(t));
    let cls = |cp: usize| t.rows[t.block_row[cp >> 6] as usize][cp & 63] as usize;
    // A mark after a control breaks. The scout looks for the controls of one
    // and two bytes where it meets a mark; the longer ones are not plain.
    let ctl: Vec<bool> = t.names.iter().map(|n| n.starts_with("Control")).collect();
    let bits = |f: &dyn Fn(usize) -> bool| -> Vec<u64> { (0..0x110000 / 64).map(|b| (0..64).fold(0u64, |m, i| m | (f(64 * b + i) as u64) << i)).collect() };
    let (plains, marked, ctls) = (bits(&|cp| always[cls(cp)] && !(cp >= 0x800 && ctl[cls(cp)])), bits(&|cp| marks[cls(cp)]), bits(&|cp| ctl[cls(cp)]));
    let pure = |b: usize| plains[b] == !0;
    let mut p = Plain {
        lead: 0, two: [0; 256], two_marks: [0; 256], two_ctl: [0; 256], e0: [0; 256], e0_marks: [0; 256], bmp: [0; 128], sup: [0; 128],
        in_lead: [0; 64], in_second: [0; 64], in_last: [0; 64], in_last_marks: [0; 64], han: false, marks: Vec::new(),
    };
    for b in 0..32 {
        p.two[8 * b..8 * b + 8].copy_from_slice(&plains[b].to_le_bytes());
        p.two_marks[8 * b..8 * b + 8].copy_from_slice(&marked[b].to_le_bytes());
        p.two_ctl[8 * b..8 * b + 8].copy_from_slice(&ctls[b].to_le_bytes());
        p.e0[8 * b..8 * b + 8].copy_from_slice(&plains[32 + b].to_le_bytes());
        p.e0_marks[8 * b..8 * b + 8].copy_from_slice(&marked[32 + b].to_le_bytes());
    }
    for b in 0..1024 {
        p.bmp[b >> 3] |= (pure(b) as u8) << (b & 7);
        p.sup[b >> 3] |= (pure(0x400 + b) as u8) << (b & 7);
    }
    // What the lead byte settles alone, by its low six bits: a two-byte lead is
    // its block, a three-byte one 64 blocks, a four-byte one 4096.
    let all = |r: core::ops::Range<usize>| r.into_iter().all(pure);
    for b in 2..32 { p.lead |= (all(b..b + 1) as u64) << b; }
    for i in 0..16 { p.lead |= (all((i << 6).max(32)..(i + 1) << 6) as u64) << (32 + i); }
    p.han = all(0x800..0x1000);
    for i in 0..5 { p.lead |= (all((i << 12).max(0x400)..((i + 1) << 12).min(0x4400)) as u64) << (48 + i); }
    for (g, b) in MIXED.into_iter().map(|cp| cp >> 6).enumerate() {
        p.in_lead[32 + (b >> 6)] |= 1 << g;
        p.in_second[b & 63] |= 1 << g;
        for i in 0..64 {
            p.in_last[i] |= ((plains[b] >> i & 1) as u8) << g;
            p.in_last_marks[i] |= ((marked[b] >> i & 1) as u8) << g;
        }
    }
    p.marks = marks;
    p
}

/// For the chunks `from..to`: `bounds[c]` gets the code point starts of
/// chunk `c`, less an LF after a CR and less the marks that have no ASCII
/// control before them; bit `c` of `plain` is set where every code point
/// that starts in chunk `c` is calm and one of them is plain. Where it and
/// the bit before it are set, `bounds[c]` is the answer: a scan that the
/// chunk before could hand on was ended there by the plain one. `from` is a multiple of 64:
/// the words of `plain` it touches are its own.
///
/// `buf` = 4 bytes of padding, the text, 128 bytes of padding.
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512bitalg,bmi1,bmi2,popcnt,lzcnt")]
pub unsafe fn scout(q: &Plain, buf: &[u8], len: usize, from: usize, to: usize, bounds: &mut [u64], plain: &mut [u64]) {
    unsafe {
        let ld = |p: usize| _mm512_loadu_si512(buf.as_ptr().add(p) as *const _);
        let tab = |a: &[u8], i: usize| _mm512_loadu_si512(a.as_ptr().add(64 * i) as *const _);
        let offs = _mm512_set1_epi64(0x3830_2820_1810_0800);
        let (cr, lf) = (_mm512_set1_epi8(b'\r' as i8), _mm512_set1_epi8(b'\n' as i8));
        // Bit `lo & 7` of each lane's byte.
        let bit = |m: u64, bytes: __m512i, lo: __m512i| _mm512_mask_bitshuffle_epi64_mask(m, bytes, _mm512_ternarylogic_epi32(lo, _mm512_set1_epi8(7), offs, 0xEA));
        let lead = _mm512_set1_epi64(q.lead as i64);
        let (in_lead, in_second, in_last) = (tab(&q.in_lead, 0), tab(&q.in_second, 0), tab(&q.in_last, 0));
        let mut cr_in = (buf[3 + 64 * from] == b'\r') as u64;
        for w in from / 64..to.div_ceil(64) {
            // The bits of a word of chunks are kept in a register: a bit or-ed into
            // memory a chunk makes every chunk wait for the store of the one before.
            let mut acc = 0u64;
            for c in 64 * w..(64 * w + 64).min(to) {
                let p = 4 + 64 * c;
                let v0 = ld(p);
                let hi = _mm512_movepi8_mask(v0);
                let crm = _mm512_cmpeq_epi8_mask(v0, cr);
                // ASCII with no CR in it or before it: a boundary at every byte.
                if (hi | crm | cr_in) == 0 { bounds[c] = !0; acc |= 1 << (c % 64); continue; }
                let k0 = _mm512_cmplt_epi8_mask(v0, _mm512_set1_epi8(-64));
                let mut starts = !k0;
                let after_cr = (crm << 1) | cr_in;
                cr_in = crm >> 63;
                if after_cr != 0 { starts &= !(after_cr & _mm512_cmpeq_epi8_mask(v0, lf)); }
                bounds[c] = starts;
                // The lead bytes of the chunk, less those that settle it themselves;
                // what follows a lead is read past it.
                let all = hi & !k0;
                let leads = all & !_mm512_mask_bitshuffle_epi64_mask(all, lead, v0);
                let mut ok = true;
                if leads != 0 {
                    let v1 = ld(p + 1);
                    let three_up = _mm512_cmpge_epu8_mask(v0, _mm512_set1_epi8(0xE0u8 as i8));
                    let four = _mm512_cmpge_epu8_mask(v0, _mm512_set1_epi8(0xF0u8 as i8));
                    let (l2, l3, l4) = (leads & !three_up, leads & three_up & !four, leads & four);
                    let mut good = 0;
                    // A table of 2048 code points: code point >> 3 is five bits of one byte and
                    // three of the next.
                    let exact = |hi: __m512i, lo: __m512i, a: &[u8], m: u64| {
                        let idx = _mm512_or_si512(
                            _mm512_and_si512(_mm512_slli_epi16(hi, 3), _mm512_set1_epi8(0xF8u8 as i8)),
                            _mm512_and_si512(_mm512_srli_epi16(lo, 3), _mm512_set1_epi8(0x07)));
                        bit(m, _mm512_mask_mov_epi8(_mm512_permutex2var_epi8(tab(a, 0), idx, tab(a, 1)), _mm512_movepi8_mask(idx), _mm512_permutex2var_epi8(tab(a, 2), idx, tab(a, 3))), lo)
                    };
                    if l2 != 0 { good |= exact(v0, v1, &q.two, l2); }
                    // Three and four: a block is four bits of one byte and six of the next.
                    let block = |hi: __m512i, lo: __m512i, a: &[u8], m: u64| {
                        let idx = _mm512_or_si512(
                            _mm512_and_si512(_mm512_slli_epi16(hi, 3), _mm512_set1_epi8(0x78)),
                            _mm512_and_si512(_mm512_srli_epi16(lo, 3), _mm512_set1_epi8(0x07)));
                        bit(m, _mm512_permutex2var_epi8(tab(a, 0), idx, tab(a, 1)), lo)
                    };
                    // E0 has no plain block: its code points go to the marks below.
                    let l3 = l3 & !_mm512_cmpeq_epi8_mask(v0, _mm512_set1_epi8(0xE0u8 as i8));
                    if l3 != 0 {
                        good |= block(v0, v1, &q.bmp, l3);
                        let left = l3 & !good;
                        if left != 0 {
                            // Mixed blocks: a bit a block in each lookup, and the three agree
                            // on the block the code point is in, where it is plain there.
                            let v2 = ld(p + 2);
                            let any = _mm512_ternarylogic_epi32(_mm512_permutexvar_epi8(v0, in_lead), _mm512_permutexvar_epi8(v1, in_second), _mm512_permutexvar_epi8(v2, in_last), 0x80);
                            good |= _mm512_mask_test_epi8_mask(left, any, any);
                        }
                    }
                    if l4 != 0 {
                        // Four under F0: plane 1 by its blocks, a second byte of 90..9F and the
                        // next two bytes for the block; planes 2 and 3, from A0 up, whole.
                        let f0 = l4 & _mm512_cmpeq_epi8_mask(v0, _mm512_set1_epi8(0xF0u8 as i8));
                        let ideographs = _mm512_cmpge_epu8_mask(v1, _mm512_set1_epi8(0xA0u8 as i8));
                        good |= block(v1, ld(p + 2), &q.sup, f0 & !ideographs);
                        if q.han { good |= f0 & ideographs; }
                    }
                    ok = good == leads;
                    if !ok {
                        // What is not plain may be a mark, or under E0, where the scripts with
                        // marks in every word are and every code point has its bits.
                        let (v2, left) = (ld(p + 2), leads & !good);
                        let mut join = 0;
                        if left & !three_up != 0 { join |= exact(v0, v1, &q.two_marks, left & !three_up); }
                        let e0 = left & _mm512_cmpeq_epi8_mask(v0, _mm512_set1_epi8(0xE0u8 as i8));
                        if e0 != 0 {
                            let plain = exact(v1, v2, &q.e0, e0);
                            good |= plain;
                            join |= exact(v1, v2, &q.e0_marks, e0 & !plain);
                        }
                        let mixed = left & l3 & !e0;
                        if mixed != 0 {
                            let both = _mm512_and_si512(_mm512_permutexvar_epi8(v0, in_lead), _mm512_permutexvar_epi8(v1, in_second));
                            join |= _mm512_mask_test_epi8_mask(mixed, both, _mm512_permutexvar_epi8(v2, tab(&q.in_last_marks, 0)));
                        }
                        // Marks alone would hand on whatever scan the chunk was handed.
                        ok = good | join == leads && starts & !join != 0;
                        if ok {
                            // A mark stays with what is before it, a control excepted: the plain
                            // controls are of one byte and of two. The byte before the text is one.
                            let ascii = |b: u8| b < 0x20 || b == 0x7F;
                            let two = |i: usize| (0xC2..0xE0).contains(&buf[i]) && {
                                let cp = (buf[i] as usize & 31) << 6 | (buf[i + 1] as usize & 63);
                                q.two_ctl[cp >> 3] >> (cp & 7) & 1 == 1
                            };
                            let ctl = _mm512_cmplt_epu8_mask(v0, _mm512_set1_epi8(0x20)) | _mm512_cmpeq_epi8_mask(v0, _mm512_set1_epi8(0x7F));
                            let ctl2 = if all & !three_up != 0 { exact(v0, v1, &q.two_ctl, all & !three_up) } else { 0 };
                            let after = ctl << 1 | ctl2 << 2 | (ascii(buf[p - 1]) || two(p - 2)) as u64 | (two(p - 1) as u64) << 1;
                            bounds[c] = starts & !(join & !after);
                        }
                    }
                }
                acc |= (ok as u64) << (c % 64);
            }
            plain[w] = acc;
        }
        // Past the end of the text the padding looks like code point starts.
        if to == len.div_ceil(64) && len % 64 != 0 { bounds[to - 1] &= (1u64 << (len % 64)) - 1; }
    }
}
