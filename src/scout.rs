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

/// `lead`: a bit a lead byte, by its low six bits. `two`: a bit a code
/// point of U+0000..07FF. `bmp`, `sup`: a bit a block of 64, for the
/// three-byte code points and for U+10000..1FFFF. `in_lead`, `in_second`,
/// `in_last`: by the low six bits of each byte of a three-byte code point,
/// which of the eight mixed blocks it can be in; in the last, where it
/// breaks always there. `han`: planes 2 and 3 break always, all of them.
pub struct Plain { pub lead: u64, pub two: [u8; 256], pub bmp: [u8; 128], pub sup: [u8; 128], pub in_lead: [u8; 64], pub in_second: [u8; 64], pub in_last: [u8; 64], pub han: bool }

/// Leads with more mixed blocks than this are scripts that carry their
/// marks in every word: a chunk of them is not plain whatever a table says.
pub const SPARSE: usize = 5;

/// Per class id: whether it breaks on both sides whatever stands there,
/// which is every class no rule joins and no scan reads. CR and LF count:
/// the scout takes the one pair back itself.
pub fn always(t: &Tables) -> Vec<bool> {
    t.names.iter().map(|n| {
        let f: Vec<&str> = n.split(' ').collect();
        !matches!(f[0], "Extend" | "ZWJ" | "SpacingMark" | "Prepend" | "L" | "V" | "T" | "Regional_Indicator") && f[2] != "Linker"
    }).collect()
}

/// The tables of the scout, from the class names of the tables.
pub fn plain(t: &Tables) -> Plain {
    let always = always(t);
    let rows: Vec<u64> = t.rows.iter().map(|r| (0..64).fold(0, |m, i| m | (always[r[i] as usize] as u64) << i)).collect();
    let row = |b: usize| rows[t.block_row[b] as usize];
    let mut p = Plain { lead: 0, two: [0; 256], bmp: [0; 128], sup: [0; 128], in_lead: [0; 64], in_second: [0; 64], in_last: [0; 64], han: false };
    for b in 0..32 { p.two[8 * b..8 * b + 8].copy_from_slice(&row(b).to_le_bytes()); }
    for b in 0..1024 {
        p.bmp[b >> 3] |= ((row(b) == !0) as u8) << (b & 7);
        p.sup[b >> 3] |= ((row(0x400 + b) == !0) as u8) << (b & 7);
    }
    // What the lead byte settles alone, by its low six bits: a two-byte lead is
    // its block, a three-byte one 64 blocks, a four-byte one 4096.
    let all = |r: core::ops::Range<usize>| r.into_iter().all(|b| rows[t.block_row[b] as usize] == !0);
    for b in 2..32 { p.lead |= (all(b..b + 1) as u64) << b; }
    for i in 0..16 { p.lead |= (all((i << 6).max(32)..(i + 1) << 6) as u64) << (32 + i); }
    p.han = all(0x800..0x1000);
    for i in 0..5 { p.lead |= (all((i << 12).max(0x400)..((i + 1) << 12).min(0x4400)) as u64) << (48 + i); }
    // The mixed blocks under the leads that have few of them, those with the
    // most code points that break always first: eight get a bit.
    let mixed = |b: &usize| row(*b) != 0 && row(*b) != !0;
    let mut blocks: Vec<usize> = (32..1024).filter(mixed).filter(|b| (b & !63..b | 63).filter(mixed).count() <= SPARSE).collect();
    blocks.sort_by_key(|&b| (core::cmp::Reverse(row(b).count_ones()), b));
    for (g, &b) in blocks.iter().take(8).enumerate() {
        p.in_lead[32 + (b >> 6)] |= 1 << g;
        p.in_second[b & 63] |= 1 << g;
        for i in (0..64).filter(|i| row(b) >> i & 1 == 1) { p.in_last[i] |= 1 << g; }
    }
    p
}

/// For the chunks `from..to`: `bounds[c]` gets the code point starts of
/// chunk `c`, less an LF after a CR; bit `c` of `plain` is set where every
/// code point that starts in chunk `c` breaks always. Where it and the bit
/// before it are set, `bounds[c]` is the answer. `from` is a multiple of 64:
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
                    if l2 != 0 {
                        // Two bytes: code point >> 3 is five bits of the lead and three of the second.
                        let idx = _mm512_or_si512(
                            _mm512_and_si512(_mm512_slli_epi16(v0, 3), _mm512_set1_epi8(0xF8u8 as i8)),
                            _mm512_and_si512(_mm512_srli_epi16(v1, 3), _mm512_set1_epi8(0x07)));
                        let lo = _mm512_permutex2var_epi8(tab(&q.two, 0), idx, tab(&q.two, 1));
                        let hi = _mm512_permutex2var_epi8(tab(&q.two, 2), idx, tab(&q.two, 3));
                        good |= bit(l2, _mm512_mask_mov_epi8(lo, _mm512_movepi8_mask(idx), hi), v1);
                    }
                    // Three and four: a block is four bits of one byte and six of the next.
                    let block = |hi: __m512i, lo: __m512i, a: &[u8], m: u64| {
                        let idx = _mm512_or_si512(
                            _mm512_and_si512(_mm512_slli_epi16(hi, 3), _mm512_set1_epi8(0x78)),
                            _mm512_and_si512(_mm512_srli_epi16(lo, 3), _mm512_set1_epi8(0x07)));
                        bit(m, _mm512_permutex2var_epi8(tab(a, 0), idx, tab(a, 1)), lo)
                    };
                    if l3 != 0 {
                        good |= block(v0, v1, &q.bmp, l3);
                        let left = l3 & !good;
                        if left != 0 {
                            // Mixed blocks: a bit a block in each lookup, and the three agree
                            // on the block the code point is in, where it breaks always there.
                            let v2 = ld(p + 2);
                            let any = _mm512_ternarylogic_epi32(_mm512_permutexvar_epi8(v0, in_lead), _mm512_permutexvar_epi8(v1, in_second), _mm512_permutexvar_epi8(v2, in_last), 0x80);
                            good |= _mm512_mask_test_epi8_mask(left, any, any);
                        }
                    }
                    if l4 != 0 && good == leads & !four {
                        // Four under F0: plane 1 by its blocks, a second byte of 90..9F and the
                        // next two bytes for the block; planes 2 and 3, from A0 up, whole.
                        let f0 = l4 & _mm512_cmpeq_epi8_mask(v0, _mm512_set1_epi8(0xF0u8 as i8));
                        let ideographs = _mm512_cmpge_epu8_mask(v1, _mm512_set1_epi8(0xA0u8 as i8));
                        good |= block(v1, ld(p + 2), &q.sup, f0 & !ideographs);
                        if q.han { good |= f0 & ideographs; }
                    }
                    ok = good == leads;
                }
                acc |= (ok as u64) << (c % 64);
            }
            plain[w] = acc;
        }
        // Past the end of the text the padding looks like code point starts.
        if to == len.div_ceil(64) && len % 64 != 0 { bounds[to - 1] &= (1u64 << (len % 64)) - 1; }
    }
}
