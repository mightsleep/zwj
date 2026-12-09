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
/// planes 2 and 3 are plain, all of them. `marks`: per class id, the marks
/// and the linkers that are marks. `e0_props`: a byte a code point of
/// U+0800..0FFF, the bits `PLAIN` to `CHAIN`: all the rules can ask of it
/// in a text with no ZWJ, regional indicator, Prepend or Jamo.
pub struct Plain {
    pub lead: u64, pub two: [u8; 256], pub two_marks: [u8; 256], pub two_ctl: [u8; 256], pub e0: [u8; 256], pub e0_marks: [u8; 256], pub e0_props: [u8; 2048], pub bmp: [u8; 128], pub sup: [u8; 128],
    pub in_lead: [u8; 64], pub in_second: [u8; 64], pub in_last: [u8; 64], pub in_last_marks: [u8; 64], pub han: bool, pub marks: Vec<bool>,
}

/// Bits of `Plain::e0_props`: plain; a mark; a linker that is a mark; a
/// consonant; and what a conjunct runs through to its consonant, the
/// linkers and the marks that do not end it.
pub const PLAIN: u8 = 1;
pub const MARK: u8 = 2;
pub const LINK: u8 = 4;
pub const CONS: u8 = 8;
pub const CHAIN: u8 = 16;

/// A slice without its length: indexing is not checked.
struct Raw<T>(*mut T);
impl<T> Raw<T> { fn as_ptr(&self) -> *const T { self.0 } }
impl<T> std::ops::Index<usize> for Raw<T> { type Output = T; #[inline(always)] fn index(&self, i: usize) -> &T { unsafe { &*self.0.add(i) } } }
impl<T> std::ops::IndexMut<usize> for Raw<T> { #[inline(always)] fn index_mut(&mut self, i: usize) -> &mut T { unsafe { &mut *self.0.add(i) } } }

/// Whether a conjunct is open at the first code point from byte `p` of
/// `buf` on: a linker before it, and nothing since but marks that keep it
/// open. Told from the code points under E0 alone: a chunk the scout took
/// has no linker of another lead.
fn open_before(q: &Plain, buf: &[u8], p: usize) -> bool {
    let cont = |i: usize| (buf[i] as i8) < -64;
    let mut j = p;
    while cont(j) { j += 1; }
    loop {
        if j <= 4 { return false; }
        let mut k = j - 1;
        while cont(k) { k -= 1; }
        if buf[k] != 0xE0 { return false; }
        let props = q.e0_props[(buf[k + 1] as usize & 0x1F) << 6 | (buf[k + 2] as usize & 0x3F)];
        if props & LINK != 0 { return true; }
        if props & CHAIN == 0 { return false; }
        j = k;
    }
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
        lead: 0, two: [0; 256], two_marks: [0; 256], two_ctl: [0; 256], e0: [0; 256], e0_marks: [0; 256], e0_props: [0; 2048], bmp: [0; 128], sup: [0; 128],
        in_lead: [0; 64], in_second: [0; 64], in_last: [0; 64], in_last_marks: [0; 64], han: false, marks: Vec::new(),
    };
    for b in 0..32 {
        p.two[8 * b..8 * b + 8].copy_from_slice(&plains[b].to_le_bytes());
        p.two_marks[8 * b..8 * b + 8].copy_from_slice(&marked[b].to_le_bytes());
        p.two_ctl[8 * b..8 * b + 8].copy_from_slice(&ctls[b].to_le_bytes());
        p.e0[8 * b..8 * b + 8].copy_from_slice(&plains[32 + b].to_le_bytes());
        p.e0_marks[8 * b..8 * b + 8].copy_from_slice(&marked[32 + b].to_le_bytes());
        for i in 0..64 {
            let n = &t.names[cls(0x800 + 64 * b + i)];
            p.e0_props[64 * b + i] = (plains[32 + b] >> i & 1) as u8 * PLAIN | (marked[32 + b] >> i & 1) as u8 * MARK | (n == "Extend 0 Linker") as u8 * LINK
                | n.ends_with(" Consonant") as u8 * CONS | (n.starts_with("Extend ") && matches!(n.split(' ').nth(2), Some("Extend" | "Linker"))) as u8 * CHAIN;
        }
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
    p.marks = (0..marks.len()).map(|k| marks[k] || t.names[k] == "Extend 0 Linker").collect();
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
        // The slices as pointers: a length kept for a check that never fails is a register
        // the loops below do not have, and the allocator takes it from the path of ASCII.
        debug_assert!(bounds.len() >= to && plain.len() >= to.div_ceil(64) && buf.len() >= 64 * to + 6);
        let text = buf;
        let (buf, mut bounds, mut plain) = (Raw(buf.as_ptr() as *mut u8), Raw(bounds.as_mut_ptr()), Raw(plain.as_mut_ptr()));
        let ld = |p: usize| _mm512_loadu_si512(buf.as_ptr().add(p) as *const _);
        let tab = |a: &[u8], i: usize| _mm512_loadu_si512(a.as_ptr().add(64 * i) as *const _);
        let offs = _mm512_set1_epi64(0x3830_2820_1810_0800);
        let (cr, lf) = (_mm512_set1_epi8(b'\r' as i8), _mm512_set1_epi8(b'\n' as i8));
        // Bit `lo & 7` of each lane's byte.
        let bit = |m: u64, bytes: __m512i, lo: __m512i| _mm512_mask_bitshuffle_epi64_mask(m, bytes, _mm512_ternarylogic_epi32(lo, _mm512_set1_epi8(7), offs, 0xEA));
        let lead = _mm512_set1_epi64(q.lead as i64);
        let (in_lead, in_second, in_last) = (tab(&q.in_lead, 0), tab(&q.in_second, 0), tab(&q.in_last, 0));
        let mut cr_in = (buf[3 + 64 * from] == b'\r') as u64;
        // Whether a conjunct is open into a chunk, at its first code point, is the one
        // state a chunk hands the next, and only a chunk with a linker in it does: a bit
        // a chunk in a word, and here the bit handed to the word that comes.
        // What the second loop of a word hands the second loop of the next waits in memory,
        // read and written as volatile: the first loop has no register to carry it in, and
        // the allocator would take one from it all the same.
        debug_assert!(from % 64 == 0);
        let mut kept = [(from > 0 && open_before(q, text, 4 + 64 * from)) as u64, 0];
        let kept = kept.as_mut_ptr();
        // The row of the script the last such chunk was in, and its key in every byte: a
        // key no chunk has, to begin with.
        let (mut row_lo, mut row_hi, mut held) = (_mm512_setzero_si512(), _mm512_setzero_si512(), _mm512_set1_epi8(-1));
        let e0c = _mm512_set1_epi8(0xE0u8 as i8);
        for w in from / 64..to.div_ceil(64) {
            let base = 64 * w;
            let n = (base + 64).min(to) - base;
            // Two loops over a word of chunks, and each has the registers to itself: a
            // chunk whose every lead is E0 waits for the second. The bits of a word are
            // kept in a register: a bit or-ed into memory a chunk makes every chunk wait
            // for the store of the one before.
            // Which chunks wait is kept in memory, where the word will be: the first loop
            // has no register for it, and only a chunk that waits pays for the store.
            // The bits of the chunks come in at the top of `acc`, and the one bit it starts
            // with counts them: when it falls out at the bottom the word is done.
            let mut acc = 1u64 << (n - 1);
            plain[w] = 0;
            let mut c = base;
            'first: loop {
                let mut v0 = ld(4 + 64 * c);
                let (mut hi, mut crm) = (_mm512_movepi8_mask(v0), _mm512_cmpeq_epi8_mask(v0, cr));
                // ASCII with no CR in it or before it: a boundary at every byte. A run of
                // such chunks is a loop of its own, or it would carry what the other chunks
                // keep alive; and the other chunks do not pass through it.
                while (hi | crm | cr_in) == 0 {
                    bounds[c] = !0;
                    let last = acc & 1 != 0;
                    acc = acc >> 1 | 1 << 63;
                    c += 1;
                    if last { break 'first; }
                    v0 = ld(4 + 64 * c);
                    (hi, crm) = (_mm512_movepi8_mask(v0), _mm512_cmpeq_epi8_mask(v0, cr));
                }
                let ok = 'chunk: {
                let k0 = _mm512_cmplt_epi8_mask(v0, _mm512_set1_epi8(-64));
                let mut starts = !k0;
                let after_cr = (crm << 1) | cr_in;
                cr_in = crm >> 63;
                if after_cr != 0 { starts &= !(after_cr & _mm512_cmpeq_epi8_mask(v0, lf)); }
                bounds[c] = starts;
                // The lead bytes of the chunk, less those that settle it themselves.
                let all = hi & !k0;
                let leads = all & !_mm512_mask_bitshuffle_epi64_mask(all, lead, v0);
                let mut ok = true;
                if leads != 0 {
                    // Every lead E0: a chunk that may be of one script.
                    let e0 = _mm512_cmpeq_epi8_mask(v0, e0c);
                    if all & !e0 == 0 { plain[w] |= 1 << (c % 64); break 'chunk false; }
                    // What follows a lead is read past it.
                    let (p, v1) = (4 + 64 * c, ld(5 + 64 * c));
                    let three_up = _mm512_cmpge_epu8_mask(v0, e0c);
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
                let l3 = l3 & !e0;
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
                    let e0 = left & e0;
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
                ok
                };
                let last = acc & 1 != 0;
                acc = acc >> 1 | (ok as u64) << 63;
                c += 1;
                if last { break; }
            }
            let acc = acc >> (64 - n);
            // The second: chunks of one script under E0, and ASCII. Its 128 code points are
            // a row, and a byte of the row holds every bit the rules ask of such a text.
            // `opened` are the chunks a conjunct is open into. A chunk of more scripts, or
            // of marks alone, is left to the three passes.
            let (mut todo, mut done, mut opened) = (plain[w], 0u64, kept.read_volatile());
            // Of the row held: whether every code point of it is one the chunk may have, and
            // whether a linker is among them. Most rows spare a chunk both questions.
            let (mut open_in, mut row) = (0u64, kept.add(1).read_volatile());
            while todo != 0 {
                let i = todo.trailing_zeros() as usize;
                todo &= todo - 1;
                let (c, p) = (base + i, 4 + 64 * (base + i));
                let (v0, v1, v2) = (ld(p), ld(p + 1), ld(p + 2));
                let k0 = _mm512_cmplt_epi8_mask(v0, _mm512_set1_epi8(-64));
                let (all, starts) = (_mm512_movepi8_mask(v0) & !k0, bounds[c]);
                let mids = _mm512_and_si512(v1, _mm512_set1_epi8(0x1E));
                if _mm512_mask_cmpneq_epi8_mask(all, mids, held) != 0 {
                    // Another script than the last chunk's, or more than one.
                    let mid = buf[p + 1 + all.trailing_zeros() as usize] & 0x1E;
                    let key = _mm512_set1_epi8(mid as i8);
                    if _mm512_mask_cmpneq_epi8_mask(all, mids, key) != 0 { continue; }
                    held = key;
                    let at = q.e0_props.as_ptr().add(64 * mid as usize) as *const __m512i;
                    (row_lo, row_hi) = (_mm512_loadu_si512(at), _mm512_loadu_si512(at.add(1)));
                    let any = |b: u8| _mm512_test_epi8_mask(row_lo, _mm512_set1_epi8(b as i8)) | _mm512_test_epi8_mask(row_hi, _mm512_set1_epi8(b as i8)) != 0;
                    let known = _mm512_test_epi8_mask(row_lo, _mm512_set1_epi8((PLAIN | MARK | LINK) as i8)) & _mm512_test_epi8_mask(row_hi, _mm512_set1_epi8((PLAIN | MARK | LINK) as i8)) == !0;
                    row = known as u64 | (any(LINK) as u64) << 1;
                }
                let idx = _mm512_ternarylogic_epi32(v2, _mm512_slli_epi16(v1, 6), _mm512_set1_epi8(0x40), 0xF8);
                let props = _mm512_permutex2var_epi8(row_lo, idx, row_hi);
                let has = |b: u8| _mm512_mask_test_epi8_mask(all, props, _mm512_set1_epi8(b as i8));
                if row & 1 == 0 && has(PLAIN | MARK | LINK) != all { continue; }
                let join = has(MARK | LINK);
                // Marks alone would hand on whatever the chunk was handed.
                if starts & !join == 0 { continue; }
                let mut gone = 0;
                let open = opened >> i & 1 != 0;
                // In a row with linkers every chunk asks: whether this one has any is a branch
                // that goes either way.
                if row & 2 != 0 || open {
                    let link = has(LINK);
                    // GB9c on bytes: from a linker through the bytes of the linkers and
                    // marks that keep a conjunct open, onto a consonant. What is not ASCII
                    // here is of three bytes, the bytes of a code point seven times its
                    // lead; a linker is one of the run, and one carry from its lead goes
                    // through it all.
                    // Both sums, with a conjunct open into the chunk and without: what a chunk
                    // hands the next then waits for what it was handed in one `and`, not in a sum.
                    let run = has(CHAIN).wrapping_mul(7);
                    let (to, through) = link.overflowing_add(run);
                    let (to_open, through_open) = (link | !k0 & (!k0).wrapping_neg()).overflowing_add(run);
                    gone = (if open { to_open } else { to }) & !run & has(CONS);
                    // Open into the next chunk: its bit, or past the word the bit handed on.
                    let out = (through as u64 | opened >> i & through_open as u64) << i;
                    opened |= out << 1;
                    open_in |= out >> 63;
                }
                // The byte before the text is a control. One of two bytes is not in such a
                // chunk: it may end before the chunk or in it, and seldom is there one.
                let (before, far) = (buf[p - 1], buf[p - 2]);
                let ctl = _mm512_cmplt_epu8_mask(v0, _mm512_set1_epi8(0x20)) | _mm512_cmpeq_epi8_mask(v0, _mm512_set1_epi8(0x7F));
                let mut after = ctl << 1 | (before < 0x20 || before == 0x7F) as u64;
                if before & 0xE0 == 0xC0 || far & 0xE0 == 0xC0 {
                    let ctl2 = |i: usize| (0xC2..0xE0).contains(&buf[i]) && {
                        let cp = (buf[i] as usize & 31) << 6 | (buf[i + 1] as usize & 63);
                        q.two_ctl[cp >> 3] >> (cp & 7) & 1 == 1
                    };
                    after |= ctl2(p - 2) as u64 | (ctl2(p - 1) as u64) << 1;
                }
                bounds[c] = starts & !(join & !after) & !gone;
                done |= 1 << i;
            }
            kept.write_volatile(open_in);
            kept.add(1).write_volatile(row);
            // A conjunct open into a chunk that did not look for it.
            plain[w] = (acc | done) & !(opened & !done);
        }
        // Past the end of the text the padding looks like code point starts.
        if to == len.div_ceil(64) && len % 64 != 0 { bounds[to - 1] &= (1u64 << (len % 64)) - 1; }
    }
}
