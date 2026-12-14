//! Where a line may wrap, as a bitmap: the line breaking of UAX #14, with no tailoring.
//!
//! The rules look back past spaces and marks, and a few of them two code points ahead. Read from the left
//! they are a machine of a hundred states: what it keeps of what it has read is the last thing that is no
//! mark and no space, whether spaces came after it, and a bit or two of what stood before. A state and the
//! kind of the next code point say the next state and whether a line may break between; in thirty cells
//! of the table what follows has to be asked. `uax14` makes the table of the rules as they are written,
//! and on any machine a text is read by it, a code point a step.
//!
//! With AVX-512 (VBMI and VBMI2) and BMI2 the table is asked of 64 bytes at once. Nearly every kind of
//! code point leaves a state that is its own whatever came before, so the state before a code point is a
//! lookup of its neighbour, and nothing is carried from one to the next. For that the neighbour has to be
//! the byte before: what the rules pass over, a mark that holds on to what is before it and a space after
//! a space, is taken out, and what is left of every chunk is put after what was left of the chunk before,
//! a byte each. The few kinds that do not say their state alone, a space, a hyphen, a closing bracket,
//! what a number may have in it, ask a few bits of the state before them, and the kind before says those
//! too; all but whether a number is on, which a digit starts and a comma carries on, as a rook's ray up a
//! file: one addition. Whether a line breaks is then a state and a kind. The table of that is the OR of
//! nineteen rectangles, a set of states by a set of kinds each, so three bytes of bits by state, three by
//! kind and an AND say it for 64 code points.
//!
//! A chunk with a kind seldom met, a regional indicator, a Hangul jamo, a ZWJ, a virama, goes by the
//! table one code point at a time, from the same state.

use crate::classify::WRAPS;
use crate::pieces::{FEW, Pieces};

/// The places of a text where a line may wrap, by the default rules of UAX #14: the pieces between them
/// are what a line is filled with, each with the spaces after it.
///
/// ```
/// let wraps = zwj::wraps("Is it $3.50 (or so)? Well-known.\nYes");
/// assert!(wraps.iter().eq(["Is ", "it ", "$3.50 ", "(or ", "so)? ", "Well-", "known.\n", "Yes"]));
/// // After a line end the line has to break; at the others it may.
/// assert_eq!(wraps.offsets().filter(|&at| wraps.is_mandatory(at)).collect::<Vec<_>>(), [33]);
/// ```
///
/// The rules have no dictionary: a text in Thai, Lao or Khmer, which put no spaces between their words,
/// breaks only where it has spaces. Chinese and Japanese break between their ideographs and kana, as the
/// rules say.
pub fn wraps(text: &str) -> Wraps<'_> {
    let n = text.len().div_ceil(64);
    if text.len() <= FEW {
        // A short text keeps its bitmap where its pieces are, and asks nothing of the allocator.
        let mut bits = [0u64; FEW / 64];
        fill(text, &mut bits[..n]);
        return Wraps { pieces: Pieces::few(text, bits) };
    }
    let mut bits = vec![0u64; n];
    fill(text, &mut bits);
    Wraps { pieces: Pieces::from_bits(text, bits) }
}

/// [`wraps`] the way every machine can go, for the tests of a machine that has a shorter one.
#[doc(hidden)]
pub fn wraps_portable(text: &str) -> Wraps<'_> {
    let mut bits = vec![0u64; text.len().div_ceil(64)];
    walk(text.as_bytes(), &mut bits);
    Wraps { pieces: Pieces::from_bits(text, bits) }
}

/// The bitmap of a text, by the shortest way the machine has. `bits` is of zeros.
fn fill(text: &str, bits: &mut [u64]) {
    #[cfg(target_arch = "x86_64")]
    if text.len() >= wide::WORTH && wide::fits() {
        // SAFETY: the machine has what the kernel is written for.
        unsafe { wide::breaks(text.as_bytes(), bits) };
        if let Some(first) = bits.first_mut() { *first |= 1; }
        return;
    }
    walk(text.as_bytes(), bits);
}

/// A text and where a line may wrap in it: the pieces between the places, all of the text. It is read
/// as [`Pieces`] are. A piece ends where a line may end: after its spaces, after a hyphen, before an
/// opening bracket.
#[derive(Debug)]
pub struct Wraps<'a> {
    pieces: Pieces<'a>,
}

impl<'a> core::ops::Deref for Wraps<'a> {
    type Target = Pieces<'a>;
    fn deref(&self) -> &Pieces<'a> {
        &self.pieces
    }
}

impl Wraps<'_> {
    /// Whether a line has to break at the byte `at`, and not only may: whether a piece starts there and
    /// what is before it is a line end: LF, CR with no LF after it, a form feed, a line tabulation, NEL,
    /// or a line or paragraph separator. The end of the text is no piece's start and is not asked here.
    pub fn is_mandatory(&self, at: usize) -> bool {
        let b = self.text().as_bytes();
        at > 0 && self.is_boundary(at) && (matches!(b[at - 1], b'\n' | b'\r' | 0x0B | 0x0C) || b[..at].ends_with(&[0xC2, 0x85]) || b[..at].ends_with(&[0xE2, 0x80, 0xA8]) || b[..at].ends_with(&[0xE2, 0x80, 0xA9]))
    }
}

// What a kind is to the kernel, a bit each.
/// A mark, which goes with what is before it.
pub(crate) const MARK: u8 = 1;
/// What no mark holds on to: a line end, a space.
pub(crate) const HARD: u8 = 2;
pub(crate) const SPACE: u8 = 4;
/// A kind seldom met: a chunk that has one goes by the table a code point at a time.
pub(crate) const RARE: u8 = 8;
/// A kind that does not say the state it leaves alone, and asks a few bits of the state before it.
pub(crate) const LINK: u8 = 16;
/// In a number: a digit starts one, and what a number may have in it carries it on.
pub(crate) const DIGIT: u8 = 32;
pub(crate) const WITHIN: u8 = 64;
/// A kind after which the kind alone does not say what a link asks: the state it left is looked at.
pub(crate) const DEEP: u8 = 128;
/// What the bits a link asks are held under, so that the index of its new state is below 128.
pub(crate) const CAP: u8 = 0x7F;
/// A kind the kernel has not told yet, and that of a byte that starts no code point.
pub(crate) const YET: u8 = 62;
#[cfg(target_arch = "x86_64")]
const NO: u8 = 63;

const BLOCKS: usize = 0x110000 / 64;

/// The tables, as the example `tables` wrote them: `uax14::table_bytes`. Those of the kernel are read by
/// a machine that has the kernel, and by no other.
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
struct Tables {
    /// The kind of an ASCII byte.
    ascii: &'static [u8; 128],
    /// By kind: 1 a mark, 2 what no mark holds on to; and the kind a mark is where it holds on to nothing.
    flags: &'static [u8; 64],
    alone: &'static [u8; 64],
    /// By kind, for the kernel: what it is, the bits above; the state it leaves where it says that alone;
    /// for a link the bits of the state before that it asks, and where its new states are in `new`; and
    /// those bits of the state a kind leaves, as far as the kind says them.
    kflags: &'static [u8; 64],
    reset: &'static [u8; 64],
    field: &'static [u8; 64],
    offset: &'static [u8; 64],
    left: &'static [u8; 64],
    /// The bits the links ask, by state; and the new state of a link, by its bits under `CAP` and its place.
    class: &'static [u8; 128],
    new: &'static [u8; 128],
    /// The kind of all code points under a lead of three bytes, and under a lead and the byte after it,
    /// where they are of one kind.
    whole: &'static [u8; 16],
    under: &'static [u8; 1024],
    /// The breaks as rectangles, eight a pair: a byte of bits by state, 128 of them, and by kind, 64; and
    /// of each pair the bits that are of breaks and those of cells that ask what follows.
    pairs: &'static [u8; 768],
    pair_bits: &'static [u8; 8],
    pairs_used: u8,
    start: u8,
    /// Of the bits a link asks, the one that says a number is on.
    number: u8,
    h2: u8,
    h3: u8,
    zwj: u8,
    /// The row of a block of 64 code points, two bytes each, and the rows: a kind a code point. And the
    /// rows with the two kinds of Hangul syllable as one, which the kernel reads.
    index: &'static [u8],
    rows: &'static [u8],
    merged: &'static [u8],
    /// By state and kind: the next state; and bit 0 a break before the code point, bit 1 that what
    /// follows has to be asked, and from bit 2 which asking it is.
    next: &'static [u8],
    meta: &'static [u8],
    /// By asking and the code point after: a bit by the one after that, whether a line may break. 63 is the end.
    look: &'static [u8],
}

impl Tables {
    const fn of(b: &'static [u8]) -> Tables {
        const fn part(b: &'static [u8], at: &mut usize, len: usize) -> &'static [u8] {
            let p = b.split_at(*at).1.split_at(len).0;
            *at += len;
            p
        }
        const fn fixed<const N: usize>(b: &'static [u8], at: &mut usize) -> &'static [u8; N] {
            match part(b, at, N).first_chunk() { Some(x) => x, None => panic!() }
        }
        const fn count(b: &'static [u8], at: &mut usize) -> usize {
            let x = fixed::<4>(b, at);
            u32::from_le_bytes(*x) as usize
        }
        let mut at = 0;
        let (rows, states, asks, _) = (count(b, &mut at), count(b, &mut at), count(b, &mut at), count(b, &mut at));
        let (ascii, flags, alone, kflags, reset, field, offset, left) = (fixed(b, &mut at), fixed(b, &mut at), fixed(b, &mut at), fixed(b, &mut at), fixed(b, &mut at), fixed(b, &mut at), fixed(b, &mut at), fixed(b, &mut at));
        let (class, new, whole, under, pairs, pair_bits) = (fixed(b, &mut at), fixed(b, &mut at), fixed(b, &mut at), fixed(b, &mut at), fixed(b, &mut at), fixed(b, &mut at));
        let few: &[u8; 8] = fixed(b, &mut at);
        let (index, rows, merged) = (part(b, &mut at, 2 * BLOCKS), part(b, &mut at, rows), part(b, &mut at, rows));
        let (next, meta, look) = (part(b, &mut at, 64 * states), part(b, &mut at, 64 * states), part(b, &mut at, 512 * asks));
        assert!(at == b.len());
        Tables { ascii, flags, alone, kflags, reset, field, offset, left, class, new, whole, under, pairs, pair_bits, start: few[0], number: few[1], h2: few[2], h3: few[3], zwj: few[4], pairs_used: few[5], index, rows, merged, next, meta, look }
    }

    /// Where the row of a block of 64 code points starts in the rows.
    #[inline(always)]
    fn row(&self, block: usize) -> usize {
        u16::from_le_bytes([self.index[2 * block], self.index[2 * block + 1]]) as usize * 64
    }

    /// The cell of a state and a kind: the next state, bit 8 a break, bit 9 that what follows has to be
    /// asked, and from bit 10 which asking.
    #[inline(always)]
    fn trans(&self, state: usize, kind: usize) -> usize {
        self.next[state << 6 | kind] as usize | (self.meta[state << 6 | kind] as usize) << 8
    }
}

static T: Tables = Tables::of(WRAPS);

/// The kind of the code point at `p`, by `rows`, and its length in bytes. The text is valid UTF-8.
#[inline(always)]
fn kind_at(rows: &[u8], b: &[u8], p: usize) -> (u8, usize) {
    let x = b[p] as usize;
    let next = |i: usize| b[p + i] as usize & 0x3F;
    let (c, len) = match x {
        ..0x80 => return (T.ascii[x], 1),
        ..0xE0 => ((x & 0x1F) << 6 | next(1), 2),
        ..0xF0 => ((x & 0x0F) << 12 | next(1) << 6 | next(2), 3),
        _ => ((x & 0x07) << 18 | next(1) << 12 | next(2) << 6 | next(3), 4),
    };
    (rows[T.row(c >> 6) + (c & 63)], len)
}

/// What the two code points after say, where the table could not: marks that hold on to what is before
/// them are passed over, as the rules pass them over.
#[cold]
fn ask_after(s: &[u8], mut i: usize, which: usize, before: usize) -> bool {
    let (mut seen, mut hard) = ([63usize; 2], T.flags[before] & HARD != 0);
    let mut n = 0;
    while n < 2 && i < s.len() {
        let (k, len) = kind_at(T.rows, s, i);
        i += len;
        if T.flags[k as usize] & MARK != 0 {
            if !hard { continue; }
            seen[n] = T.alone[k as usize] as usize;
            hard = false;
        } else {
            seen[n] = k as usize;
            hard = T.flags[k as usize] & HARD != 0;
        }
        n += 1;
    }
    let word = &T.look[(which * 64 + seen[0]) * 8..][..8];
    u64::from_le_bytes(word.try_into().unwrap()) >> seen[1] & 1 != 0
}

/// The bitmap by the table, a code point a step: the way every machine can go.
fn walk(s: &[u8], bits: &mut [u64]) {
    let (mut i, mut state) = (0, T.start as usize);
    while i < s.len() {
        let (k, len) = kind_at(T.rows, s, i);
        let e = T.trans(state, k as usize);
        let mut yes = e >> 8 & 1;
        if e & 0x200 != 0 { yes = ask_after(s, i + len, e >> 10, k as usize) as usize; }
        bits[i >> 6] |= (yes as u64) << (i & 63);
        state = e & 0xFF;
        i += len;
    }
    // The text starts a piece.
    if let Some(first) = bits.first_mut() { *first |= 1; }
}

/// The same 64 bytes at a step, over AVX-512 with VBMI2.
#[cfg(target_arch = "x86_64")]
mod wide {
    use super::*;
    use core::arch::x86_64::*;

    /// The shortest text the kernel is worth its setting up for: the last chunk goes by the table anyway.
    pub(super) const WORTH: usize = 192;

    /// Whether the machine has what this is written for.
    pub(super) fn fits() -> bool {
        is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512bw")
            && is_x86_feature_detected!("avx512vl")
            && is_x86_feature_detected!("avx512vbmi")
            && is_x86_feature_detected!("avx512vbmi2")
            && is_x86_feature_detected!("bmi2")
    }

    /// A bit at every byte a line may break before, but the first. `bits` is of zeros.
    ///
    /// Four turns over 32 chunks. The kinds. Then what the rules pass over is taken out, and what is left of
    /// every chunk is put after what was left of the one before: one row of kinds for the whole block, so
    /// that the one before a thing is the byte before it, whichever chunk it came from. Then the states, a
    /// row beside the kinds. Then the breaks, which read the row of states one byte back.
    ///
    /// # Safety
    ///
    /// The machine has what `fits` asks.
    #[allow(unsafe_op_in_unsafe_fn)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vbmi2,bmi1,bmi2,popcnt,lzcnt")]
    pub(super) unsafe fn breaks(s: &[u8], bits: &mut [u64]) {
        const BLOCK: usize = 32;
        const PAD: usize = 64;
            let load = |t: &[u8]| _mm512_loadu_si512(t.as_ptr() as *const _);
            let at = |c: u8| _mm512_set1_epi8(c as i8);
            // A table is loaded where its turn starts: a turn then holds its own tables in registers and no
            // other's, and a chunk reads none of them from memory.
            let pair = |j: usize| (&T.pairs[192 * j..][..128], &T.pairs[192 * j + 128..][..64], T.pair_bits[j], T.pair_bits[4 + j]);
            let shifted: [u8; 64] = core::array::from_fn(|j| (j as u8).saturating_sub(1));
            let mut rows = [(0xFFu8, 0u8, false, at(0)); 4];
            let mut leads = [(0xFFu8, at(YET)); 2];
            // The rows of the block: the kinds of what is left, and the state each leaves. The byte before the
            // first is of the block before.
            let (mut ks, mut sts) = ([0u8; PAD + 64 * BLOCK + 64], [0u8; PAD + 64 * BLOCK + 64]);
            sts[PAD - 1] = T.start;
            let (mut kept_kinds, mut kept_starts, mut kept_why) = ([at(0); BLOCK], [0u64; BLOCK], [0u8; BLOCK]);
            let (mut kept_items, mut kept_from, mut kept_many) = ([0u64; BLOCK], [0usize; BLOCK], [0u32; BLOCK]);
            let (mut kept_link, mut kept_digit, mut kept_within, mut kept_deep) = ([0u64; BLOCK], [0u64; BLOCK], [0u64; BLOCK], [0u64; BLOCK]);
            // Of the last code point: whether no mark holds on to it, where that is known; whether it is a space,
            // a ZWJ.
            let (mut hard, mut spaced, mut joined) = (Some(1u64), 0u64, false);
            // Of the last thing left: whether a number is on after it, whether it carried one on, whether it is
            // one whose state the link after it looks at; and whether the chunk before went one by one.
            let (mut on, mut carrying, mut deep_before, mut forced) = (0u64, 0u64, 0u64, true);
            let mut p = 0;
            let chunks = s.len().div_ceil(64);
            let mut first = 0;
            while first < chunks {
                let many_chunks = BLOCK.min(chunks - first);
                // The kinds.
                let (ascii_lo, ascii_hi) = (load(&T.ascii[..64]), load(&T.ascii[64..]));
                let whole = _mm512_broadcast_i32x4(_mm_loadu_si128(T.whole.as_ptr() as *const _));
                for c in 0..many_chunks {
                    let base = 64 * (first + c);
                    if base + 66 > s.len() { kept_why[c] = 3; continue; }
                    kept_why[c] = 0;
                    let v = load(&s[base..]);
                    let mut kinds = _mm512_permutex2var_epi8(ascii_lo, v, ascii_hi);
                    let high = _mm512_movepi8_mask(v) as u64;
                    if high == 0 { kept_kinds[c] = kinds; kept_starts[c] = !0; continue; }
                    let (v1, v2) = (load(&s[base + 1..]), load(&s[base + 2..]));
                    let lead = _mm512_cmpge_epu8_mask(v, at(0xC0));
                    kept_starts[c] = !high | lead;
                    kinds = _mm512_mask_mov_epi8(kinds, high, at(NO));
                    kinds = _mm512_mask_mov_epi8(kinds, lead, at(YET));
                    let three = lead & _mm512_cmplt_epu8_mask(v, at(0xF0)) & _mm512_cmpge_epu8_mask(v, at(0xE0));
                    kinds = _mm512_mask_mov_epi8(kinds, three, _mm512_shuffle_epi8(whole, _mm512_and_si512(v, at(15))));
                    let mut left = _mm512_cmpeq_epi8_mask(kinds, at(YET));
                    if left != 0 && leads[0].0 != 0xFF {
                        for &(x, under) in &leads { kinds = _mm512_mask_mov_epi8(kinds, _mm512_cmpeq_epi8_mask(v, at(x)), _mm512_permutexvar_epi8(v1, under)); }
                        left = _mm512_cmpeq_epi8_mask(kinds, at(YET));
                    }
                    let hit = |r: &(u8, u8, bool, __m512i)| _mm512_cmpeq_epi8_mask(v, at(r.0)) & if r.2 { !0 } else { _mm512_cmpeq_epi8_mask(v1, at(r.1)) };
                    if left != 0 {
                        for r in &rows { kinds = _mm512_mask_mov_epi8(kinds, hit(r), _mm512_permutexvar_epi8(if r.2 { v1 } else { v2 }, r.3)); }
                        left = _mm512_cmpeq_epi8_mask(kinds, at(YET));
                    }
                    if left != 0 {
                        let mut hits = [0u32; 4];
                        for (r, n) in rows.iter().zip(&mut hits) { *n = hit(r).count_ones(); }
                        let lead_hits = [_mm512_cmpeq_epi8_mask(v, at(leads[0].0)).count_ones(), _mm512_cmpeq_epi8_mask(v, at(leads[1].0)).count_ones()];
                        let mut one = [0u8; 64];
                        _mm512_storeu_si512(one.as_mut_ptr() as *mut _, kinds);
                        let (mut new, mut new_lead) = (0, false);
                        while left != 0 {
                            let j = left.trailing_zeros() as usize;
                            left &= left - 1;
                            one[j] = kind_at(T.merged, s, base + j).0;
                            let (x, y) = (s[base + j], s[base + j + 1]);
                            if x & 0xF0 == 0xE0 && T.under[(x as usize & 15) << 6 | y as usize & 63] != YET {
                                if !new_lead && leads.iter().all(|l| l.0 != x) {
                                    leads[(lead_hits[1] < lead_hits[0]) as usize] = (x, load(&T.under[(x as usize & 15) << 6..][..64]));
                                    new_lead = true;
                                }
                                continue;
                            }
                            if new == 2 || x >= 0xF0 { continue; }
                            let (block, next, two) = if x < 0xE0 { (x as usize & 0x1F, 0, true) } else { ((x as usize & 0x0F) << 6 | y as usize & 0x3F, y, false) };
                            if rows.iter().any(|r| r.0 == x && (two || r.1 == y)) { continue; }
                            let k = (0..4).min_by_key(|&k| hits[k]).unwrap();
                            hits[k] = u32::MAX;
                            rows[k] = (x, next, two, load(&T.merged[T.row(block)..][..64]));
                            new += 1;
                        }
                        kinds = load(&one);
                    }
                    kept_kinds[c] = kinds;
                }
                // What the rules pass over is taken out, and what is left goes to the end of the row. A chunk that
                // is to go one by one leaves one place in the row, for the state it will have left.
                let mut end = PAD;
                let (flags, alone) = (load(T.kflags), load(T.alone));
                for c in 0..many_chunks {
                    kept_from[c] = end;
                    if kept_why[c] != 0 { kept_many[c] = 1; end += 1; hard = None; continue; }
                    let (mut kinds, starts) = (kept_kinds[c], kept_starts[c]);
                    let f = _mm512_permutexvar_epi8(kinds, flags);
                    let spaces = _mm512_test_epi8_mask(f, at(SPACE));
                    let last = 63 - starts.leading_zeros();
                    let (mut marks, mut deep) = (0u64, 0u64);
                    let (was_joined, was_hard) = (joined, hard);
                    (joined, hard) = (false, None);
                    // Seldom: a mark, a kind that goes one by one, one whose state is looked at.
                    if _mm512_test_epi8_mask(f, at(MARK | RARE | DEEP)) != 0 {
                        marks = _mm512_test_epi8_mask(f, at(MARK));
                        deep = _mm512_test_epi8_mask(f, at(DEEP));
                        if _mm512_test_epi8_mask(f, at(RARE)) != 0 { kept_why[c] = 1; joined = _mm512_cmpeq_epi8_mask(kinds, at(T.zwj)) >> last & 1 != 0; }
                    }
                    if was_joined { kept_why[c] = 1; }
                    let space = _pext_u64(spaces, starts);
                    let mut gone = space & (space << 1 | spaced);
                    if marks != 0 {
                        let firms = _mm512_test_epi8_mask(f, at(HARD));
                        let (mark, firm) = (_pext_u64(marks, starts), _pext_u64(firms, starts));
                        // Whether the code point before the chunk lets a mark hold on, asked only now if no chunk said.
                        let before = was_hard.unwrap_or_else(|| {
                            let mut q = 64 * (first + c);
                            if q == 0 { return 1; }
                            q -= 1;
                            while s[q] & 0xC0 == 0x80 { q -= 1; }
                            (T.flags[kind_at(T.rows, s, q).0 as usize] & HARD != 0) as u64
                        });
                        let lone = mark & (firm << 1 | before);
                        gone |= mark & !lone;
                        kinds = _mm512_mask_mov_epi8(kinds, _pdep_u64(lone, starts), _mm512_permutexvar_epi8(kinds, alone));
                        hard = Some(firms >> last & 1);
                    }
                    spaced = spaces >> last & 1;
                    if kept_why[c] != 0 { kept_many[c] = 1; end += 1; continue; }
                    let items = _pdep_u64(!gone, starts);
                    _mm512_storeu_si512(ks.as_mut_ptr().add(end) as *mut _, _mm512_maskz_compress_epi8(items, kinds));
                    kept_items[c] = items;
                    kept_many[c] = items.count_ones();
                    end += kept_many[c] as usize;
                    let within = _mm512_test_epi8_mask(f, at(WITHIN));
                    kept_link[c] = _pext_u64(_mm512_test_epi8_mask(f, at(LINK)), items);
                    kept_within[c] = _pext_u64(within, items);
                    kept_digit[c] = if within != 0 { _pext_u64(_mm512_test_epi8_mask(f, at(DIGIT)), items) } else { 0 };
                    kept_deep[c] = _pext_u64(deep, items);
                }
                // The states.
                let (reset, field, offset, by_kind) = (load(T.reset), load(T.field), load(T.offset), load(T.left));
                let (new_lo, new_hi, cap, number) = (load(&T.new[..64]), load(&T.new[64..]), at(CAP), at(T.number));
                for c in 0..many_chunks {
                    let i = first + c;
                    let base = 64 * i;
                    let (from, n) = (kept_from[c], kept_many[c]);
                    let mut why = kept_why[c];
                    if why == 0 { 'wide: {
                        if n == 0 { break 'wide; }
                        let k = load(&ks[from..]);
                        let (link, digit, within, deep) = (kept_link[c], kept_digit[c], kept_within[c], kept_deep[c]);
                        let mut st = _mm512_permutexvar_epi8(k, reset);
                        if link != 0 {
                            // Whether a number is on after each: a digit's bit runs up through what carries it on,
                            // as a rook's ray up a file to the first piece in its way. One addition.
                            let start = (digit << 1 | on) & within;
                            let carried = (start.wrapping_add(within) ^ within) & within;
                            // The bits of the state before, by the kind before, which is the byte before in the row.
                            let mut asks = _mm512_permutexvar_epi8(load(&ks[from - 1..]), by_kind);
                            asks = _mm512_mask_blend_epi8(carried << 1 | carrying, asks, _mm512_xor_si512(asks, number));
                            let (own, room) = (_mm512_permutexvar_epi8(k, field), _mm512_permutexvar_epi8(k, offset));
                            let index = |asks: __m512i| _mm512_or_si512(_mm512_min_epu8(_mm512_and_si512(asks, own), cap), room);
                            st = _mm512_mask_mov_epi8(st, link, _mm512_permutex2var_epi8(new_lo, index(asks), new_hi));
                            // A link after a kind that does not say enough asks the state that kind left, and so
                            // do the links a chunk starts with after one that went one by one: a run of such is
                            // settled one a turn.
                            let mut need = link & (deep << 1 | deep_before);
                            if forced { need |= link & !link.wrapping_add(1); }
                            if need != 0 {
                                let (mut known, mut turns) = (!need, 0);
                                while known != !0 {
                                    if turns == 8 { why = 2; break 'wide; }
                                    turns += 1;
                                    let before = _mm512_mask_set1_epi8(_mm512_permutexvar_epi8(load(&shifted), st), 1, sts[from - 1] as i8);
                                    let found = _mm512_permutex2var_epi8(new_lo, index(_mm512_permutex2var_epi8(load(&T.class[..64]), before, load(&T.class[64..]))), new_hi);
                                    let can = !known & (known << 1 | 1);
                                    st = _mm512_mask_mov_epi8(st, can, found);
                                    known |= can;
                                }
                            }
                            carrying = carried >> (n - 1) & 1;
                        } else {
                            carrying = 0;
                        }
                        // Whether a number is on after the last: it carried one on, or is a digit, which where
                        // nothing in the chunk carries was not asked of the chunk and is asked of the last alone.
                        on = carrying | (T.kflags[ks[from + n as usize - 1] as usize] & DIGIT != 0) as u64;
                        _mm512_storeu_si512(sts.as_mut_ptr().add(from) as *mut _, st);
                        deep_before = deep >> (n - 1) & 1;
                        forced = false;
                        p = base + 64;
                    } }
                    if why != 0 {
                        kept_why[c] = why;
                        let mut state = sts[from - 1];
                        if p < base { p = base; }
                        while p < s.len() && s[p] & 0xC0 == 0x80 { p += 1; }
                        // The two kinds of syllable were one: which it was is asked now that it may matter.
                        if state == T.reset[T.h2 as usize] {
                            let mut q = p;
                            while q > 0 {
                                q -= 1;
                                while s[q] & 0xC0 == 0x80 { q -= 1; }
                                let k = kind_at(T.rows, s, q).0;
                                if T.flags[k as usize] & MARK != 0 { continue; }
                                if k == T.h3 { state = T.reset[T.h3 as usize]; }
                                break;
                            }
                        }
                        while p < (base + 64).min(s.len()) {
                            let (k, len) = kind_at(T.rows, s, p);
                            let e = T.trans(state as usize, k as usize);
                            let mut yes = e >> 8 & 1;
                            if e & 0x200 != 0 { yes = ask_after(s, p + len, e >> 10, k as usize) as usize; }
                            bits[p >> 6] |= (yes as u64) << (p & 63);
                            state = e as u8;
                            p += len;
                        }
                        // The state it left stands in the row where the last of its things would.
                        sts[from + n as usize - 1] = state;
                        (on, carrying, deep_before, forced) = (0, 0, 0, true);
                    }
                }
                // The breaks: the state before a thing is one byte back in the row of states.
                let table = |j: usize| (load(&pair(j).0[..64]), load(&pair(j).0[64..]), load(pair(j).1), at(pair(j).2), at(pair(j).3));
                let (p0, p1, p2, p3) = (table(0), table(1), table(2), table(3));
                let (more, asks1) = (T.pairs_used > 3, pair(1).3 != 0);
                for c in 0..many_chunks {
                    if kept_why[c] != 0 { continue; }
                    let (from, n, items) = (kept_from[c], kept_many[c], kept_items[c]);
                    if n == 0 { continue; }
                    let valid = if n == 64 { !0 } else { (1u64 << n) - 1 };
                    let (k, was) = (load(&ks[from..]), load(&sts[from - 1..]));
                    let met = |t: &(__m512i, __m512i, __m512i, __m512i, __m512i)| _mm512_and_si512(_mm512_permutex2var_epi8(t.0, was, t.1), _mm512_permutexvar_epi8(k, t.2));
                    let (m0, m1, m2) = (met(&p0), met(&p1), met(&p2));
                    let mut yes = _mm512_or_si512(_mm512_or_si512(_mm512_and_si512(m0, p0.3), _mm512_and_si512(m1, p1.3)), _mm512_and_si512(m2, p2.3));
                    let mut ask = _mm512_and_si512(m2, p2.4);
                    if asks1 { ask = _mm512_or_si512(ask, _mm512_and_si512(m1, p1.4)); }
                    if more {
                        let m3 = met(&p3);
                        yes = _mm512_or_si512(yes, _mm512_and_si512(m3, p3.3));
                        ask = _mm512_or_si512(ask, _mm512_and_si512(m3, p3.4));
                    }
                    let mut yes = _mm512_test_epi8_mask(yes, yes) & valid;
                    let mut ask = _mm512_test_epi8_mask(ask, ask) & valid;
                    while ask != 0 {
                        let j = ask.trailing_zeros() as usize;
                        ask &= ask - 1;
                        let q = 64 * (first + c) + _pdep_u64(1 << j, items).trailing_zeros() as usize;
                        let kind = ks[from + j] as usize;
                        let e = T.trans(sts[from + j - 1] as usize, kind);
                        let len = match s[q] { ..0x80 => 1, ..0xE0 => 2, ..0xF0 => 3, _ => 4 };
                        if ask_after(s, q + len, e >> 10, kind) { yes |= 1 << j } else { yes &= !(1 << j) }
                    }
                    bits[first + c] = _pdep_u64(yes, items);
                }
                // The last of the row is what the next block's first has before it.
                ks[PAD - 1] = ks[end - 1];
                sts[PAD - 1] = sts[end - 1];
                first += many_chunks;
            }
    }
}
