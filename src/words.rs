//! Words, as a bitmap of where they start: the word boundaries of UAX #29, with no tailoring.
//!
//! The rules read as one formula once two things are seen. What they pass over, Extend and Format and ZWJ,
//! is passed over wherever it stands but at the start of a line; and of what is left a word is a run of
//! letters, digits, Katakana and the signs that join them, cut only between Katakana and a letter or a
//! digit. An apostrophe, a full stop, a comma or a quote between two of a kind is passed over as well:
//! six rules are that one. All else is a word of its own.
//!
//! "The one before that is not passed over" is an addition, as in a string the end of a run of backslashes
//! is: the bytes passed over are a run of ones, a bit added at its start comes out past its end, and what
//! comes out of a chunk the next chunk adds. So a chunk of 64 bytes is a dozen additions and no loop over
//! its code points, once it has their classes.
//!
//! The classes are looked up 64 bytes at once where the text lets them. Of ASCII in a table of 128. Past
//! ASCII a class is a matter of the last byte once the bytes before it are known, a row of 64 classes; a
//! text keeps to a few rows, a script has two or three, and the four it used last are kept: a code point
//! of one of them is looked up with the rest, by its last byte. A lead of three bytes whose 4096 code
//! points are all of a class, ideographs or Hangul, needs no row. What is left is looked up one by one,
//! and its row kept for the next chunk.

use crate::classify::WORDS;
use crate::pieces::Pieces;
use hakmem::Lanes;
use hakmem::isa::Isa;

/// The words of a text by the default rules of UAX #29: letters and digits with what joins them, and every
/// space, sign and line end a piece of its own, so that the pieces are all of the text.
///
/// ```
/// let words = zwj::words("Don't pay 3.50, o\u{308}k?");
/// assert!(words.iter().eq(["Don't", " ", "pay", " ", "3.50", ",", " ", "o\u{308}k", "?"]));
/// ```
pub fn words(text: &str) -> Words<'_> {
    let mut bits = vec![0u64; text.len().div_ceil(64)];
    hakmem::dispatch!(|cpu| starts(cpu, text.as_bytes(), &mut bits));
    Pieces::from_bits(text, bits)
}

/// A text and where its words start.
pub type Words<'a> = Pieces<'a>;

// The classes, as `ucd::WBS` numbers them.
const CR: u8 = 1;
const LF: u8 = 2;
const NEWLINE: u8 = 3;
const EXTEND: u8 = 4;
const ZWJ: u8 = 5;
const FORMAT: u8 = 6;
const RI: u8 = 7;
const KATAKANA: u8 = 8;
const HEBREW: u8 = 9;
const ALETTER: u8 = 10;
const SQ: u8 = 11;
const DQ: u8 = 12;
const MID_NUM_LET: u8 = 13;
const MID_LETTER: u8 = 14;
const MID_NUM: u8 = 15;
const NUMERIC: u8 = 16;
const EXTEND_NUM_LET: u8 = 17;
const WSEG: u8 = 18;
const PICT: u8 = 19;
const ALETTER_PICT: u8 = 20;
/// No class: a byte that starts no code point, or is past the text.
const NONE: u8 = 0xFF;
/// A class not known yet: a code point of a row that is not kept.
const PENDING: u8 = 0xFE;

const BLOCKS: usize = 0x110000 / 64;

/// The class of a code point.
const fn class(c: u32) -> u8 {
    let b = 2 * (c >> 6) as usize;
    let row = WORDS[b] as usize | (WORDS[b + 1] as usize) << 8;
    WORDS[2 * BLOCKS + 64 * row + (c & 63) as usize]
}

/// The classes of ASCII, which most of most texts is.
const ASCII: [u8; 128] = {
    let mut t = [0u8; 128];
    let mut c = 0;
    while c < 128 { t[c] = class(c as u32); c += 1; }
    t
};

/// By the low four bits of a lead of three bytes, the class of all its 4096 code points, where they have one.
const WHOLE: [u8; 16] = {
    let mut t = [PENDING; 16];
    let mut lead = 0;
    while lead < 16 {
        let (first, mut c, mut same) = (class(lead << 12), lead << 12, true);
        while c < (lead + 1) << 12 { same &= class(c) == first; c += 1; }
        if same { t[lead as usize] = first; }
        lead += 1;
    }
    t
};

/// A row kept: the lead its code points have and, of three bytes, the byte after it; and its 64 classes.
#[derive(Clone, Copy)]
struct Row<V> { lead: V, next: V, two: V, classes: V }

/// The class of the code point that starts at byte `p` of a text.
#[inline(always)]
fn class_at(b: &[u8], p: usize) -> u8 {
    let x = b[p] as u32;
    let next = |i: usize| b[p + i] as u32 & 0x3F;
    match x {
        ..0x80 => ASCII[x as usize],
        ..0xE0 => class((x & 0x1F) << 6 | next(1)),
        ..0xF0 => class((x & 0x0F) << 12 | next(1) << 6 | next(2)),
        _ => class((x & 0x07) << 18 | next(1) << 12 | next(2) << 6 | next(3)),
    }
}

/// What an addition hands the next chunk: the bit moved out of the top, and the carry.
#[derive(Clone, Copy, Default)]
struct Run { top: u64, carry: bool }

/// For every bit of `x`, the first byte after it that is not passed over: where the next code point that
/// counts starts. The bytes passed over are a run of ones; the bit, moved up by one, is added at the run's
/// start, and the sum has a one past its end and nowhere else outside the runs.
#[inline(always)]
fn after(x: u64, pass: u64, k: &mut Run) -> u64 {
    let t = x << 1 | k.top;
    let (s, c1) = pass.overflowing_add(t & pass);
    let (s, c2) = s.overflowing_add(k.carry as u64);
    *k = Run { top: x >> 63, carry: c1 | c2 };
    (t | s) & !pass
}

/// What a chunk hands the next: a run for every addition, whether the text starts here, and whether the
/// last code point that counts is the first of a pair of regional indicators.
#[derive(Default)]
struct Kept { nl: Run, cr: Run, zwj: Run, wseg: Run, letter: Run, hebrew: Run, digit: Run, katakana: Run, joiner: Run, in_word: Run, in_number: Run, in_hebrew: Run, flag: bool }

#[inline(always)]
fn starts<I: Isa>(cpu: I, bytes: &[u8], bits: &mut [u64]) {
    let mut k = Kept::default();
    // The text starts a line.
    let mut first = 1u64;
    let at = |c: u8| I::U8x64::splat(cpu, c);
    let (low, high) = (I::U8x64::load(cpu, &ASCII[..64]), I::U8x64::load(cpu, &ASCII[64..]));
    // No byte of a text is 0xFF: a row that no code point has.
    let mut rows = [Row { lead: at(0xFF), next: at(0), two: at(0), classes: at(0) }; 4];
    for i in 0..bits.len() {
        // The classes of what was looked up one by one, a bit a code point.
        let mut one = [0u64; 21];
        let v = if 64 * i + 66 <= bytes.len() {
            let load = |d: usize| I::U8x64::load(cpu, &bytes[64 * i + d..64 * i + d + 64]);
            let (v, v1, v2) = (load(0), load(1), load(2));
            let lead = v.cmp_ge(at(0xC0));
            let mut classes = low.permute(v).blend(high.permute(v), v.cmp_ge(at(64)));
            classes = classes.blend(at(NONE), v.cmp_ge(at(0x80))).blend(at(PENDING), lead);
            classes = classes.blend(v.and(at(15)).lut16(WHOLE), lead.and(v.cmp_lt(at(0xF0))).and(v.cmp_ge(at(0xE0))));
            let mut hits = [0u32; 4];
            for (r, n) in rows.iter().zip(&mut hits) {
                let hit = v.cmp_eq(r.lead).and(v1.cmp_eq(r.next).or(r.two));
                classes = classes.blend(r.classes.permute(v2.blend(v1, r.two)), hit);
                *n = hit.to_bitmask().count_ones();
            }
            let mut left = classes.cmp_eq(at(PENDING)).to_bitmask();
            // The first two rows met that are not kept take the place of the two that this chunk used least.
            let mut new = 0;
            while left != 0 {
                let p = 64 * i + left.trailing_zeros() as usize;
                let bit = left & left.wrapping_neg();
                left ^= bit;
                one[class_at(bytes, p) as usize] |= bit;
                let (x, y) = (bytes[p], bytes[p + 1]);
                if new == 2 || x >= 0xF0 { continue; }
                let (block, next, two) = if x < 0xE0 { (x as usize & 0x1F, 0, 0xFF) } else { ((x as usize & 0x0F) << 6 | y as usize & 0x3F, y, 0) };
                let known = |r: &Row<I::U8x64>| r.lead == at(x) && (two != 0 || r.next == at(y));
                if rows.iter().any(known) { continue; }
                let row = WORDS[2 * block] as usize | (WORDS[2 * block + 1] as usize) << 8;
                let k = (0..4).min_by_key(|&k| hits[k]).unwrap();
                hits[k] = u32::MAX;
                rows[k] = Row { lead: at(x), next: at(next), two: at(two), classes: I::U8x64::load(cpu, &WORDS[2 * BLOCKS + 64 * row..][..64]) };
                new += 1;
            }
            classes
        } else {
            // The end of the text, where the bytes after a chunk are not there to be read: one by one.
            let chunk = &bytes[64 * i..];
            let mut classes = [NONE; 64];
            for (j, &x) in chunk.iter().enumerate().take(64) {
                if x < 0x80 { classes[j] = ASCII[x as usize]; } else if x >= 0xC0 { classes[j] = class_at(bytes, 64 * i + j); }
            }
            I::U8x64::load(cpu, &classes)
        };
        let is = |c: u8| v.cmp_eq(at(c)).to_bitmask() | one.get(c as usize).copied().unwrap_or(0);
        let later = is(NONE);
        let (cr, lf) = (is(CR), is(LF));
        let nl = cr | lf | is(NEWLINE);
        // What is passed over, but for what starts a line: that is a code point as any other, of no class.
        let line = after(nl, later, &mut k.nl) | core::mem::take(&mut first);
        let (zwj, wseg) = (is(ZWJ), is(WSEG));
        let over = (is(EXTEND) | zwj | is(FORMAT)) & !line;
        let pass = later | over;
        let (hebrew, aletter_pict) = (is(HEBREW), is(ALETTER_PICT));
        let letter = hebrew | is(ALETTER) | aletter_pict;
        let (digit, katakana, joiner) = (is(NUMERIC), is(KATAKANA), is(EXTEND_NUM_LET));
        let (sq, dq) = (is(SQ), is(DQ));
        let mid = is(MID_NUM_LET) | sq;
        // The class of the one before, of those that count.
        let (letter_, hebrew_, digit_) = (after(letter, pass, &mut k.letter), after(hebrew, pass, &mut k.hebrew), after(digit, pass, &mut k.digit));
        let (katakana_, joiner_) = (after(katakana, pass, &mut k.katakana), after(joiner, pass, &mut k.joiner));
        // A run of what words are made of, cut between Katakana and a letter or a digit.
        let (plain, plain_) = (letter | digit, letter_ | digit_);
        let mut glued = (plain_ | katakana_ | joiner_) & (plain | katakana | joiner) & !(katakana_ & plain) & !(plain_ & katakana);
        // A sign between two of a kind: no boundary after it, here, and none before it, which is said
        // once the one after it is seen. A Hebrew letter keeps an apostrophe whatever is after.
        let in_word = after((is(MID_LETTER) | mid) & letter_, pass, &mut k.in_word) & letter;
        let in_number = after((is(MID_NUM) | mid) & digit_, pass, &mut k.in_number) & digit;
        let in_hebrew = after(dq & hebrew_, pass, &mut k.in_hebrew) & hebrew;
        let between = in_word | in_number | in_hebrew;
        glued |= between | hebrew_ & sq;
        // Regional indicators go by twos from where their run begins. Seldom: one by one.
        let flags = is(RI);
        if flags != 0 || k.flag {
            let mut b = !pass;
            while b != 0 {
                let bit = b & b.wrapping_neg();
                let second = flags & bit != 0 && k.flag;
                if second { glued |= bit; }
                k.flag = flags & bit != 0 && !second;
                b ^= bit;
            }
        }
        // What stands right before, passed over or not: CR LF, a ZWJ and a pictograph, two spaces.
        let pict = is(PICT) | aletter_pict;
        let tied = after(cr, later, &mut k.cr) & lf | after(zwj, later, &mut k.zwj) & pict | after(wseg, later, &mut k.wseg) & wseg;
        bits[i] = !pass & !tied & (line | nl | !glued);
        // The boundary before the sign between two of a kind: the sign is the last before here that counts.
        let mut b = between;
        while b != 0 {
            let mut q = 64 * i + b.trailing_zeros() as usize;
            loop {
                q -= 1;
                while bytes[q] & 0xC0 == 0x80 { q -= 1; }
                if !matches!(class_at(bytes, q), EXTEND | ZWJ | FORMAT) { break; }
            }
            bits[q / 64] &= !(1 << (q % 64));
            b &= b - 1;
        }
    }
}
