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
//! points are all of a class, ideographs or Hangul, needs no row; and where the 64 under a lead and the
//! byte after it are of one class, the rest of Hangul and the kana, two leads are kept with the classes
//! under them. What is left is looked up one by one, and its row kept for the next chunk.
//!
//! With AVX-512 and GFNI the masks of a chunk are not asked a class at a time. A table says eight things
//! of a class, a bit each; the bits of 64 classes are turned on their side, eight bytes by a matrix and
//! the bytes by a shuffle, and each of the eight is a 64-bit lane of one register. The lanes are laid so
//! that a rule stays in its lane, what the one before is over what this one must be, and all the
//! additions of a step are one.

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
    let (mut bits, mut like) = (vec![0u64; text.len().div_ceil(64)], vec![0u64; text.len().div_ceil(64)]);
    #[cfg(target_arch = "x86_64")]
    if wide::fits() {
        // SAFETY: the machine has what the kernel is written for.
        unsafe { wide::starts(text.as_bytes(), &mut bits, &mut like) };
        return Words { pieces: Pieces::from_bits(text, bits), like };
    }
    hakmem::dispatch!(|cpu| starts(cpu, text.as_bytes(), &mut bits, &mut like));
    Words { pieces: Pieces::from_bits(text, bits), like }
}

/// [`words`] the way every machine can go, for the tests of a machine that has a shorter one.
#[doc(hidden)]
pub fn words_portable(text: &str) -> Words<'_> {
    let (mut bits, mut like) = (vec![0u64; text.len().div_ceil(64)], vec![0u64; text.len().div_ceil(64)]);
    hakmem::dispatch!(|cpu| starts(cpu, text.as_bytes(), &mut bits, &mut like));
    Words { pieces: Pieces::from_bits(text, bits), like }
}

/// A text and where its words start: the pieces between the word boundaries, all of them, the spaces and
/// the signs between words too. It is read as [`Pieces`] are. Of the pieces, those that start with a
/// letter or a digit are the words one searches for: [`tokens`](Self::tokens).
#[derive(Debug)]
pub struct Words<'a> {
    pieces: Pieces<'a>,
    /// A bit where a piece starts that is a word.
    like: Vec<u64>,
}

impl<'a> core::ops::Deref for Words<'a> {
    type Target = Pieces<'a>;
    fn deref(&self) -> &Pieces<'a> {
        &self.pieces
    }
}

impl<'a> Words<'a> {
    /// The pieces that are words: those that start with a letter, a digit or an underscore, an ideograph
    /// or a kana among the letters. What is between them, spaces, signs, pictographs, is left out.
    ///
    /// ```
    /// let words = zwj::words("Don't pay 3.50, ok?");
    /// assert!(words.tokens().eq(["Don't", "pay", "3.50", "ok"]));
    /// ```
    pub fn tokens(&self) -> Tokens<'_, 'a> {
        Tokens { text: self.pieces.text(), bits: self.pieces.bits(), like: &self.like, word: 0, run: Run::default(), starts: [0; KEPT], ends: [0; KEPT], at: 0, started: 0, ended: 0 }
    }

    /// Whether the piece that starts at byte `at` is a word. False where no piece starts.
    pub fn is_word(&self, at: usize) -> bool {
        self.like.get(at / 64).is_some_and(|w| w >> (at % 64) & 1 == 1)
    }

    /// The bitmap of the words: bit `i % 64` of word `i / 64` is set where a piece starts at byte `i` that
    /// is a word. A subset of [`bits`](Pieces::bits).
    pub fn word_bits(&self) -> &[u64] {
        &self.like
    }
}

/// How many words of the bitmaps are read at once for the words of a text, and how many starts and ends
/// are kept of them: one of each for a byte, a start left over whose end is yet to come, and room for the
/// sixteen that are written whether they are there or not.
const AHEAD: usize = 4;
const KEPT: usize = 1 + 64 * AHEAD + 16;

/// The pieces of a text that are words, from first to last: [`Words::tokens`].
///
/// A word ends at the first start of a piece after its own, which is the addition of the kernel once
/// more: a bit at every start of a word, passed over what starts no piece. So the starts are one bitmap
/// and the ends another, and the two are read a few words at once into two lists, whose `k`th are a
/// word. Reading a list asks nothing of what the text is; walking the bits a word at a time would guess
/// at every word of the bitmap how many it has, and guess wrong.
#[derive(Debug, Clone)]
pub struct Tokens<'w, 'a> {
    text: &'a str,
    bits: &'w [u64],
    like: &'w [u64],
    /// The word of the bitmaps to read next, and what the addition hands it.
    word: usize,
    run: Run,
    starts: [usize; KEPT],
    ends: [usize; KEPT],
    /// The word to give next, and how many starts and ends are in the lists.
    at: usize,
    started: usize,
    ended: usize,
}

/// Where the bits of `m` are, after the `n` of `out`: the first sixteen written without asking how many
/// there are, as most often there are fewer.
#[inline(always)]
fn places(out: &mut [usize; KEPT], n: &mut usize, base: usize, mut m: u64) {
    let count = m.count_ones() as usize;
    let mut place = || { let p = base + m.trailing_zeros() as usize; m &= m.wrapping_sub(1); p };
    let first: &mut [usize; 16] = out[*n..].first_chunk_mut().unwrap();
    for o in first.iter_mut().take(8) { *o = place(); }
    if count > 8 {
        for o in first.iter_mut().skip(8) { *o = place(); }
        for o in out[*n..][16..count.max(16)].iter_mut() { *o = place(); }
    }
    *n += count;
}

impl Tokens<'_, '_> {
    /// Reads on in the bitmaps until a word is in the lists. False at the end of the text.
    #[inline(never)]
    fn more(&mut self) -> bool {
        // A start whose end is not read yet stays, the first of the lists.
        self.starts.copy_within(self.at..self.started, 0);
        (self.at, self.started, self.ended) = (0, self.started - self.at, 0);
        // The text ends a piece too: a bit past its last byte, in a word the bitmaps may not have.
        let last = self.text.len() / 64;
        while self.ended == 0 && self.word <= last {
            for w in self.word..(self.word + AHEAD).min(last + 1) {
                let bits = self.bits.get(w).copied().unwrap_or(0) | ((w == last) as u64) << (self.text.len() % 64);
                let like = self.like.get(w).copied().unwrap_or(0);
                places(&mut self.starts, &mut self.started, 64 * w, like);
                places(&mut self.ends, &mut self.ended, 64 * w, after(like, !bits, &mut self.run));
            }
            self.word = (self.word + AHEAD).min(last + 1);
        }
        self.ended != 0
    }
}

impl<'a> Iterator for Tokens<'_, 'a> {
    type Item = &'a str;

    #[inline]
    fn next(&mut self) -> Option<&'a str> {
        if self.at == self.ended && !self.more() { return None; }
        let k = self.at;
        self.at += 1;
        Some(&self.text[self.starts[k]..self.ends[k]])
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let n = self.started - self.at + self.like.get(self.word..).map_or(0, |l| l.iter().map(|w| w.count_ones() as usize).sum());
        (n, Some(n))
    }

    fn count(self) -> usize {
        self.size_hint().0
    }
}

impl ExactSizeIterator for Tokens<'_, '_> {}
impl core::iter::FusedIterator for Tokens<'_, '_> {}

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
/// A letter of no class in the rules: it only says that its piece is a word.
const OTHER_LETTER: u8 = 21;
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

/// By the low four bits of a lead of three bytes and the low six of the byte after it: the class all 64
/// code points under the two have, or `mixed` where they are not of one.
const fn under(mixed: u8) -> [[u8; 64]; 16] {
    let mut t = [[mixed; 64]; 16];
    let mut block = 0;
    while block < 1024 {
        let (c, mut o, mut same) = ((block as u32) << 6, 1, true);
        while o < 64 { same &= class(c + o) == class(c); o += 1; }
        // A space is told from a space by the bytes it has: of those no 64 are alike.
        assert!(!same || class(c) != WSEG);
        if same { t[block >> 6][block & 63] = class(c); }
        block += 1;
    }
    t
}

/// By the low four bits of a lead of three bytes, the class of all its 4096 code points, where they have
/// one: ideographs, and most of Hangul.
const fn whole(mixed: u8) -> [u8; 16] {
    let (under, mut t, mut lead) = (under(mixed), [mixed; 16], 0);
    while lead < 16 {
        let (mut next, mut same) = (1, under[lead][0] != mixed);
        while next < 64 { same &= under[lead][next] == under[lead][0]; next += 1; }
        if same { t[lead] = under[lead][0]; }
        lead += 1;
    }
    t
}

// A class as eight bits, for the way that asks its masks with compares: eight masks of a chunk then say
// every class the rules ask. A letter, a digit, what is passed over, a line end, a sign; two bits that tell
// the classes of each of those apart, and of a sign say what it may stand between; and one for what is
// none of them.
const L: u8 = 1;
const D: u8 = 2;
const V: u8 = 4;
const N: u8 = 8;
const S: u8 = 16;
const A: u8 = 32;
const B: u8 = 64;
const X: u8 = 128;
/// The bits of a class, by its number.
const BITS: [u8; 22] = {
    let mut t = [0; 22];
    let of: [(u8, u8); 21] = [
        (CR, N | A), (LF, N | B), (NEWLINE, N), (EXTEND, V), (ZWJ, V | A), (FORMAT, V), (RI, X | A), (PICT, X | B),
        (ALETTER, L), (HEBREW, L | A), (ALETTER_PICT, L | B), (NUMERIC, D), (KATAKANA, B), (EXTEND_NUM_LET, A | B), (WSEG, A),
        (OTHER_LETTER, L | A | B),
        (DQ, S), (MID_LETTER, S | A), (MID_NUM, S | B), (MID_NUM_LET, S | A | B), (SQ, S | A | B | D),
    ];
    let mut i = 0;
    while i < of.len() { t[of[i].0 as usize] = of[i].1; i += 1; }
    t
};
/// The bits of no class: a byte that starts no code point, or is past the text.
const NO: u8 = X;
/// The bits of a class not known yet.
const YET: u8 = X | A | B;

/// A table of classes as a table of their bits.
const fn bits<const K: usize>(t: [u8; K]) -> [u8; K] {
    let (mut o, mut i) = ([YET; K], 0);
    while i < K { if t[i] != PENDING { o[i] = BITS[t[i] as usize]; } i += 1; }
    o
}

static ASCII_BITS: [u8; 128] = bits(ASCII);
const WHOLE: [u8; 16] = bits(whole(PENDING));
static UNDER: [[u8; 64]; 16] = {
    let (under, mut t, mut lead) = (under(PENDING), [[0; 64]; 16], 0);
    while lead < 16 { t[lead] = bits(under[lead]); lead += 1; }
    t
};
/// The rows of the table, of bits.
static ROWS: [u8; WORDS.len() - 2 * BLOCKS] = {
    let (mut t, mut i) = ([0; WORDS.len() - 2 * BLOCKS], 0);
    while i < t.len() { t[i] = BITS[WORDS[2 * BLOCKS + i] as usize]; i += 1; }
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
#[derive(Clone, Copy, Default, Debug)]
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

/// What a chunk hands the next: a run for every addition, the masks of the tied pairs for their last three
/// bytes, and whether the last code point that counts is the first of a pair of regional indicators.
#[derive(Default)]
struct Kept { nl: Run, tied: [u64; 4], letter: Run, hebrew: Run, digit: Run, katakana: Run, joiner: Run, in_word: Run, in_number: Run, in_hebrew: Run, flag: bool }

/// How many chunks went the short way.
pub static SHORT: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);

/// What a chunk where nothing is passed over needs of a class: one of sixteen, and the top bit for a chunk
/// that is not such. By `c ^ c >> 2` of the bits of the class, which no two classes share in its low six.
const CODE: [u8; 64] = {
    let mut t = [0x80u8; 64];
    let of: [(u8, u8); 19] = [
        (0, 0), (N, 0), (X | B, 0), (L, 1), (L | B, 1), (L | A, 2), (D, 3), (B, 4), (A | B, 5), (L | A | B, 6),
        (S | A | B | D, 7), (S, 8), (S | A, 9), (S | B, 10), (S | A | B, 11), (N | A, 12), (N | B, 13), (A, 14), (X, 15),
    ];
    let mut i = 0;
    while i < of.len() { t[((of[i].0 ^ of[i].0 >> 2) & 63) as usize] = of[i].1; i += 1; }
    t
};
/// What a code point is to the one after it: a letter, a digit, Katakana, a joiner, Hebrew, CR, a space.
const IS: [u8; 16] = [0, 1, 1 | 16, 2, 4, 8, 0, 0, 0, 0, 0, 0, 32, 0, 64, 0];
/// What it takes on its left, and in the top bit whether a piece that starts with it is a word.
const TAKES: [u8; 16] = [0, 0x8B, 0x8B, 0x8B, 0x8C, 0x8F, 0x80, 16, 0, 0, 0, 0, 0, 32, 64, 0];
/// What a sign lets through from its left to its right.
const LETS: [u8; 16] = [0, 0, 0, 0, 0, 0, 0, 3, 16, 1, 2, 3, 0, 0, 0, 0];

/// What a chunk where nothing is passed over hands the next: its vectors, for their last bytes.
#[derive(Clone, Copy)]
struct Plain<V> { code: V, t: V, is: V, e: V, e1: V, e2: V, cont: V }

#[inline(always)]
fn starts<I: Isa>(cpu: I, bytes: &[u8], bits: &mut [u64], like: &mut [u64]) {
    let mut k = Kept::default();
    // The text starts a line.
    let mut first = 1u64;
    let at = |c: u8| I::U8x64::splat(cpu, c);
    let (low, high) = (I::U8x64::load(cpu, &ASCII_BITS[..64]), I::U8x64::load(cpu, &ASCII_BITS[64..]));
    // No byte of a text is 0xFF: a row that no code point has.
    let mut rows = [Row { lead: at(0xFF), next: at(0), two: at(0), classes: at(0) }; 4];
    // And two leads of three bytes kept, each with the classes under it by the byte after: Hangul past its
    // whole leads, the kana.
    let mut leads = [(0xFFu8, at(YET)); 2];
    let code_of = I::U8x64::load(cpu, &CODE);
    let mut f = Plain { code: at(15), t: at(15), is: at(0), e: at(0), e1: at(0), e2: at(0), cont: at(0) };
    // Whether the chunk before had nothing passed over, and whether it went the short way. And how this
    // one goes: 0 as it comes, 1 said again from nothing and kept quiet, 2 the long way with no asking.
    let (mut clean, mut short, mut mode, mut i) = (false, false, 0u8, 0usize);
    let (mut wait, mut pause) = (0u32, 0u32);
    while i < bits.len() {
        // The classes of what was looked up one by one, a bit a code point.
        let (mut one, mut yet) = ([0u64; 8], 0u64);
        let v = if 64 * i + 66 <= bytes.len() {
            let load = |d: usize| I::U8x64::load(cpu, &bytes[64 * i + d..64 * i + d + 64]);
            let (v, v1, v2) = (load(0), load(1), load(2));
            let lead = v.cmp_ge(at(0xC0));
            let mut classes = low.permute(v).blend(high.permute(v), v.cmp_ge(at(64)));
            classes = classes.blend(at(NO), v.cmp_ge(at(0x80))).blend(at(YET), lead);
            classes = classes.blend(v.and(at(15)).lut16(WHOLE), lead.and(v.cmp_lt(at(0xF0))).and(v.cmp_ge(at(0xE0))));
            // What is kept is asked only where a code point has no class yet, which is asked once: not of
            // ASCII, nor of ideographs.
            let lead_hit = |x: u8| v.cmp_eq(at(x));
            let row_hit = |r: &Row<I::U8x64>| v.cmp_eq(r.lead).and(v1.cmp_eq(r.next).or(r.two));
            let mut left = classes.cmp_eq(at(YET)).to_bitmask();
            if left != 0 && leads[0].0 != 0xFF {
                for &(x, under) in &leads { classes = classes.blend(under.permute(v1), lead_hit(x)); }
                // Where the leads said it all, as in Hangul, the rows are not asked.
                left = classes.cmp_eq(at(YET)).to_bitmask();
            }
            if left != 0 {
                for r in &rows { classes = classes.blend(r.classes.permute(v2.blend(v1, r.two)), row_hit(r)); }
                left = classes.cmp_eq(at(YET)).to_bitmask();
            }
            yet = left;
            // How much of this chunk each of the kept answered is counted only when one has to go.
            let (mut hits, mut lead_hits) = ([0u32; 4], [0u32; 2]);
            if left != 0 {
                for (r, n) in rows.iter().zip(&mut hits) { *n = row_hit(r).to_bitmask().count_ones(); }
                for (&(x, _), n) in leads.iter().zip(&mut lead_hits) { *n = lead_hit(x).to_bitmask().count_ones(); }
            }
            // The first two rows met that are not kept take the place of the two that this chunk used least.
            let (mut new, mut new_lead) = (0, false);
            while left != 0 {
                let p = 64 * i + left.trailing_zeros() as usize;
                let bit = left & left.wrapping_neg();
                left ^= bit;
                let mut c = BITS[class_at(bytes, p) as usize];
                while c != 0 { one[c.trailing_zeros() as usize] |= bit; c &= c - 1; }
                let (x, y) = (bytes[p], bytes[p + 1]);
                // A code point whose 64 are of one class is its lead's to say, whatever its last byte.
                if x & 0xF0 == 0xE0 && UNDER[x as usize & 15][y as usize & 63] != YET {
                    if !new_lead && leads.iter().all(|l| l.0 != x) {
                        leads[(lead_hits[1] < lead_hits[0]) as usize] = (x, I::U8x64::load(cpu, &UNDER[x as usize & 15]));
                        new_lead = true;
                    }
                    continue;
                }
                if new == 2 || x >= 0xF0 { continue; }
                let (block, next, two) = if x < 0xE0 { (x as usize & 0x1F, 0, 0xFF) } else { ((x as usize & 0x0F) << 6 | y as usize & 0x3F, y, 0) };
                let known = |r: &Row<I::U8x64>| r.lead == at(x) && (two != 0 || r.next == at(y));
                if rows.iter().any(known) { continue; }
                let row = WORDS[2 * block] as usize | (WORDS[2 * block + 1] as usize) << 8;
                let k = (0..4).min_by_key(|&k| hits[k]).unwrap();
                hits[k] = u32::MAX;
                rows[k] = Row { lead: at(x), next: at(next), two: at(two), classes: I::U8x64::load(cpu, &ROWS[64 * row..][..64]) };
                new += 1;
            }
            classes
        } else {
            // The end of the text, where the bytes after a chunk are not there to be read: one by one.
            let chunk = &bytes[64 * i..];
            let mut classes = [NO; 64];
            for (j, &x) in chunk.iter().enumerate().take(64) {
                if x < 0x80 { classes[j] = ASCII_BITS[x as usize]; } else if x >= 0xC0 { classes[j] = BITS[class_at(bytes, 64 * i + j) as usize]; }
            }
            I::U8x64::load(cpu, &classes)
        };
        if !cfg!(nofast) && mode == 0 && wait > 0 {
            // After chunks that were not such, a while of not asking, longer each time.
            wait -= 1;
            clean = false;
        } else if !cfg!(nofast) && mode == 0 {
            let mut dirty = yet != 0;
            if !dirty {
            let back = |x: I::U8x64, was: I::U8x64, n: usize| was.concat_shift(x, 64 - n);
            let full = code_of.permute(v.xor(v.shr(2)));
            let cont = full.cmp_eq(at(15));
            // The code of a code point on all its bytes: a step of one, a step of two.
            let t = full.blend(back(full, f.code, 1), cont);
            let u = t.blend(back(t, f.t, 2), t.cmp_eq(at(15)));
            let is = u.lut16(IS);
            let before = back(is, f.is, 1);
            let takes = full.lut16(TAKES);
            let glued = before.and(takes).and(at(0x7F));
            // A sign that has its kind on the left says so on its last byte, for the one after it.
            let e = before.and(full.lut16(LETS));
            let e1 = e.or(back(e, f.e, 1).and(cont));
            let e2 = e1.or(back(e1, f.e1, 2).and(cont).and(back(cont, f.cont, 1)));
            let between = back(e2, f.e2, 1).and(is).and(at(1 | 2 | 16));
            f = Plain { code: full, t, is, e, e1, e2, cont };
            let free = glued.or(between).cmp_eq(at(0)).cmp_gt(full.cmp_ge(at(15)));
            let m1 = free.to_bitmask();
            let m2 = takes.and(free).or(between.add(at(0x7F))).or(full).to_bitmask();
            let rare = m2 & !m1;
            dirty = rare != 0 && full.to_bitmask() != 0;
            if !dirty && clean {
                let mut b = m1;
                if rare != 0 {
                    // The boundary before the sign: the nearest one below, which a subtraction finds once
                    // the masks are turned round.
                    // Every code point stands in the way, a boundary or not.
                    let leads = !cont.to_bitmask();
                    let (o, r) = (leads.reverse_bits(), rare.reverse_bits());
                    b &= !((o.wrapping_sub(r << 1) ^ o) & o).reverse_bits();
                    if rare & leads & leads.wrapping_neg() != 0 {
                        let mut q = 64 * i - 1;
                        while bytes[q] & 0xC0 == 0x80 { q -= 1; }
                        bits[q / 64] &= !(1 << (q % 64));
                    }
                }
                bits[i] = b;
                like[i] = m1 & m2;
                if cfg!(stat) { SHORT.fetch_add(1, core::sync::atomic::Ordering::Relaxed); }
                short = true;
                i += 1;
                continue;
            }
            }
            if dirty { pause = if clean { 0 } else { (2 * pause + 1).min(15) }; wait = pause; } else { pause = 0; }
            clean = !dirty;
            if short {
                // The long way knows nothing of the chunks that went the short one: the last of them is
                // said again from nothing, which is all its end depends on.
                (short, mode, k) = (false, 1, Kept::default());
                i -= 1;
                continue;
            }
        }
        // A mask a bit of the classes; what was looked up one by one has its bits beside.
        let bit = |k: u32| v.and(at(1 << k)).cmp_eq(at(1 << k)).to_bitmask() & !yet | one[k as usize];
        let (l, d, o, n, s, a, b, x) = (bit(0), bit(1), bit(2), bit(3), bit(4), bit(5), bit(6), bit(7));
        let later = x & !a & !b;
        let (cr, lf, nl) = (n & a, n & b, n);
        // What is passed over, but for what starts a line: that is a code point as any other, of no class.
        let line = after(nl, later, &mut k.nl) | core::mem::take(&mut first);
        let other = !(l | d | o | n | s | x);
        let (zwj, wseg) = (o & a, other & a & !b);
        let over = o & !line;
        let pass = later | over;
        let (letter, hebrew, other_letter) = (l & !(a & b), l & a & !b, l & a & b);
        let (digit, katakana, joiner) = (d & !s, other & b & !a, other & a & b);
        // Of a sign, what it may stand between: letters, digits, an apostrophe both, a quote Hebrew ones.
        let (sq, dq, for_letters, for_digits) = (s & d, s & !a & !b, s & a, s & b);
        // The class of the one before, of those that count.
        let (letter_, hebrew_, digit_) = (after(letter, pass, &mut k.letter), after(hebrew, pass, &mut k.hebrew), after(digit, pass, &mut k.digit));
        let (katakana_, joiner_) = (after(katakana, pass, &mut k.katakana), after(joiner, pass, &mut k.joiner));
        // A run of what words are made of, cut between Katakana and a letter or a digit.
        let (plain, plain_) = (letter | digit, letter_ | digit_);
        let mut glued = (plain_ | katakana_ | joiner_) & (plain | katakana | joiner) & !(katakana_ & plain) & !(plain_ & katakana);
        // A sign between two of a kind: no boundary after it, here, and none before it, which is said
        // once the one after it is seen. A Hebrew letter keeps an apostrophe whatever is after.
        let in_word = after(for_letters & letter_, pass, &mut k.in_word) & letter;
        let in_number = after(for_digits & digit_, pass, &mut k.in_number) & digit;
        let in_hebrew = after(dq & hebrew_, pass, &mut k.in_hebrew) & hebrew;
        let between = in_word | in_number | in_hebrew;
        glued |= between | hebrew_ & sq;
        // Regional indicators go by twos from where their run begins. Seldom: one by one.
        let flags = x & a & !b;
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
        let pict = b & (l & !a | x);
        // What a pair is tied by has a length that is known: CR is a byte, ZWJ three, a space one or three.
        // So the one right before is a shift away, and nothing is added.
        let [cr_, zwj_, wseg_, later_] = core::mem::replace(&mut k.tied, [cr, zwj, wseg, later]);
        let back = |now: u64, was: u64, by: u32| now << by | was >> (64 - by);
        let wide_space = back(wseg, wseg_, 3) & back(later, later_, 2) & back(later, later_, 1);
        let tied = back(cr, cr_, 1) & lf | back(zwj, zwj_, 3) & pict | (back(wseg, wseg_, 1) | wide_space) & wseg;
        if mode == 1 { (mode, i) = (2, i + 1); continue; }
        mode = 0;
        bits[i] = !pass & !tied & (line | nl | !glued);
        // A piece is a word by what it starts with.
        like[i] = bits[i] & (plain | katakana | joiner | other_letter);
        // The boundary before the sign between two of a kind: the sign is the last before here that counts.
        let mut b = between;
        if !cfg!(nohq) {
            let (o, r) = ((!pass).reverse_bits(), between.reverse_bits());
            bits[i] &= !((o.wrapping_sub(r << 1) ^ o) & o).reverse_bits();
            b &= !pass & pass.wrapping_add(1);
        }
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
        i += 1;
    }
}

/// The same over AVX-512 with GFNI: the classes of a chunk are turned into masks eight at a time, each
/// mask a 64-bit lane of one register, and the additions of a rule are one addition over the lanes.
#[cfg(target_arch = "x86_64")]
mod wide {
    use super::*;
    use core::arch::x86_64::*;

    const NONE_W: u8 = 22;
    const PENDING_W: u8 = 23;
    /// A space of three bytes: what is tied to the one before is found by the bytes that one has.
    const WSEG_W: u8 = 24;

    /// By a class, eight things said of it, a bit each.
    const fn table(f: [&[u8]; 8]) -> [u8; 64] {
        let (mut t, mut b) = ([0u8; 64], 0);
        while b < 8 {
            let mut i = 0;
            while i < f[b].len() { t[f[b][i] as usize] |= 1 << b; i += 1; }
            b += 1;
        }
        t
    }
    const PLAIN: &[u8] = &[HEBREW, ALETTER, ALETTER_PICT, NUMERIC];
    const WORD: &[u8] = &[HEBREW, ALETTER, ALETTER_PICT, NUMERIC, KATAKANA, EXTEND_NUM_LET];
    const LETTER: &[u8] = &[HEBREW, ALETTER, ALETTER_PICT];
    const SPACE: &[u8] = &[WSEG, WSEG_W];
    // What the one before is, and under it, lane by lane, what this one must be for the two to say something.
    static X: [u8; 64] = table([LETTER, &[HEBREW], &[NUMERIC], &[HEBREW], PLAIN, &[KATAKANA], &[EXTEND_NUM_LET], WORD]);
    static Y: [u8; 64] = table([&[MID_LETTER, MID_NUM_LET, SQ], &[DQ], &[MID_NUM, MID_NUM_LET, SQ], &[SQ], PLAIN, &[KATAKANA], WORD, &[EXTEND_NUM_LET]]);
    // What is asked one by one, and what is tied to the one right before: lanes 3 to 6 over one another.
    static Z: [u8; 64] = table([&[NONE_W], &[CR, LF, NEWLINE], &[EXTEND, ZWJ, FORMAT], &[CR], &[ZWJ], &[WSEG], &[WSEG_W], &[RI]]);
    // In the last lane what a word starts with, which no lane of the other says anything of.
    static W: [u8; 64] = table([&[], &[], &[], &[LF], &[PICT, ALETTER_PICT], SPACE, SPACE, &[HEBREW, ALETTER, ALETTER_PICT, NUMERIC, KATAKANA, EXTEND_NUM_LET, OTHER_LETTER]]);
    /// The lanes of a sign between two of a kind.
    const SIGNS: __mmask8 = 0x07;

    static ROWS: [u8; WORDS.len() - 2 * BLOCKS] = {
        let mut t = [0; WORDS.len() - 2 * BLOCKS];
        let mut i = 0;
        while i < t.len() { t[i] = if WORDS[2 * BLOCKS + i] == WSEG { WSEG_W } else { WORDS[2 * BLOCKS + i] }; i += 1; }
        t
    };
    static UNDER_W: [[u8; 64]; 16] = under(PENDING_W);
    const WHOLE_W: [u8; 16] = whole(PENDING_W);

    /// The class of the code point past ASCII that starts at byte `p`.
    #[inline(always)]
    fn class_w(b: &[u8], p: usize) -> u8 {
        let k = class_at(b, p);
        if k == WSEG { WSEG_W } else { k }
    }

    #[derive(Clone, Copy)]
    struct Row { lead: u8, next: u8, two: bool, classes: __m512i }

    /// Whether the machine has what this is written for.
    pub(super) fn fits() -> bool {
        is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512bw")
            && is_x86_feature_detected!("avx512vl")
            && is_x86_feature_detected!("avx512vbmi")
            && is_x86_feature_detected!("gfni")
            && is_x86_feature_detected!("bmi2")
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,gfni,bmi1,bmi2,popcnt,lzcnt")]
    pub(super) fn starts(bytes: &[u8], bits: &mut [u64], like: &mut [u64]) {
        // SAFETY: every load below is of 64 bytes that are there.
        let load = |a: &[u8]| { assert!(a.len() >= 64); unsafe { _mm512_loadu_si512(a.as_ptr().cast()) } };
        let at = |c: u8| _mm512_set1_epi8(c as i8);
        let (low, high) = (load(&ASCII[..64]), load(&ASCII[64..]));
        let whole = load(&core::array::from_fn::<u8, 64, _>(|i| WHOLE_W[i % 16]));
        let (tx, ty, tz, tw) = (load(&X), load(&Y), load(&Z), load(&W));
        // The eight bytes of a lane turned over, as the instruction reads its matrix from the top; and the
        // byte that takes bit `i` of each as its own, for byte `i`.
        let (mut rev, mut gather) = ([0u8; 64], [0u8; 64]);
        for i in 0..64 { (rev[i], gather[i]) = (i as u8 ^ 7, (8 * (i % 8) + i / 8) as u8); }
        let (rev, gather, pick) = (load(&rev), load(&gather), _mm512_set1_epi64(0x8040_2010_0804_0201u64 as i64));
        let planes = |c: __m512i, t: __m512i| _mm512_permutexvar_epi8(gather, _mm512_gf2p8affine_epi64_epi8::<0>(pick, _mm512_permutexvar_epi8(c, t)));
        let shifts = _mm512_setr_epi64(0, 0, 0, 1, 3, 1, 3, 0);
        let back = _mm512_sub_epi64(_mm512_set1_epi64(64), shifts);
        let one = _mm512_set1_epi64(1);

        let mut rows = [Row { lead: 0xFF, next: 0, two: false, classes: _mm512_setzero_si512() }; 4];
        let mut leads = [(0xFFu8, _mm512_setzero_si512()); 2];
        let (mut k1, mut k2, mut was) = (_mm512_setzero_si512(), _mm256_setzero_si256(), _mm512_setzero_si512());
        let (mut knl, mut first, mut flag) = (Run::default(), 1u64, false);
        for i in 0..bits.len() {
            let (mut hits, mut lead_hits) = ([0u32; 4], [0u32; 2]);
            let mut left = 0u64;
            let c = if 64 * i + 66 <= bytes.len() {
                let (v, v1, v2) = (load(&bytes[64 * i..]), load(&bytes[64 * i + 1..]), load(&bytes[64 * i + 2..]));
                let lead = _mm512_cmpge_epu8_mask(v, at(0xC0));
                let mut c = _mm512_permutex2var_epi8(low, v, high);
                c = _mm512_mask_mov_epi8(c, _mm512_movepi8_mask(v) as __mmask64, at(NONE_W));
                c = _mm512_mask_mov_epi8(c, lead, at(PENDING_W));
                let three = _mm512_cmpeq_epi8_mask(_mm512_and_si512(v, at(0xF0)), at(0xE0));
                c = _mm512_mask_shuffle_epi8(c, three, whole, _mm512_and_si512(v, at(0x0F)));
                // The rows are asked only where a code point has no class yet: not of ASCII, nor of ideographs.
                if leads[0].0 != 0xFF && _mm512_mask_cmpeq_epi8_mask(three, c, at(PENDING_W)) != 0 {
                    for (&(x, under), n) in leads.iter().zip(&mut lead_hits) {
                        let hit = _mm512_cmpeq_epi8_mask(v, at(x));
                        c = _mm512_mask_permutexvar_epi8(c, hit, v1, under);
                        *n = hit.count_ones();
                    }
                }
                if _mm512_cmpeq_epi8_mask(c, at(PENDING_W)) != 0 {
                    for (r, n) in rows.iter().zip(&mut hits) {
                        let two: __mmask64 = if r.two { !0 } else { 0 };
                        let hit = _mm512_cmpeq_epi8_mask(v, at(r.lead)) & (_mm512_cmpeq_epi8_mask(v1, at(r.next)) | two);
                        c = _mm512_mask_permutexvar_epi8(c, hit, _mm512_mask_blend_epi8(two, v2, v1), r.classes);
                        *n = hit.count_ones();
                    }
                    left = _mm512_cmpeq_epi8_mask(c, at(PENDING_W));
                }
                c
            } else {
                let mut classes = [NONE_W; 64];
                for (j, &x) in bytes[64 * i..].iter().enumerate().take(64) {
                    if x < 0x80 { classes[j] = ASCII[x as usize]; } else if x >= 0xC0 { classes[j] = class_w(bytes, 64 * i + j); }
                }
                load(&classes)
            };
            // What the lanes wait for, asked of the classes by compares: it is ready before the lanes are.
            const { assert!(CR == 1 && LF == 2 && NEWLINE == 3 && EXTEND == 4 && ZWJ == 5 && FORMAT == 6) };
            let later = _mm512_cmpeq_epi8_mask(c, at(NONE_W));
            let mut nl = _mm512_cmplt_epu8_mask(_mm512_sub_epi8(c, at(CR)), at(3));
            let mut over = _mm512_cmplt_epu8_mask(_mm512_sub_epi8(c, at(EXTEND)), at(3));
            let c = _mm512_permutexvar_epi8(rev, c);
            let (mut x, mut y, mut z, mut w) = (planes(c, tx), planes(c, ty), planes(c, tz), planes(c, tw));
            // What no row kept has: one by one, a bit into every lane that says something of its class.
            let (mut new, mut new_lead) = (0, false);
            while left != 0 {
                let p = 64 * i + left.trailing_zeros() as usize;
                let low = left & left.wrapping_neg();
                let bit = _mm512_set1_epi64(low as i64);
                left &= left - 1;
                let k = class_w(bytes, p) as usize;
                if matches!(k as u8, CR | LF | NEWLINE) { nl |= low; }
                if matches!(k as u8, EXTEND | ZWJ | FORMAT) { over |= low; }
                x = _mm512_mask_or_epi64(x, X[k], x, bit);
                y = _mm512_mask_or_epi64(y, Y[k], y, bit);
                z = _mm512_mask_or_epi64(z, Z[k], z, bit);
                w = _mm512_mask_or_epi64(w, W[k], w, bit);
                let (lead, next) = (bytes[p], bytes[p + 1]);
                // A code point whose 64 are of one class is its lead's to say, whatever its last byte.
                if lead & 0xF0 == 0xE0 && UNDER_W[lead as usize & 15][next as usize & 63] != PENDING_W {
                    if !new_lead && leads.iter().all(|l| l.0 != lead) {
                        leads[(lead_hits[1] < lead_hits[0]) as usize] = (lead, load(&UNDER_W[lead as usize & 15]));
                        new_lead = true;
                    }
                    continue;
                }
                if new == 2 || lead >= 0xF0 { continue; }
                let (block, next, two) = if lead < 0xE0 { (lead as usize & 0x1F, 0, true) } else { ((lead as usize & 0x0F) << 6 | next as usize & 0x3F, next, false) };
                if rows.iter().any(|r| r.lead == lead && (two || r.next == next)) { continue; }
                let row = WORDS[2 * block] as usize | (WORDS[2 * block + 1] as usize) << 8;
                let k = (0..4).min_by_key(|&k| hits[k]).unwrap();
                hits[k] = u32::MAX;
                rows[k] = Row { lead, next, two, classes: load(&ROWS[64 * row..]) };
                new += 1;
            }

            let mut zs = [0u64; 8];
            // SAFETY: eight words to eight words.
            unsafe { _mm512_storeu_si512(zs.as_mut_ptr().cast(), z) };
            // What is passed over, but for what starts a line: that is a code point as any other, of no class.
            let line = after(nl, later, &mut knl) | core::mem::take(&mut first);
            let pass = later | over & !line;
            let pv = _mm512_set1_epi64(pass as i64);
            // The one before that counts, of every lane at once: as `after`, the carry kept a lane each.
            let before = |x: __m512i, k: &mut __m512i| {
                let t = _mm512_or_si512(_mm512_slli_epi64::<1>(x), *k);
                let s = _mm512_add_epi64(pv, _mm512_and_si512(t, pv));
                let top = _mm512_srli_epi64::<63>(x);
                *k = _mm512_mask_or_epi64(top, _mm512_cmplt_epu64_mask(s, pv), top, one);
                _mm512_andnot_si512(pv, _mm512_or_si512(t, s))
            };
            // Two of a kind glued, and a sign after one of its kind; then the sign with one of its kind after.
            let r = _mm512_and_si512(before(x, &mut k1), y);
            // A chunk waits for the longest way through it, and this is its end. The signs are the lower lanes:
            // the step after goes over that half alone, with nothing to move, and what comes of it last is
            // three lanes to put together, not eight.
            let (signs, kinds, ph) = (_mm512_castsi512_si256(r), _mm512_castsi512_si256(x), _mm512_castsi512_si256(pv));
            let t = _mm256_or_si256(_mm256_slli_epi64::<1>(signs), k2);
            let s = _mm256_add_epi64(ph, _mm256_and_si256(t, ph));
            let top = _mm256_srli_epi64::<63>(signs);
            k2 = _mm256_mask_or_epi64(top, _mm256_cmplt_epu64_mask(s, ph), top, _mm256_set1_epi64x(1));
            let b = _mm256_maskz_and_epi64(SIGNS, _mm256_andnot_si256(ph, _mm256_or_si256(t, s)), kinds);
            let b = _mm_or_si128(_mm256_castsi256_si128(b), _mm256_extracti128_si256::<1>(b));
            let between = _mm_cvtsi128_si64(_mm_or_si128(b, _mm_unpackhi_epi64(b, b))) as u64;
            // What stands right before, by the bytes it has: CR LF, a ZWJ and a pictograph, two spaces.
            let tied = _mm512_and_si512(_mm512_or_si512(_mm512_sllv_epi64(z, shifts), _mm512_srlv_epi64(was, back)), w);
            was = z;
            // Regional indicators go by twos from where their run begins. Seldom: one by one.
            let mut pairs = 0u64;
            if zs[7] != 0 || flag {
                let mut m = !pass;
                while m != 0 {
                    let bit = m & m.wrapping_neg();
                    let second = zs[7] & bit != 0 && flag;
                    if second { pairs |= bit; }
                    flag = zs[7] & bit != 0 && !second;
                    m ^= bit;
                }
            }
            let free = !(line | nl);
            let none = _mm512_reduce_or_epi64(_mm512_or_si512(_mm512_maskz_and_epi64(!SIGNS, r, _mm512_set1_epi64(free as i64)), tied)) as u64;
            bits[i] = !(pass | none | (between | pairs) & free);
            // A piece is a word by what it starts with.
            let mut ws = [0u64; 8];
            // SAFETY: eight words to eight words.
            unsafe { _mm512_storeu_si512(ws.as_mut_ptr().cast(), w) };
            like[i] = bits[i] & ws[7];
            // The boundary before the sign between two of a kind: the sign is the last before here that counts.
            if between != 0 {
                let mut m = between;
                while m != 0 {
                    let mut q = 64 * i + m.trailing_zeros() as usize;
                    loop {
                        q -= 1;
                        while bytes[q] & 0xC0 == 0x80 { q -= 1; }
                        if !matches!(class_at(bytes, q), EXTEND | ZWJ | FORMAT) { break; }
                    }
                    bits[q / 64] &= !(1 << (q % 64));
                    m &= m - 1;
                }
            }
        }
    }
}
