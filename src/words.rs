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
use crate::pieces::{FEW, Pieces};
use core::ops::Range;
use hakmem::Lanes;
use hakmem::isa::{Isa, Kernel};

/// The words of a text by the default rules of UAX #29: letters and digits with what joins them, and every
/// space, sign and line end a piece of its own, so that the pieces are all of the text.
///
/// ```
/// let words = zwj::words("Don't pay 3.50, o\u{308}k?");
/// assert!(words.iter().eq(["Don't", " ", "pay", " ", "3.50", ",", " ", "o\u{308}k", "?"]));
/// ```
///
/// The rules have no dictionary. A text in a script that puts no spaces between its words, Chinese,
/// Japanese or Thai, comes out a piece an ideograph, a run of Katakana, or a syllable with its marks, and
/// a pictograph is a piece that is no word: [`tokens`](Words::tokens) leaves it out.
pub fn words(text: &str) -> Words<'_> {
    let n = text.len().div_ceil(64);
    if text.len() <= FEW {
        // A short text keeps its bitmaps where its words are, and asks nothing of the allocator.
        let (mut bits, mut like) = ([0u64; FEW / 64], [0u64; FEW / 64]);
        fill(text, &mut bits[..n], &mut like[..n]);
        return Words { pieces: Pieces::few(text, bits), like: Like::Few(like) };
    }
    let (mut bits, mut like) = (vec![0u64; n], vec![0u64; n]);
    let len = fill(text, &mut bits, &mut like);
    Words { pieces: Pieces::from_bits_len(text, bits, len), like: Like::Many(like) }
}

/// The words of the bytes `range` of `text`, and the byte where the first of them starts: the pieces
/// that hold a byte of the range, whole, as [`words`] of the whole text has them. An empty range at a
/// boundary holds none.
///
/// The rules of the words look two code points back and one ahead, and count regional indicators from
/// where their run begins; after a line feed, and at what follows a space, they are where they would be at
/// the start of a text. The text is read from the last such place before the range to the first after it,
/// a line at the worst, and not from its start.
///
/// ```
/// let text = "one two\nDon't pay 3.50 now";
/// let (start, words) = zwj::words_in(text, 10..19);
/// assert_eq!(start, 8);
/// assert!(words.iter().eq(["Don't", " ", "pay", " ", "3.50"]));
/// ```
pub fn words_in(text: &str, range: Range<usize>) -> (usize, Words<'_>) {
    assert!(range.start <= range.end && range.end <= text.len());
    let bytes = text.as_bytes();
    // Where the rules remember nothing: past a line feed, and at a byte of ASCII that is no space and
    // has a space before it, which nothing ties to what is before and nothing after looks beyond.
    let fresh = |p: usize| p == 0 || p == bytes.len() || bytes[p - 1] == b'\n' || bytes[p - 1] == b' ' && bytes[p] < 0x80 && bytes[p] != b' ';
    let from = (0..=range.start).rev().find(|&p| fresh(p)).unwrap();
    let to = (range.end.max(from + 1).min(bytes.len())..=bytes.len()).find(|&p| fresh(p)).unwrap();
    let all = words(&text[from..to]);
    let start = from + all.floor(range.start - from);
    let end = if range.is_empty() && start == range.start { start } else { from + all.ceil(range.end - from) };
    // Between two boundaries the pieces are what they are in the whole text: what made the first a
    // boundary is all the rules knew of the text before it.
    (start, words(&text[start..end]))
}

/// The bitmaps of a text, by the shortest way the machine has. Returns the number of pieces.
fn fill(text: &str, bits: &mut [u64], like: &mut [u64]) -> usize {
    #[cfg(target_arch = "x86_64")]
    if wide::fits() {
        // SAFETY: the machine has what the kernel is written for.
        return unsafe { wide::starts(text.as_bytes(), bits, like) };
    }
    fill_portable(text, bits, like)
}

/// The bitmaps over the byte lanes of `hakmem`: a kernel as a type so the body is inlined with the
/// features of the level, not left a call outside them.
fn fill_portable(text: &str, bits: &mut [u64], like: &mut [u64]) -> usize {
    fill_lanes(hakmem::isa::detect(), text, bits, like)
}

/// The same at a level the caller names.
fn fill_lanes(level: hakmem::isa::Level, text: &str, bits: &mut [u64], like: &mut [u64]) -> usize {
    struct Starts<'a>(&'a [u8], &'a mut [u64], &'a mut [u64]);
    impl Kernel for Starts<'_> {
        type Output = usize;
        #[inline(always)]
        fn run<I: Isa>(self, cpu: I) -> usize { starts(cpu, self.0, self.1, self.2) }
    }
    level.call(Starts(text.as_bytes(), bits, like))
}

/// The room the words of a text were in, for the words of the next: [`words`] asks the allocator for two
/// bitmaps every time, which over many short texts is most of the work. A room is asked for once, grows to
/// the longest text it has held, and is handed back by [`Words::into_room`].
///
/// A text of 256 bytes at most needs none: [`words`] keeps the bitmaps of such a text where its words are,
/// which is shorter than the way through a room.
///
/// ```
/// let mut room = zwj::Room::new();
/// let mut count = 0;
/// for line in ["Don't pay 3.50", "ok?"] {
///     let words = room.words(line);
///     count += words.tokens().count();
///     room = words.into_room();
/// }
/// assert_eq!(count, 4);
/// ```
#[derive(Debug, Default)]
pub struct Room {
    bits: Vec<u64>,
    like: Vec<u64>,
}

impl Room {
    /// A room that holds nothing yet.
    pub fn new() -> Room {
        Room::default()
    }

    /// The words of `text`, as [`words`] has them, in this room.
    pub fn words(self, text: &str) -> Words<'_> {
        let Room { mut bits, mut like } = self;
        let n = text.len().div_ceil(64);
        // The kernel writes every word of both; nothing of the text before is read.
        bits.resize(n, 0);
        like.resize(n, 0);
        let len = fill(text, &mut bits, &mut like);
        Words { pieces: Pieces::from_bits_len(text, bits, len), like: Like::Many(like) }
    }
}

/// [`words`] the way every machine can go, for the tests of a machine that has a shorter one.
#[doc(hidden)]
pub fn words_portable(text: &str) -> Words<'_> {
    let (mut bits, mut like) = (vec![0u64; text.len().div_ceil(64)], vec![0u64; text.len().div_ceil(64)]);
    let len = fill_portable(text, &mut bits, &mut like);
    Words { pieces: Pieces::from_bits_len(text, bits, len), like: Like::Many(like) }
}

/// [`words`] by the kernel over byte lanes at a level, for the tests and the benchmarks: a machine goes by
/// one level only, and this is how the others it has are reached.
#[doc(hidden)]
pub fn words_lanes(level: hakmem::isa::Level, text: &str) -> Words<'_> {
    let (mut bits, mut like) = (vec![0u64; text.len().div_ceil(64)], vec![0u64; text.len().div_ceil(64)]);
    let len = fill_lanes(level, text, &mut bits, &mut like);
    Words { pieces: Pieces::from_bits_len(text, bits, len), like: Like::Many(like) }
}

/// A text and where its words start: the pieces between the word boundaries, all of them, the spaces and
/// the signs between words too. It is read as [`Pieces`] are. Of the pieces, those that start with a
/// letter or a digit are the words one searches for: [`tokens`](Self::tokens).
#[derive(Debug)]
pub struct Words<'a> {
    pieces: Pieces<'a>,
    /// A bit where a piece starts that is a word.
    like: Like,
}

/// The bitmap of the words: of a short text here, of a longer one on the heap, as the pieces have theirs.
#[derive(Debug)]
enum Like {
    Few([u64; FEW / 64]),
    Many(Vec<u64>),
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
        #[cfg(target_arch = "x86_64")]
        let wide = is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512bw")
            && is_x86_feature_detected!("avx512vl")
            && is_x86_feature_detected!("avx512vbmi2")
            && is_x86_feature_detected!("popcnt");
        #[cfg(not(target_arch = "x86_64"))]
        let wide = false;
        Tokens { text: self.pieces.text(), bits: self.pieces.bits(), like: self.word_bits(), word: 0, run: Run::default(), wide, base: 0, open: None, starts: [0; KEPT], ends: [0; KEPT], at: 0, ended: 0 }
    }

    /// The room these words are in, for the words of another text: [`Room`].
    pub fn into_room(self) -> Room {
        Room { bits: self.pieces.into_bits(), like: match self.like { Like::Few(_) => Vec::new(), Like::Many(like) => like } }
    }

    /// Whether the piece that starts at byte `at` is a word. False where no piece starts.
    pub fn is_word(&self, at: usize) -> bool {
        self.word_bits().get(at / 64).is_some_and(|w| w >> (at % 64) & 1 == 1)
    }

    /// The bitmap of the words: bit `i % 64` of word `i / 64` is set where a piece starts at byte `i` that
    /// is a word. A subset of [`bits`](Pieces::bits).
    pub fn word_bits(&self) -> &[u64] {
        match &self.like {
            Like::Few(words) => &words[..self.pieces.text().len().div_ceil(64)],
            Like::Many(words) => words,
        }
    }

    /// The pieces that are words, each as the bytes of the text it is: what an index keeps of a word, and
    /// what marks it in the text.
    ///
    /// ```
    /// let words = zwj::words("Don't pay 3.50");
    /// assert!(words.token_ranges().eq([0..5, 6..9, 10..14]));
    /// ```
    pub fn token_ranges(&self) -> TokenRanges<'_, 'a> {
        TokenRanges(self.tokens())
    }
}

/// How many words of the bitmaps are read at once for the words of a text: four words are 256 bytes, so
/// every offset within the window fits in a single `u8`. One slot at index 0 is kept when a word started in
/// an earlier window, plus 64 trailing bytes for full-vector `vpcompressb` stores.
const AHEAD: usize = 4;
const KEPT: usize = 1 + 64 * AHEAD + 64;

/// The pieces of a text that are words, from first to last: [`Words::tokens`].
///
/// A word ends at the first start of a piece after its own, which is the addition of the kernel once
/// more: a bit at every start of a word, passed over what starts no piece. So the starts are one bitmap
/// and the ends another, and four words at a time (256 bytes) are unpacked into byte offsets within that
/// window. On AVX-512 VBMI2 each 64-bit word is unpacked by one `vpcompressb`; elsewhere by a 2 KiB
/// byte table, with no loop over set bits.
#[derive(Debug, Clone)]
pub struct Tokens<'w, 'a> {
    text: &'a str,
    bits: &'w [u64],
    like: &'w [u64],
    /// The word of the bitmaps to read next, and what the addition hands it.
    word: usize,
    run: Run,
    wide: bool,
    /// Byte offset of the current 256-byte window, and a start carried from an earlier window if any.
    base: usize,
    open: Option<usize>,
    starts: [u8; KEPT],
    ends: [u8; KEPT],
    /// The word to give next, and how many ends are in the window.
    at: usize,
    ended: usize,
}

/// For every byte `b`, the positions `0..=7` of its set bits packed from index 0.
static BITPOS: [[u8; 8]; 256] = {
    let mut t = [[0u8; 8]; 256];
    let mut b = 0usize;
    while b < 256 {
        let (mut m, mut k) = (b, 0);
        while m != 0 {
            t[b][k] = m.trailing_zeros() as u8;
            m &= m - 1;
            k += 1;
        }
        b += 1;
    }
    t
};

/// Unpack a 4-word window into `u8` offsets with AVX-512 `vpcompressb`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi2,popcnt")]
#[allow(clippy::too_many_arguments)]
unsafe fn fill_window_wide(
    bits_slice: &[u64],
    like_slice: &[u64],
    text_len: usize,
    base_word: usize,
    to: usize,
    last: usize,
    run: &mut Run,
    starts: &mut [u8; KEPT],
    ends: &mut [u8; KEPT],
    started: &mut usize,
    ended: &mut usize,
) {
    use core::arch::x86_64::*;
    const IOTA: [u8; 64] = {
        let mut a = [0u8; 64];
        let mut i = 0;
        while i < 64 { a[i] = i as u8; i += 1; }
        a
    };
    // SAFETY: `IOTA` is 64 bytes; `*started` and `*ended` are at most `1 + 256` before each store
    // and `KEPT == 1 + 256 + 64`.
    unsafe {
        let mut idx = _mm512_loadu_si512(IOTA.as_ptr().cast());
        let step = _mm512_set1_epi8(64);
        for w in base_word..to {
            let bits = bits_slice.get(w).copied().unwrap_or(0) | ((w == last) as u64) << (text_len % 64);
            let like = like_slice.get(w).copied().unwrap_or(0);
            let end_mask = after(like, !bits, run);
            _mm512_storeu_si512(starts.as_mut_ptr().add(*started).cast(), _mm512_maskz_compress_epi8(like, idx));
            *started += like.count_ones() as usize;
            _mm512_storeu_si512(ends.as_mut_ptr().add(*ended).cast(), _mm512_maskz_compress_epi8(end_mask, idx));
            *ended += end_mask.count_ones() as usize;
            idx = _mm512_add_epi8(idx, step);
        }
    }
}

/// Unpack a 4-word window into `u8` offsets portably via the 2 KiB byte table.
#[allow(clippy::too_many_arguments)]
fn fill_window_lut(
    bits_slice: &[u64],
    like_slice: &[u64],
    text_len: usize,
    base_word: usize,
    to: usize,
    last: usize,
    run: &mut Run,
    starts: &mut [u8; KEPT],
    ends: &mut [u8; KEPT],
    started: &mut usize,
    ended: &mut usize,
) {
    let unpack = |out: &mut [u8; KEPT], n: &mut usize, base: u8, m: u64| {
        if m == 0 { return; }
        for k in 0..8usize {
            let byte = ((m >> (8 * k)) & 0xFF) as usize;
            let off = base + (8 * k) as u8;
            // Each entry of `BITPOS` is <= 7 and `off` is a multiple of 8, so OR adds `off` to all 8 lanes.
            let vals = u64::from_ne_bytes(BITPOS[byte]) | u64::from_ne_bytes([off; 8]);
            // SAFETY: `*n <= 1 + 256` and `KEPT == 1 + 256 + 64`.
            unsafe { out.as_mut_ptr().add(*n).cast::<[u8; 8]>().write_unaligned(vals.to_ne_bytes()); }
            *n += (byte as u8).count_ones() as usize;
        }
    };
    for w in base_word..to {
        let bits = bits_slice.get(w).copied().unwrap_or(0) | ((w == last) as u64) << (text_len % 64);
        let like = like_slice.get(w).copied().unwrap_or(0);
        let end_mask = after(like, !bits, run);
        let base = (64 * (w - base_word)) as u8;
        unpack(starts, started, base, like);
        unpack(ends, ended, base, end_mask);
    }
}

impl Tokens<'_, '_> {
    /// Refills the 256-byte window and returns the first range of the new window, or `None` at the end.
    #[inline(never)]
    fn more_next(&mut self) -> Option<Range<usize>> {
        let last = self.text.len() / 64;
        while self.word <= last {
            let base_word = self.word;
            let to = (base_word + AHEAD).min(last + 1);
            self.base = 64 * base_word;
            let had_open = self.open;
            let (mut started, mut ended) = (usize::from(had_open.is_some()), 0usize);

            if self.wide {
                #[cfg(target_arch = "x86_64")]
                // SAFETY: features verified when `self.wide` was set in `Words::tokens`.
                unsafe {
                    fill_window_wide(
                        self.bits, self.like, self.text.len(), base_word, to, last,
                        &mut self.run, &mut self.starts, &mut self.ends, &mut started, &mut ended,
                    );
                }
            } else {
                fill_window_lut(
                    self.bits, self.like, self.text.len(), base_word, to, last,
                    &mut self.run, &mut self.starts, &mut self.ends, &mut started, &mut ended,
                );
            }
            self.word = to;

            if ended == 0 {
                if had_open.is_none() && started > 0 {
                    self.open = Some(self.base + self.starts[0] as usize);
                }
                continue;
            }

            self.open = if started > ended {
                Some(self.base + self.starts[ended] as usize)
            } else {
                None
            };
            self.at = 1;
            self.ended = ended;
            let s0 = had_open.unwrap_or_else(|| self.base + self.starts[0] as usize);
            let e0 = self.base + self.ends[0] as usize;
            return Some(s0..e0);
        }
        None
    }

    #[inline]
    fn next_range(&mut self) -> Option<Range<usize>> {
        if self.at < self.ended {
            let k = self.at;
            self.at += 1;
            return Some((self.base + self.starts[k] as usize)..(self.base + self.ends[k] as usize));
        }
        self.more_next()
    }
}

impl<'a> Iterator for Tokens<'_, 'a> {
    type Item = &'a str;

    #[inline]
    fn next(&mut self) -> Option<&'a str> {
        let r = self.next_range()?;
        Some(&self.text[r])
    }

    #[inline]
    fn fold<B, F>(mut self, mut init: B, mut f: F) -> B
    where
        F: FnMut(B, &'a str) -> B,
    {
        loop {
            let (base, text) = (self.base, self.text);
            let n = self.ended.min(KEPT);
            let at = self.at.min(n);
            for (&s, &e) in self.starts[at..n].iter().zip(&self.ends[at..n]) {
                let (s, e) = (base + s as usize, base + e as usize);
                init = f(init, &text[s..e]);
            }
            self.at = self.ended;
            let Some(r) = self.more_next() else { return init };
            init = f(init, &text[r]);
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let n = (self.ended - self.at)
            + usize::from(self.open.is_some())
            + self.like.get(self.word..).map_or(0, |l| l.iter().map(|w| w.count_ones() as usize).sum());
        (n, Some(n))
    }

    fn count(self) -> usize {
        self.size_hint().0
    }
}

impl ExactSizeIterator for Tokens<'_, '_> {}

/// The pieces of a text that are words, as ranges of its bytes: [`Words::token_ranges`].
#[derive(Debug, Clone)]
pub struct TokenRanges<'w, 'a>(Tokens<'w, 'a>);

impl Iterator for TokenRanges<'_, '_> {
    type Item = Range<usize>;

    #[inline]
    fn next(&mut self) -> Option<Range<usize>> {
        self.0.next_range()
    }

    #[inline]
    fn fold<B, F>(mut self, mut init: B, mut f: F) -> B
    where
        F: FnMut(B, Range<usize>) -> B,
    {
        loop {
            let base = self.0.base;
            let n = self.0.ended.min(KEPT);
            let at = self.0.at.min(n);
            for (&s, &e) in self.0.starts[at..n].iter().zip(&self.0.ends[at..n]) {
                let (s, e) = (base + s as usize, base + e as usize);
                init = f(init, s..e);
            }
            self.0.at = self.0.ended;
            let Some(r) = self.0.more_next() else { return init };
            init = f(init, r);
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.0.size_hint()
    }

    fn count(self) -> usize {
        self.0.count()
    }
}

impl ExactSizeIterator for TokenRanges<'_, '_> {}
impl core::iter::FusedIterator for TokenRanges<'_, '_> {}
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
/// Initial per-byte class bits for all 256 byte values (`0..128` ASCII, `0x80..0xBF` continuation `NO`,
/// `0xE0..0xEF` `WHOLE`, other leads `YET`), used in one `lut256` where `Lanes::TABLE256` is true
/// (NEON `vqtbl4`/`vqtbx4` and `Portable`).
static INIT_256: [u8; 256] = {
    let mut t = [NO; 256];
    let mut i = 0;
    while i < 128 { t[i] = ASCII_BITS[i]; i += 1; }
    i = 0xC0;
    while i < 256 { t[i] = YET; i += 1; }
    i = 0;
    while i < 16 { t[0xE0 + i] = WHOLE[i]; i += 1; }
    t
};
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
/// The two bytes are kept beside the lanes of them: lanes asked whether they are equal are left a call.
#[derive(Clone, Copy)]
struct Row<V> { lead: V, next: V, two: V, classes: V, is: (u8, u8) }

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

/// Reverse Hyperbola Quintessence: for every set bit in `between`, finds the nearest earlier byte
/// not in `pass` (the sign between two letters/digits). Returns `(in_chunk, crosses_back)`, where
/// `in_chunk` marks the signs inside this 64-byte chunk and `crosses_back` is true iff the lowest
/// bit of `between` reaches past byte 0 into the previous chunk.
#[inline(always)]
fn prev_before(between: u64, pass: u64) -> (u64, bool) {
    let (rb, rp) = (between.reverse_bits(), pass.reverse_bits());
    let rt = rb << 1;
    let (rs, rc) = rp.overflowing_add(rt & rp);
    (((rt | rs) & !rp).reverse_bits(), rc || (between & 1 != 0))
}

/// What a chunk hands the next: a run for every addition, the masks of the tied pairs for their last three
/// bytes, and whether the last code point that counts is the first of a pair of regional indicators.
#[derive(Default)]
struct Kept { nl: Run, tied: [u64; 4], letter: Run, hebrew: Run, digit: Run, katakana: Run, joiner: Run, in_word: Run, in_number: Run, in_hebrew: Run, flag: bool }

#[inline(always)]
fn starts<I: Isa>(cpu: I, bytes: &[u8], bits: &mut [u64], like: &mut [u64]) -> usize {
    let mut k = Kept::default();
    // The text starts a line.
    let (mut first, mut total) = (1u64, 0usize);
    let at = |c: u8| I::U8x64::splat(cpu, c);
    let (low, high) = (I::U8x64::load(cpu, &ASCII_BITS[..64]), I::U8x64::load(cpu, &ASCII_BITS[64..]));
    // No byte of a text is 0xFF: a row that no code point has.
    let mut rows = [Row { lead: at(0xFF), next: at(0), two: at(0), classes: at(0), is: (0xFF, 0) }; 4];
    // And two leads of three bytes kept, each with the classes under it by the byte after: Hangul past its
    // whole leads, the kana.
    let mut leads = [(0xFFu8, at(YET)); 2];
    for i in 0..bits.len() {
        // The classes of what was looked up one by one, a bit a code point.
        let (mut one, mut yet) = ([0u64; 8], 0u64);
        let v = if 64 * i + 66 <= bytes.len() {
            let load = |d: usize| I::U8x64::load(cpu, &bytes[64 * i + d..64 * i + d + 64]);
            let (v, v1, v2) = (load(0), load(1), load(2));
            let mut classes = if I::U8x64::TABLE256 && cfg!(not(target_arch = "aarch64")) {
                v.lut256(&INIT_256)
            } else {
                let lead = v.cmp_ge(at(0xC0));
                let c = low.permute(v).blend(high.permute(v), v.cmp_ge(at(64)));
                let c = c.blend(at(NO), v.cmp_ge(at(0x80))).blend(at(YET), lead);
                c.blend(v.and(at(15)).lut16(WHOLE), lead.and(v.cmp_lt(at(0xF0))).and(v.cmp_ge(at(0xE0))))
            };
            // What is kept is asked only where a code point has no class yet, which is asked once: not of
            // ASCII, nor of ideographs. Skip permutes for leads/rows that don't match any remaining `YET` lane.
            let lead_hit = |x: u8| v.cmp_eq(at(x));
            let row_hit = |r: &Row<I::U8x64>| v.cmp_eq(r.lead).and(v1.cmp_eq(r.next).or(r.two));
            let mut left = classes.cmp_eq(at(YET)).to_bitmask();
            if left != 0 && leads[0].0 != 0xFF {
                for &(x, under) in &leads {
                    if x != 0xFF {
                        let m = lead_hit(x);
                        if m.to_bitmask() & left != 0 { classes = classes.blend(under.permute(v1), m); }
                    }
                }
                left = classes.cmp_eq(at(YET)).to_bitmask();
            }
            if left != 0 {
                for r in &rows {
                    let m = row_hit(r);
                    let hit = m.to_bitmask();
                    if hit & left != 0 {
                        classes = classes.blend(r.classes.permute(v2.blend(v1, r.two)), m);
                        left &= !hit;
                        if left == 0 { break; }
                    }
                }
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
                if rows.iter().any(|r| r.is.0 == x && (two != 0 || r.is.1 == y)) { continue; }
                let row = WORDS[2 * block] as usize | (WORDS[2 * block + 1] as usize) << 8;
                let k = (0..4).min_by_key(|&k| hits[k]).unwrap();
                hits[k] = u32::MAX;
                rows[k] = Row { lead: at(x), next: at(next), two: at(two), classes: I::U8x64::load(cpu, &ROWS[64 * row..][..64]), is: (x, next) };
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
        // Two short doubling chains (bits 7..4 and 3..0) shift every bit of each class byte into its
        // top bit for `to_bitmask`: keeps latency to 3 adds while dropping 16 masks and compares.
        let keep = !yet;
        let (mut hi, mut lo) = (v, v.shl(4));
        let x = hi.to_bitmask() & keep | one[7]; hi = hi.add(hi);
        let n = lo.to_bitmask() & keep | one[3]; lo = lo.add(lo);
        let b = hi.to_bitmask() & keep | one[6]; hi = hi.add(hi);
        let o = lo.to_bitmask() & keep | one[2]; lo = lo.add(lo);
        let a = hi.to_bitmask() & keep | one[5]; hi = hi.add(hi);
        let d = lo.to_bitmask() & keep | one[1]; lo = lo.add(lo);
        let s = hi.to_bitmask() & keep | one[4];
        let l = lo.to_bitmask() & keep | one[0];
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
        let mask = !pass & !tied & (line | nl | !glued);
        bits[i] = mask;
        total += mask.count_ones() as usize;
        // A piece is a word by what it starts with.
        like[i] = mask & (plain | katakana | joiner | other_letter);
        // The boundary before the sign between two of a kind: reverse HQ jumps back over `pass` for
        // every sign in this chunk at once; only a sign in the previous chunk walks back across `64 * i`.
        if between != 0 {
            let (prev, cross) = prev_before(between, pass);
            let cleared = mask & prev;
            if cleared != 0 {
                bits[i] = mask & !cleared;
                total -= cleared.count_ones() as usize;
            }
            if cross {
                let mut q = 64 * i;
                loop {
                    q -= 1;
                    while bytes[q] & 0xC0 == 0x80 { q -= 1; }
                    if !matches!(class_at(bytes, q), EXTEND | ZWJ | FORMAT) { break; }
                }
                let bit = 1u64 << (q % 64);
                if bits[q / 64] & bit != 0 {
                    bits[q / 64] &= !bit;
                    total -= 1;
                }
            }
        }
    }
    total
}

/// The same over AVX-512 with GFNI: the classes of a chunk are turned into masks eight at a time, each
/// mask a 64-bit lane of one register, and the additions of a rule are one addition over the lanes.
#[cfg(target_arch = "x86_64")]
mod wide {
    use super::*;
    use crate::kinds::{Kinds, Table};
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
    static UNDER_W: [u8; 1024] = {
        let (under, mut t, mut i) = (under(PENDING_W), [0; 1024], 0);
        while i < 1024 { t[i] = under[i >> 6][i & 63]; i += 1; }
        t
    };
    static WHOLE_W: [u8; 16] = whole(PENDING_W);
    /// The classes as the kernel of the kinds reads them: a space of three bytes is a class of its own.
    static KINDS: Table = Table { ascii: &ASCII, whole: &WHOLE_W, under: &UNDER_W, index: WORDS.split_at(2 * BLOCKS).0, rows: &ROWS, none: NONE_W, yet: PENDING_W };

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
    pub(super) fn starts(bytes: &[u8], bits: &mut [u64], like: &mut [u64]) -> usize {
        // SAFETY: every load below is of 64 bytes that are there.
        let load = |a: &[u8]| { assert!(a.len() >= 64); unsafe { _mm512_loadu_si512(a.as_ptr().cast()) } };
        let at = |c: u8| _mm512_set1_epi8(c as i8);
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

        let mut kinds = Kinds::new(&KINDS);
        let (mut k1, mut k2, mut was) = (_mm512_setzero_si512(), _mm256_setzero_si256(), _mm512_setzero_si512());
        let (mut knl, mut first, mut flag, mut total) = (Run::default(), 1u64, false, 0usize);
        for i in 0..bits.len() {
            let mut chunk = kinds.chunk(bytes, i);
            let (c, mut left) = (chunk.kinds, chunk.left);
            // What the lanes wait for, asked of the classes by compares: it is ready before the lanes are.
            const { assert!(CR == 1 && LF == 2 && NEWLINE == 3 && EXTEND == 4 && ZWJ == 5 && FORMAT == 6) };
            // Past the end nothing starts: the bytes that are not there are passed over, whatever class a
            // zero has.
            let later = _mm512_cmpeq_epi8_mask(c, at(NONE_W)) | !chunk.there;
            let mut nl = _mm512_cmplt_epu8_mask(_mm512_sub_epi8(c, at(CR)), at(3));
            let mut over = _mm512_cmplt_epu8_mask(_mm512_sub_epi8(c, at(EXTEND)), at(3));
            let c = _mm512_permutexvar_epi8(rev, c);
            let (mut x, mut y, mut z, mut w) = (planes(c, tx), planes(c, ty), planes(c, tz), planes(c, tw));
            // What no row kept has: one by one, a bit into every lane that says something of its class.
            while left != 0 {
                let p = 64 * i + left.trailing_zeros() as usize;
                let low = left & left.wrapping_neg();
                let bit = _mm512_set1_epi64(low as i64);
                left &= left - 1;
                let k = KINDS.kind_at(bytes, p) as usize;
                if matches!(k as u8, CR | LF | NEWLINE) { nl |= low; }
                if matches!(k as u8, EXTEND | ZWJ | FORMAT) { over |= low; }
                x = _mm512_mask_or_epi64(x, X[k], x, bit);
                y = _mm512_mask_or_epi64(y, Y[k], y, bit);
                z = _mm512_mask_or_epi64(z, Z[k], z, bit);
                w = _mm512_mask_or_epi64(w, W[k], w, bit);
                // A row is kept for the chunks to come, and the last has none.
                if chunk.whole { kinds.keep(&mut chunk, bytes, p); }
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
            let mask = !(pass | none | (between | pairs) & free);
            bits[i] = mask;
            total += mask.count_ones() as usize;
            // A piece is a word by what it starts with.
            let mut ws = [0u64; 8];
            // SAFETY: eight words to eight words.
            unsafe { _mm512_storeu_si512(ws.as_mut_ptr().cast(), w) };
            like[i] = mask & ws[7];
            // The boundary before the sign between two of a kind: reverse HQ jumps back over `pass` for
            // every sign in this chunk at once; only a sign in the previous chunk walks back across `64 * i`.
            if between != 0 {
                let (prev, cross) = prev_before(between, pass);
                let cleared = mask & prev;
                if cleared != 0 {
                    bits[i] = mask & !cleared;
                    total -= cleared.count_ones() as usize;
                }
                if cross {
                    let mut q = 64 * i;
                    loop {
                        q -= 1;
                        while bytes[q] & 0xC0 == 0x80 { q -= 1; }
                        if !matches!(class_at(bytes, q), EXTEND | ZWJ | FORMAT) { break; }
                    }
                    let bit = 1u64 << (q % 64);
                    if bits[q / 64] & bit != 0 {
                        bits[q / 64] &= !bit;
                        total -= 1;
                    }
                }
            }
        }
        total
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokens_wide_and_lut_match_on_edge_cases() {
        let long_word = "a".repeat(700);
        let exact_256 = "b".repeat(256);
        let exact_512 = format!("{} {}", "c".repeat(255), "d".repeat(256));
        let spaces_then_word = format!("{}{}", " ".repeat(600), "hello");
        let dense_ascii = "a ".repeat(400);
        let dense_cjk = "中".repeat(400);
        let boundary_250 = format!("{} {}", " ".repeat(250), "w".repeat(5));
        let cases: [&str; 11] = [
            "",
            " ",
            "a",
            "Don't pay 3.50, ok?",
            &long_word,
            &exact_256,
            &exact_512,
            &spaces_then_word,
            &dense_ascii,
            &dense_cjk,
            &boundary_250,
        ];
        for text in cases {
            let w = words(text);
            let mut wide_it = w.tokens();
            let mut lut_it = w.tokens();
            lut_it.wide = false;

            let expected_ranges: Vec<Range<usize>> = w.token_ranges().collect();
            let expected_str: Vec<&str> = expected_ranges.iter().map(|r| &text[r.clone()]).collect();

            // Check `.next()` and `size_hint()` at every step on both paths.
            for it in [&mut wide_it, &mut lut_it] {
                let mut got = Vec::new();
                for rem in (0..=expected_str.len()).rev() {
                    assert_eq!(it.size_hint(), (rem, Some(rem)));
                    if let Some(tok) = it.next() {
                        got.push(tok);
                    } else {
                        assert_eq!(rem, 0);
                    }
                }
                assert_eq!(it.next(), None);
                assert_eq!(it.size_hint(), (0, Some(0)));
                assert_eq!(got, expected_str);
            }

            // Check `.fold()` on both `Tokens` and `TokenRanges`, both wide and LUT.
            let mut lut_fold_tok = w.tokens();
            lut_fold_tok.wide = false;
            let got_fold_wide: Vec<&str> = w.tokens().fold(Vec::new(), |mut v, t| { v.push(t); v });
            let got_fold_lut: Vec<&str> = lut_fold_tok.fold(Vec::new(), |mut v, t| { v.push(t); v });
            assert_eq!(got_fold_wide, expected_str);
            assert_eq!(got_fold_lut, expected_str);

            let mut lut_ranges = w.token_ranges();
            lut_ranges.0.wide = false;
            let got_ranges_wide: Vec<Range<usize>> = w.token_ranges().fold(Vec::new(), |mut v, r| { v.push(r); v });
            let got_ranges_lut: Vec<Range<usize>> = lut_ranges.fold(Vec::new(), |mut v, r| { v.push(r); v });
            assert_eq!(got_ranges_wide, expected_ranges);
            assert_eq!(got_ranges_lut, expected_ranges);
        }
    }
}
