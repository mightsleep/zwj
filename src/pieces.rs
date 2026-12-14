//! What a bitmap over the bytes of a text is for. The passes leave a bit at
//! the first byte of every cluster, and a compare for line ends leaves one
//! at the first byte of every line; the questions asked of a text in
//! clusters or in lines are questions of that bitmap, and none of them
//! reads the text again. How many there are is a count of bits, where the
//! fifth one starts is a select, which one a byte is in is a rank, and the
//! start at or before a byte is the two together.
//!
//! Rank and select are `hakmem::rank9`: a directory a third the size of the
//! bitmap, which is an eighth of the text, and no loop that depends on
//! where the bits are.

use core::ops::Range;
use hakmem::Words;
use hakmem::rank9::Rank9;
use std::sync::OnceLock;

/// The most bytes of a text whose bitmap is kept with the pieces and not on the heap.
pub(crate) const FEW: usize = 256;

/// A bitmap: of a short text here, of a longer one on the heap.
enum Bits {
    Few([u64; FEW / 64]),
    Many(Vec<u64>),
}

/// How many words of the bitmap a question about a neighbour looks at before it asks the directory.
const NEAR: usize = 4;

/// A text cut into pieces, and a bit at the byte where each starts: the
/// first at byte 0. Offsets are bytes of the text, indices count pieces
/// from 0.
///
/// What is asked of a text in clusters or in lines is asked of the bitmap, and nothing here reads the text
/// again. How many pieces there are is a count of bits, where the fifth starts is a select, which one a
/// byte is in is a rank, and the start at or before a byte is the two together. Beside the bitmap, which
/// is an eighth of the text, there is a directory a third its size, and no question has a loop that
/// depends on where the bits are. The directory is made by the first question that needs it: how many
/// pieces there are, the pieces in order and a neighbour near at hand are told by the bitmap alone.
///
/// ```
/// let clusters = zwj::clusters("e\u{301}🇨🇿!");
/// assert_eq!((clusters.index(4), clusters.offset(1)), (1, Some(3)));
/// assert_eq!((clusters.floor(5), clusters.ceil(5)), (3, 11));
/// assert_eq!((clusters.prev(3), clusters.next(3)), (Some(0), Some(11)));
/// assert_eq!(clusters.slice(1..3), "🇨🇿!");
/// ```
pub struct Pieces<'a> {
    text: &'a str,
    bits: Bits,
    /// How many pieces: the bits, counted once.
    len: usize,
    /// The directory of rank and select, made when a question first needs it: counting, iterating and a
    /// neighbour near at hand do not.
    dir: OnceLock<(Vec<u64>, Vec<u64>)>,
}

impl<'a> Pieces<'a> {
    /// From a bitmap over the bytes of `text`: a bit at byte 0, at every
    /// other byte where a piece starts, and none past the end.
    pub fn from_bits(text: &'a str, bits: Vec<u64>) -> Pieces<'a> {
        let len = bits.count_ones();
        Pieces::from_bits_len(text, bits, len)
    }

    /// From a bitmap whose set bits were counted while it was written.
    pub(crate) fn from_bits_len(text: &'a str, bits: Vec<u64>, len: usize) -> Pieces<'a> {
        debug_assert!(bits.len() == text.len().div_ceil(64) && bits.first().is_none_or(|w| w & 1 == 1));
        debug_assert_eq!(len, bits.count_ones());
        Pieces { text, bits: Bits::Many(bits), len, dir: OnceLock::new() }
    }

    /// From the bitmap of a text of [`FEW`] bytes at most, which is kept where the pieces are: nothing is
    /// asked of the allocator for a short text.
    pub(crate) fn few(text: &'a str, bits: [u64; FEW / 64]) -> Pieces<'a> {
        debug_assert!(text.len() <= FEW && (text.is_empty() || bits[0] & 1 == 1));
        // The words the text has, most often one: all four at once are counted by a longer way round.
        let len = bits[..text.len().div_ceil(64)].iter().map(|w| w.count_ones() as usize).sum();
        Pieces { text, bits: Bits::Few(bits), len, dir: OnceLock::new() }
    }

    fn dir(&self) -> Rank9<'_> {
        let (counts, select) = self.dir.get_or_init(|| {
            let (mut counts, mut select) = (vec![0; Rank9::counts_len(self.bits().len())], vec![0; Rank9::select_len(self.bits().len())]);
            Rank9::build(self.bits(), &mut counts, &mut select);
            (counts, select)
        });
        Rank9::from_parts(self.bits(), counts, select)
    }

    /// The bitmap, given back: what was asked of the allocator for it is there to be used again.
    pub(crate) fn into_bits(self) -> Vec<u64> {
        match self.bits {
            Bits::Few(_) => Vec::new(),
            Bits::Many(words) => words,
        }
    }

    /// The text the pieces are of.
    pub fn text(&self) -> &'a str {
        self.text
    }

    /// The bitmap: bit `i % 64` of word `i / 64` is set where a piece starts at byte `i`.
    #[inline]
    pub fn bits(&self) -> &[u64] {
        match &self.bits {
            Bits::Few(words) => &words[..self.text.len().div_ceil(64)],
            Bits::Many(words) => words,
        }
    }

    /// How many pieces the text has.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the text is empty: one that is not has a piece.
    pub fn is_empty(&self) -> bool {
        self.text.is_empty()
    }

    /// Whether a piece starts or the text ends at byte `at`.
    pub fn is_boundary(&self, at: usize) -> bool {
        at == self.text.len() || at < self.text.len() && self.bits()[at / 64] >> (at % 64) & 1 == 1
    }

    /// The last boundary at or before byte `at`: where the piece that
    /// holds the byte starts. `at` is at most the length of the text.
    pub fn floor(&self, at: usize) -> usize {
        assert!(at <= self.text.len());
        if at == self.text.len() { return at; }
        // Near at hand in nearly every text: the words at and before the byte, a few of them.
        let (w, b) = (at / 64, at % 64);
        let mut x = self.bits()[w] & (!0 >> (63 - b));
        for back in 0..NEAR.min(w + 1) {
            if x != 0 { return 64 * (w - back) + 63 - x.leading_zeros() as usize; }
            if back < w { x = self.bits()[w - back - 1]; }
        }
        self.offset(self.index(at)).unwrap()
    }

    /// The first boundary at or after byte `at`.
    pub fn ceil(&self, at: usize) -> usize {
        assert!(at <= self.text.len());
        let (w, b) = (at / 64, at % 64);
        if w == self.bits().len() { return self.text.len(); }
        let mut x = self.bits()[w] >> b << b;
        for on in 0..NEAR {
            if x != 0 { return 64 * (w + on) + x.trailing_zeros() as usize; }
            if w + on + 1 == self.bits().len() { return self.text.len(); }
            x = self.bits()[w + on + 1];
        }
        self.offset(self.dir().rank(at)).unwrap()
    }

    /// The boundary after byte `at`: where a cursor at `at` goes right.
    /// `None` at the end of the text.
    pub fn next(&self, at: usize) -> Option<usize> {
        (at < self.text.len()).then(|| self.ceil(at + 1))
    }

    /// The boundary before byte `at`: where a cursor at `at` goes left.
    /// `None` at the start of the text.
    pub fn prev(&self, at: usize) -> Option<usize> {
        (at > 0).then(|| self.floor(at - 1))
    }

    /// How many pieces start in the bytes `range`: the pieces between two boundaries, and the column of a
    /// cursor where the range is from the start of its line to it. A few words of the bitmap are counted as
    /// they are, and more by the directory.
    pub fn count_in(&self, range: Range<usize>) -> usize {
        assert!(range.start <= range.end && range.end <= self.text.len());
        let (from, to) = (range.start / 64, range.end / 64);
        if to - from >= NEAR {
            let before = |at: usize| if at == self.text.len() { self.len } else { self.dir().rank(at) };
            return before(range.end) - before(range.start);
        }
        // Up to the bit of `range.end` in the last word, and from the bit of `range.start` in the first.
        let word = |w: usize| self.bits().get(w).map_or(0, |&x| if w == to { x & !(!0 << (range.end % 64)) } else { x });
        (from..=to).map(|w| if w == from { word(w) >> (range.start % 64) } else { word(w) }.count_ones() as usize).sum()
    }

    /// The index of the piece that holds byte `at`, which is less than
    /// the length of the text.
    pub fn index(&self, at: usize) -> usize {
        assert!(at < self.text.len());
        // The starts up to and with `at`, less the one of its own piece.
        self.dir().rank(at + 1) - 1
    }

    /// The byte where piece `k` starts; the length of the text for the
    /// one after the last, `None` further on.
    pub fn offset(&self, k: usize) -> Option<usize> {
        self.dir().select(k).or_else(|| (k == self.len()).then_some(self.text.len()))
    }

    /// Piece `k`.
    pub fn get(&self, k: usize) -> Option<&'a str> {
        let from = self.offset(k).filter(|&i| i < self.text.len())?;
        Some(&self.text[from..self.ceil(from + 1)])
    }

    /// The pieces `range`, as much of it as the text has.
    pub fn slice(&self, range: Range<usize>) -> &'a str {
        let end = self.offset(range.end).unwrap_or(self.text.len());
        &self.text[self.offset(range.start).unwrap_or(end).min(end)..end]
    }

    /// The first `n` pieces, or the text where it has no more.
    pub fn prefix(&self, n: usize) -> &'a str {
        self.slice(0..n)
    }

    /// The last `n` pieces, or the text where it has no more.
    pub fn suffix(&self, n: usize) -> &'a str {
        self.slice(self.len.saturating_sub(n)..self.len)
    }

    /// The first `n` pieces and the rest.
    pub fn split_at(&self, n: usize) -> (&'a str, &'a str) {
        self.text.split_at(self.offset(n).unwrap_or(self.text.len()))
    }

    /// The most whole pieces from the start that are `bytes` bytes or fewer: a text cut to fit a field of
    /// that size with no piece cut in two.
    pub fn prefix_bytes(&self, bytes: usize) -> &'a str {
        &self.text[..self.floor(bytes.min(self.text.len()))]
    }

    /// The boundary `n` pieces on from byte `at`, or back where `n` is less than zero: [`next`](Self::next)
    /// or [`prev`](Self::prev) that many times, and the end or the start of the text where there are no
    /// more. One select, however far.
    pub fn step(&self, at: usize, n: isize) -> usize {
        assert!(at <= self.text.len());
        match n {
            0 => at,
            1.. if at == self.text.len() => at,
            1.. => self.offset(self.index(at).saturating_add(n.unsigned_abs())).unwrap_or(self.text.len()),
            _ if at == 0 => 0,
            // The first step back is to the start of the piece the byte before is in.
            _ => self.offset(self.index(at - 1).saturating_sub(n.unsigned_abs() - 1)).unwrap(),
        }
    }

    /// The text `n` pieces at a time, the last with what is left.
    ///
    /// # Panics
    ///
    /// If `n` is zero.
    pub fn chunks(&self, n: usize) -> impl Iterator<Item = &'a str> + '_ {
        assert!(n > 0);
        (0..self.len.div_ceil(n)).map(move |i| self.slice(i * n..(i + 1) * n))
    }

    /// The pieces with the byte each starts at, in order, from either end.
    pub fn indices(&self) -> Indices<'_, 'a> {
        Indices(self.iter())
    }

    /// The bytes where pieces start, in order.
    pub fn offsets(&self) -> impl Iterator<Item = usize> + '_ {
        self.bits().iter().enumerate().flat_map(|(w, &x)| {
            let mut x = x;
            core::iter::from_fn(move || {
                (x != 0).then(|| {
                    let i = x.trailing_zeros() as usize;
                    x &= x - 1;
                    64 * w + i
                })
            })
        })
    }

    /// The pieces, in order, from either end.
    pub fn iter(&self) -> Iter<'_, 'a> {
        let first = self.bits().first().map_or(0, |w| w & !1);
        Iter { pieces: self, left: self.len(), index: 0, from: 0, front: (0, first), to: self.text.len(), back: (self.bits().len().saturating_sub(1), self.bits().last().copied().unwrap_or(0)) }
    }
}

impl<'p, 'a> IntoIterator for &'p Pieces<'a> {
    type Item = &'a str;
    type IntoIter = Iter<'p, 'a>;

    fn into_iter(self) -> Iter<'p, 'a> {
        self.iter()
    }
}

/// The pieces are what it is.
impl core::fmt::Debug for Pieces<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_list().entries(self).finish()
    }
}

/// The pieces of a text in order, from either end: [`Pieces::iter`]. How many are left is known, so each end
/// looks for the next start in the bitmap and has no need to know where the other is.
#[derive(Clone, Debug)]
pub struct Iter<'p, 'a> {
    pieces: &'p Pieces<'a>,
    left: usize,
    /// Which piece the next is.
    index: usize,
    /// Where the next piece starts, and the word of the bitmap the start after it is looked for in, with
    /// the bits of the starts up to here taken out.
    from: usize,
    front: (usize, u64),
    /// Where the last piece ends, and the word its start is looked for in, with the bits of the starts from
    /// here on taken out.
    to: usize,
    back: (usize, u64),
}

impl<'a> Iter<'_, 'a> {
    #[inline]
    fn fold_indices<B, F>(self, mut init: B, mut f: F) -> B
    where
        F: FnMut(B, usize, &'a str) -> B,
    {
        if self.left == 0 { return init; }
        let (text, bits) = (self.pieces.text, self.pieces.bits());
        let (mut from, mut rem) = (self.from, self.left - 1);
        let (mut w, mut x) = self.front;
        while rem != 0 {
            if x == 0 {
                w += 1;
                x = bits[w];
                continue;
            }
            let base = 64 * w;
            if x == !0 && rem >= 64 {
                rem -= 64;
                init = f(init, from, &text[from..base]);
                for k in 0..63usize {
                    let at = base + k;
                    init = f(init, at, &text[at..at + 1]);
                }
                from = base + 63;
            } else {
                let n = x.count_ones() as usize;
                if n <= rem {
                    rem -= n;
                    while x != 0 {
                        let next = base + x.trailing_zeros() as usize;
                        x &= x - 1;
                        init = f(init, from, &text[from..next]);
                        from = next;
                    }
                } else {
                    while rem != 0 {
                        let next = base + x.trailing_zeros() as usize;
                        x &= x - 1;
                        init = f(init, from, &text[from..next]);
                        from = next;
                        rem -= 1;
                    }
                }
            }
            x = 0;
        }
        f(init, from, &text[from..self.to])
    }
}

impl<'a> Iterator for Iter<'_, 'a> {
    type Item = &'a str;

    fn next(&mut self) -> Option<&'a str> {
        if self.left == 0 { return None; }
        self.left -= 1;
        self.index += 1;
        let from = self.from;
        // The last piece left ends where the other end has come to: a start is there for the others.
        self.from = if self.left == 0 { self.to } else {
            let (mut w, mut x) = self.front;
            while x == 0 { w += 1; x = self.pieces.bits()[w]; }
            self.front = (w, x & (x - 1));
            64 * w + x.trailing_zeros() as usize
        };
        Some(&self.pieces.text[from..self.from])
    }

    #[inline]
    fn fold<B, F>(self, init: B, mut f: F) -> B
    where
        F: FnMut(B, &'a str) -> B,
    {
        self.fold_indices(init, |acc, _, piece| f(acc, piece))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.left, Some(self.left))
    }

    fn count(self) -> usize {
        self.left
    }

    /// A few are stepped over, and more by one select.
    fn nth(&mut self, n: usize) -> Option<&'a str> {
        if n >= self.left {
            self.left = 0;
            return None;
        }
        if n >= FAR {
            let at = self.pieces.offset(self.index + n).unwrap();
            (self.left, self.index, self.from) = (self.left - n, self.index + n, at);
            self.front = (at / 64, self.pieces.bits()[at / 64] & (!1 << (at % 64)));
        } else {
            for _ in 0..n { self.next(); }
        }
        self.next()
    }
}

impl<'a> DoubleEndedIterator for Iter<'_, 'a> {
    fn next_back(&mut self) -> Option<&'a str> {
        if self.left == 0 { return None; }
        self.left -= 1;
        let to = self.to;
        let (mut w, mut x) = self.back;
        while x == 0 { w -= 1; x = self.pieces.bits()[w]; }
        let b = 63 - x.leading_zeros() as usize;
        self.back = (w, x & !(1 << b));
        self.to = 64 * w + b;
        Some(&self.pieces.text[self.to..to])
    }
}

/// How many pieces an iterator steps over one by one before it asks the directory.
const FAR: usize = 8;

/// The pieces of a text with the byte each starts at: [`Pieces::indices`].
#[derive(Clone, Debug)]
pub struct Indices<'p, 'a>(Iter<'p, 'a>);

impl<'a> Iterator for Indices<'_, 'a> {
    type Item = (usize, &'a str);

    fn next(&mut self) -> Option<(usize, &'a str)> {
        let at = self.0.from;
        self.0.next().map(|piece| (at, piece))
    }

    #[inline]
    fn fold<B, F>(self, init: B, mut f: F) -> B
    where
        F: FnMut(B, (usize, &'a str)) -> B,
    {
        self.0.fold_indices(init, |acc, at, piece| f(acc, (at, piece)))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.0.size_hint()
    }

    fn count(self) -> usize {
        self.0.left
    }

    fn nth(&mut self, n: usize) -> Option<(usize, &'a str)> {
        let piece = self.0.nth(n)?;
        Some((self.0.from - piece.len(), piece))
    }
}

impl<'a> DoubleEndedIterator for Indices<'_, 'a> {
    fn next_back(&mut self) -> Option<(usize, &'a str)> {
        self.0.next_back().map(|piece| (self.0.to, piece))
    }
}

impl ExactSizeIterator for Indices<'_, '_> {}
impl core::iter::FusedIterator for Indices<'_, '_> {}

/// Piece `k`.
///
/// # Panics
///
/// If the text has no such piece: [`Pieces::get`] says so with `None`.
impl core::ops::Index<usize> for Pieces<'_> {
    type Output = str;

    fn index(&self, k: usize) -> &str {
        self.get(k).unwrap_or_else(|| panic!("piece {k} of {}", self.len))
    }
}

impl ExactSizeIterator for Iter<'_, '_> {}
impl core::iter::FusedIterator for Iter<'_, '_> {}

#[cfg(test)]
mod tests {
    use super::Pieces;

    fn check(p: &Pieces<'_>) {
        let all: Vec<&str> = {
            let mut it = p.iter();
            let mut v = Vec::new();
            while let Some(s) = it.next() { v.push(s); }
            v
        };
        let all_idx: Vec<(usize, &str)> = {
            let mut it = p.indices();
            let mut v = Vec::new();
            while let Some(pair) = it.next() { v.push(pair); }
            v
        };

        // Check `fold` from multiple front and back trim points, including 0 and 1 remaining.
        let n = all.len();
        let trims = [0usize, 1, 2, 63, 64, 65, n.saturating_sub(1), n];
        for &front in &trims {
            for &back in &trims {
                if front + back > n { continue; }
                let mut it = p.iter();
                for _ in 0..front { it.next(); }
                for _ in 0..back { it.next_back(); }
                let got: Vec<&str> = it.fold(Vec::new(), |mut v, s| { v.push(s); v });
                assert_eq!(got, &all[front..n - back], "iter fold front={front} back={back}");

                let mut iit = p.indices();
                for _ in 0..front { iit.next(); }
                for _ in 0..back { iit.next_back(); }
                let got_idx: Vec<(usize, &str)> = iit.fold(Vec::new(), |mut v, pair| { v.push(pair); v });
                assert_eq!(got_idx, &all_idx[front..n - back], "indices fold front={front} back={back}");
            }
        }
    }

    #[test]
    fn fold_matches_next_from_any_front_and_back_position() {
        let ascii = "a".repeat(260);
        let sparse = format!("{}\n{}\n{}", "x".repeat(140), "y".repeat(140), "z".repeat(140));
        let mixed = format!("{} e\u{301}🇨🇿 {}", "hello world ".repeat(20), "a".repeat(130));
        check(&crate::clusters(""));
        check(&crate::clusters("a"));
        check(&crate::clusters(&ascii));
        check(&crate::lines(&sparse));
        check(&crate::words(&mixed));
        check(&crate::wraps(&mixed));
    }
}
