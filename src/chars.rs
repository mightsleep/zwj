//! Code points and units of UTF-16, as bitmaps over the bytes. A code point starts at every byte that is no
//! continuation, which is one compare a chunk. A unit of UTF-16 is a code point, and for a code point of four
//! bytes one more: a second bit at its second byte, and the bits up to a byte are the units before it.

use crate::pieces::Pieces;
use hakmem::Lanes;
use hakmem::isa::Isa;

/// The code points of a text: the n-th, how many, and which one a byte is in, none of them by a walk from
/// the start.
///
/// ```
/// let chars = zwj::chars("naïve 🇨🇿");
/// assert_eq!((chars.len(), chars.get(2), chars.offset(3)), (8, Some("ï"), Some(4)));
/// assert_eq!(chars.index(5), 4);
/// ```
pub fn chars(text: &str) -> Chars<'_> {
    let mut bits = vec![0u64; text.len().div_ceil(64)];
    let len = hakmem::dispatch!(|cpu| starts::<_, false>(cpu, text.as_bytes(), &mut bits));
    Pieces::from_bits_len(text, bits, len)
}

/// A text and where its code points start.
pub type Chars<'a> = Pieces<'a>;

/// Where the units of UTF-16 of a text are among its bytes: what a protocol that counts in them asks of a
/// text kept in UTF-8, each way without a walk from the start.
///
/// ```
/// let units = zwj::utf16("a🇨🇿b");
/// assert_eq!((units.len(), units.at(9)), (6, 5));
/// assert_eq!((units.byte(5), units.byte(2), units.byte(6), units.byte(7)), (Some(9), Some(1), Some(10), None));
/// ```
pub fn utf16(text: &str) -> Utf16<'_> {
    let mut bits = vec![0u64; text.len().div_ceil(64)];
    let len = hakmem::dispatch!(|cpu| starts::<_, true>(cpu, text.as_bytes(), &mut bits));
    Utf16(Pieces::from_bits_len(text, bits, len))
}

/// A text and where its units of UTF-16 are: [`utf16`].
// Pieces that are never cut: one starts in the middle of a code point of four bytes.
pub struct Utf16<'a>(Pieces<'a>);

impl<'a> Utf16<'a> {
    /// The text.
    pub fn text(&self) -> &'a str {
        self.0.text()
    }

    /// How many units of UTF-16 the text is.
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// Whether the text is empty.
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// How many units are before byte `at`, which is at most the length of the text: the offset in UTF-16
    /// of an offset in bytes. A byte inside a code point is as the first of it.
    pub fn at(&self, at: usize) -> usize {
        self.0.count_in(0..self.text().floor_char_boundary(at))
    }

    /// The byte where the code point of unit `k` starts: the offset in bytes of an offset in UTF-16. The
    /// second unit of a pair is of the code point the first is of. The length of the text for the unit
    /// after the last, `None` further on.
    pub fn byte(&self, k: usize) -> Option<usize> {
        self.0.offset(k).map(|at| self.text().floor_char_boundary(at))
    }
}

impl core::fmt::Debug for Utf16<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Utf16").field("text", &self.text()).field("len", &self.len()).finish()
    }
}

/// A bit at every byte that is no continuation; with `UNITS`, one more at the byte after a lead of four.
#[inline(always)]
fn starts<I: Isa, const UNITS: bool>(cpu: I, bytes: &[u8], bits: &mut [u64]) -> usize {
    let (top, cont, four) = (I::U8x64::splat(cpu, 0xC0), I::U8x64::splat(cpu, 0x80), I::U8x64::splat(cpu, 0xF0));
    let (mut owed, mut total) = (0u64, 0usize);
    for (chunk, out) in bytes.chunks(64).zip(bits.iter_mut()) {
        let mut last = [0u8; 64];
        let v = I::U8x64::load(cpu, if chunk.len() == 64 { chunk } else { last[..chunk.len()].copy_from_slice(chunk); &last });
        let mut w = !v.and(top).cmp_eq(cont).to_bitmask();
        if UNITS {
            let f = v.cmp_ge(four).to_bitmask();
            w |= f << 1 | owed;
            owed = f >> 63;
        }
        *out = w;
        total += w.count_ones() as usize;
    }
    // The padding of the last chunk is no continuation.
    if bytes.len() % 64 != 0 {
        let last = bits.last_mut().unwrap();
        let masked = *last & ((1u64 << (bytes.len() % 64)) - 1);
        total -= (*last ^ masked).count_ones() as usize;
        *last = masked;
    }
    total
}
