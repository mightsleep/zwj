//! Lines, as a bitmap of where they start. A line ends after LF, after CR
//! LF, and after a CR that no LF follows: the three line ends of the
//! Language Server Protocol, and of every text file there has been. So a
//! line starts after an LF, or after a CR at a byte that is no LF. Two
//! compares a chunk and a bit carried for each: nothing here needs the
//! tables or AVX-512, and it runs on whatever `hakmem` finds.

use crate::pieces::Pieces;
use hakmem::Lanes;
use hakmem::isa::Isa;

/// The lines of a text, each with its line end. A text that ends in a line
/// end has no empty line after it.
///
/// A line ends after LF, after CR LF, and after a CR that no LF follows: the three line ends of the
/// Language Server Protocol.
///
/// ```
/// let lines = zwj::lines("one\rtwo\r\n\nfour");
/// assert!(lines.iter().eq(["one\r", "two\r\n", "\n", "four"]));
/// ```
pub fn lines(text: &str) -> Lines<'_> {
    let mut bits = vec![0u64; text.len().div_ceil(64)];
    let len = hakmem::dispatch!(|cpu| starts(cpu, text.as_bytes(), &mut bits));
    Pieces::from_bits_len(text, bits, len)
}

/// A text and where its lines start.
pub type Lines<'a> = Pieces<'a>;

#[inline(always)]
fn starts<I: Isa>(cpu: I, bytes: &[u8], bits: &mut [u64]) -> usize {
    let (cr, lf) = (I::U8x64::splat(cpu, b'\r'), I::U8x64::splat(cpu, b'\n'));
    // The text starts a line, as if an LF stood before it.
    let (mut after_cr, mut after_lf, mut total) = (0u64, 1u64, 0usize);
    for (chunk, out) in bytes.chunks(64).zip(bits.iter_mut()) {
        let mut last = [0u8; 64];
        let v = I::U8x64::load(cpu, if chunk.len() == 64 { chunk } else { last[..chunk.len()].copy_from_slice(chunk); &last });
        let (c, l) = (v.cmp_eq(cr).to_bitmask(), v.cmp_eq(lf).to_bitmask());
        let w = l << 1 | after_lf | (c << 1 | after_cr) & !l;
        *out = w;
        total += w.count_ones() as usize;
        (after_cr, after_lf) = (c >> 63, l >> 63);
    }
    // The padding of the last chunk is no LF: a line would start in it after a CR.
    if bytes.len() % 64 != 0 {
        let last = bits.last_mut().unwrap();
        let masked = *last & ((1u64 << (bytes.len() % 64)) - 1);
        total -= (*last ^ masked).count_ones() as usize;
        *last = masked;
    }
    total
}
