//! The third pass: the breaks, one bit a code point, go back onto the
//! bytes, each onto the first byte of its code point. One PDEP a chunk.

use hakmem::isa::Isa;

/// The 64 bits of a bit stream from position `pos`. Reads the word after
/// the one `pos` is in unless `pos` is a multiple of 64.
#[inline(always)]
fn window(words: &[u64], pos: usize) -> u64 {
    let (q, r) = (pos / 64, pos % 64);
    if r == 0 { words[q] } else { words[q] >> r | words[q + 1] << (64 - r) }
}

/// `bounds[c]` gets a bit at every byte of chunk `c` that starts a
/// cluster: the next `starts[c].count_ones()` bits of `breaks`, deposited
/// under `starts[c]`, the code point starts of the chunk.
///
/// `breaks` has a word to spare after the last bit that is read.
#[inline(always)]
pub fn deposit<I: Isa>(cpu: I, breaks: &[u64], starts: &[u64], bounds: &mut [u64]) {
    let mut pos = 0;
    for (b, &s) in bounds.iter_mut().zip(starts) {
        *b = cpu.pdep(window(breaks, pos), s);
        pos += s.count_ones() as usize;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A bit at a time.
    fn slow(breaks: &[u64], starts: &[u64]) -> Vec<u64> {
        let mut pos = 0;
        starts.iter().map(|&s| {
            (0..64).filter(|i| s >> i & 1 == 1).fold(0, |b, i| { let bit = breaks[pos / 64] >> (pos % 64) & 1; pos += 1; b | bit << i })
        }).collect()
    }

    #[test]
    fn every_level_deposits_like_a_loop() {
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        let mut rnd = || { x ^= x << 13; x ^= x >> 7; x ^= x << 17; x };
        for n in [0usize, 1, 2, 7, 64, 200] {
            // Dense, sparse, full and empty chunks.
            let starts: Vec<u64> = (0..n).map(|i| match i % 4 { 0 => rnd(), 1 => rnd() & rnd() & rnd(), 2 => !0, _ => 0 }).collect();
            let breaks: Vec<u64> = (0..n + 1).map(|_| rnd()).collect();
            let want = slow(&breaks, &starts);
            for level in hakmem::isa::available() {
                let mut got = vec![0; n];
                hakmem::dispatch!(level, |cpu| deposit(cpu, &breaks, &starts, &mut got));
                assert_eq!(got, want, "{level:?}, {n} chunks");
            }
        }
    }
}
