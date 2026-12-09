//! Scans over streams of words: what moves along a word moves by a carry
//! chain, and what leaves the top of one word enters the bottom of the
//! next as a carried bit. Position 0 is the first of the stream.
//!
//! Candidates for hakmem, which has the first two inside one word
//! (`shl(1)`, `wrapping_add`) and the third as `fill_up` in six rounds.

use hakmem::Word;

/// The stream one position later: bit `i` of the result is bit `i - 1`
/// of `x`. `carry` is the last bit of the word before, and becomes the
/// last bit of this one.
#[inline(always)]
pub fn delay<W: Word>(x: W, carry: &mut bool) -> W {
    let out = x.shl(1).or(if *carry { W::ONE } else { W::ZERO });
    *carry = x.bit(W::BITS - 1);
    out
}

/// `a + b`, the stream as one long number, least significant bit first.
#[inline(always)]
pub fn add<W: Word>(a: W, b: W, carry: &mut bool) -> W {
    let sum = a.wrapping_add(b).wrapping_add(if *carry { W::ONE } else { W::ZERO });
    // A carry leaves a position that generates one, or passes one on.
    *carry = a.and(b).or(a.or(b).and(sum.not())).bit(W::BITS - 1);
    sum
}

/// Every marker on a member of `class` moves to the first position after
/// the run of members it is in; the other markers stay. Parabix's
/// ScanThru, for markers that need not all be on the class.
#[inline(always)]
pub fn scan_thru<W: Word>(markers: W, class: W, carry: &mut bool) -> W {
    let on = markers.and(class);
    add(on, class, carry).and(class.not()).or(markers.and(class.not()))
}

/// The runs of `run` that begin at a position of `starts`, whole.
/// `starts` holds first positions of runs only.
#[inline(always)]
pub fn runs_from<W: Word>(run: W, starts: W, carry: &mut bool) -> W {
    run.and(add(run, starts, carry).not())
}

#[cfg(test)]
mod tests {
    use super::*;

    type Stream = Vec<bool>;

    fn bits(words: &[u8]) -> Stream { words.iter().flat_map(|w| (0..8).map(move |i| w >> i & 1 == 1)).collect() }

    fn over(a: &[u8], b: &[u8], f: impl Fn(u8, u8, &mut bool) -> u8) -> Stream {
        let mut c = false;
        bits(&a.iter().zip(b).map(|(&x, &y)| f(x, y, &mut c)).collect::<Vec<_>>())
    }

    /// A million pairs of streams of two `u8` words, and a third word so that
    /// what leaves the second is seen.
    fn pairs() -> impl Iterator<Item = ([u8; 3], [u8; 3])> {
        (0..=0xFFFFu16).step_by(61).flat_map(|a| (0..=0xFFFFu16).step_by(67).map(move |b| {
            let ([a0, a1], [b0, b1]) = (a.to_le_bytes(), b.to_le_bytes());
            ([a0, a1, a0 ^ b1], [b0, b1, 0])
        }))
    }

    #[test]
    fn delay_is_the_position_before() {
        for (a, _) in pairs() {
            let got = over(&a, &a, |x, _, c| delay(x, c));
            let x = bits(&a);
            assert!((0..24).all(|i| got[i] == (i > 0 && x[i - 1])), "{a:02X?}");
        }
    }

    #[test]
    fn add_is_addition() {
        for (a, b) in pairs() {
            let n = |w: &[u8; 3]| u32::from_le_bytes([w[0], w[1], w[2], 0]);
            let sum = (n(&a) + n(&b)) & 0xFF_FFFF;
            assert_eq!(over(&a, &b, add), bits(&sum.to_le_bytes()[..3]), "{a:02X?} + {b:02X?}");
        }
    }

    #[test]
    fn scan_thru_walks_each_marker_past_its_run() {
        for (m, c) in pairs() {
            let got = over(&m, &c, scan_thru);
            let (mb, cb) = (bits(&m), bits(&c));
            let mut want = vec![false; 25];
            for i in (0..24).filter(|&i| mb[i]) {
                let mut j = i;
                while j < 24 && cb[j] { j += 1 }
                want[j] = true;
            }
            assert_eq!(got, want[..24], "markers {m:02X?} class {c:02X?}");
        }
    }

    #[test]
    fn runs_from_keeps_the_runs_that_start_there() {
        for (r, s) in pairs() {
            let rb = bits(&r);
            let first = |i: usize| rb[i] && (i == 0 || !rb[i - 1]);
            // The contract: starts are first positions of runs.
            let sb: Stream = bits(&s).iter().enumerate().map(|(i, &x)| x && first(i)).collect();
            let s: Vec<u8> = sb.chunks(8).map(|w| w.iter().enumerate().fold(0, |a, (i, &x)| a | (x as u8) << i)).collect();
            let got = over(&r, &s, runs_from);
            let mut keep = false;
            let want: Stream = (0..24).map(|i| { if first(i) { keep = sb[i] } rb[i] && keep }).collect();
            assert_eq!(got, want, "runs {r:02X?} starts {s:02X?}");
        }
    }
}
