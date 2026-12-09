//! The clusters of a text, behind a type that has seen the CPU: the passes
//! are `unsafe` for the features they are compiled with, and this is where
//! that ends.
//!
//! The clusters of a part of a text need no pass over what is before it.
//! What the rules remember, they remember through runs of Extend, ZWJ and
//! regional indicators: after any other code point the machine is in one
//! state whatever came before. [`Segmenter::clusters_in`] walks back to
//! such a code point and starts there, as at the start of a text.

use crate::classify::{Cache, Stats, Tables};
use crate::pipeline::{bufs, leveled, pass2_tables, words, Pass2};
use crate::scout::{plain, Plain};
use crate::pieces::Pieces;
use crate::ucd::{GCBS, INCBS, START, Sym, intern, step};
use core::ops::Range;
use hakmem::Words;

/// The tables of the passes, built once.
pub struct Segmenter {
    t: Tables,
    q: Pass2,
    pl: Plain,
    /// Per class id: the state after a code point of the class is one,
    /// whatever the state before it.
    resets: Vec<bool>,
}

/// The classes that forget: worked out from the machine, over every state
/// it can be in, not written down.
fn resets(names: &[String]) -> Vec<bool> {
    let syms: Vec<Sym> = names
        .iter()
        .map(|line| {
            let f: Vec<&str> = line.split(' ').collect();
            Sym { gcb: intern(f[0], &GCBS), pict: f[1] == "1", incb: intern(f[2], &INCBS) }
        })
        .collect();
    let mut states = vec![START];
    let mut done = 0;
    while done < states.len() {
        for &x in &syms {
            let s = step(states[done], x);
            if !states.contains(&s) {
                states.push(s);
            }
        }
        done += 1;
    }
    syms.iter().map(|&x| states.iter().all(|&s| step(s, x) == step(START, x))).collect()
}

impl Segmenter {
    /// From the tables of the classifier; `None` on a machine the passes
    /// cannot run on: they need AVX-512 with VBMI, VBMI2 and BITALG, and BMI2.
    pub fn new(t: Tables) -> Option<Segmenter> {
        let have = is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512bw")
            && is_x86_feature_detected!("avx512vbmi")
            && is_x86_feature_detected!("avx512vbmi2")
            && is_x86_feature_detected!("avx512bitalg")
            && is_x86_feature_detected!("bmi2");
        have.then(|| {
            let (q, pl, resets) = (pass2_tables(&t, &words(&t)), plain(&t), resets(&t.names));
            Segmenter { t, q, pl, resets }
        })
    }

    /// With the tables read from `ucd/tables.bin`, as the binaries read them.
    pub fn load() -> Option<Segmenter> {
        Segmenter::new(crate::classify::load())
    }

    /// The clusters of a text. One pass over it, and a copy of it for the
    /// pass to read past the ends of: the prototype's, not the method's.
    pub fn clusters<'a>(&self, text: &'a str) -> Clusters<'a> {
        let mut bits = self.bits(text);
        bits.truncate(text.len().div_ceil(64));
        Pieces::from_bits(text, bits)
    }

    /// A bit at every byte of `text` where a cluster starts.
    fn bits(&self, text: &str) -> Vec<u64> {
        let mut b = bufs(text);
        let (mut st, mut segs) = (Stats::default(), 0);
        // SAFETY: `new` saw the features the passes are compiled for.
        unsafe { leveled(&self.t, &self.q, &self.pl, text, &mut b, &mut st, &mut Cache::new(), &mut segs) };
        b.bounds
    }

    /// The start of the last code point before byte `at` whose class
    /// forgets, or 0.
    fn reset_before(&self, text: &str, at: usize) -> usize {
        let class = |c: char| self.t.rows[self.t.block_row[c as usize >> 6] as usize][c as usize & 63];
        text[..at].char_indices().rev().find(|&(_, c)| self.resets[class(c) as usize]).map_or(0, |(i, _)| i)
    }

    /// The clusters of the bytes `range` of `text`, and the byte where the
    /// first of them starts: the clusters that hold a byte of the range,
    /// whole, as [`clusters`](Self::clusters) of the whole text has them.
    /// An empty range at a boundary holds none. The text before the range
    /// is read back to where the rules forget, which is a code point or two
    /// in a text and the length of a run of marks or flags at the worst;
    /// the text after it to the end of the last cluster.
    pub fn clusters_in<'a>(&self, text: &'a str, range: Range<usize>) -> (usize, Clusters<'a>) {
        assert!(range.start <= range.end && range.end <= text.len());
        if range.start == text.len() {
            return (range.start, Pieces::from_bits(&text[range.start..], Vec::new()));
        }
        // A code point that forgets, before the one the range starts in:
        // from there on the pass says what it would say in the whole text.
        // What it says at the code point itself, it says of a start of text.
        let mut from = self.reset_before(text, text.floor_char_boundary(range.start));
        let mut more = 64;
        loop {
            let to = text.ceil_char_boundary((range.end + more).min(text.len()));
            let bits = self.bits(&text[from..to]);
            let bit = |i: usize| bits[(i - from) / 64] >> ((i - from) % 64) & 1 == 1;
            // The last start at or before the range's, after `from` or at 0.
            let start = (from + 1..=range.start.min(to - 1).max(from)).rev().find(|&i| bit(i)).or((from == 0 || to == from).then_some(from));
            let Some(start) = start else {
                from = self.reset_before(text, from);
                continue;
            };
            // The first start at or after the range's end, before `to`: the
            // pass cannot tell whether the cluster it has last ends at `to`.
            let end = (range.end.max(start)..to).find(|&i| bit(i)).or((to == text.len()).then_some(to));
            let Some(end) = end else {
                more *= 4;
                continue;
            };
            let words = (0..(end - start).div_ceil(64)).map(|w| {
                let left = end - start - 64 * w;
                bits.window(start - from + 64 * w) & if left >= 64 { !0 } else { (1 << left) - 1 }
            });
            return (start, Pieces::from_bits(&text[start..end], words.collect()));
        }
    }
}

/// A text and where its clusters start.
pub type Clusters<'a> = Pieces<'a>;
