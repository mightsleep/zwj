//! What the bitmap is for. The passes leave a bit at the first byte of
//! every cluster; the questions asked of a text in clusters are questions
//! of that bitmap, and none of them reads the text again. How many there
//! are is a count of bits, where the fifth one starts is a select, which
//! one a byte is in is a rank, and the boundary at or before a byte is the
//! last bit not above it.
//!
//! Count and select would walk the bitmap from its start. So every 512
//! bytes of text the number of clusters before them is kept, one word for
//! eight: a rank is then at most eight words away, and a select is a
//! search among the kept numbers and the same eight words.

use crate::classify::{Cache, Stats, Tables};
use crate::pipeline::{bufs, leveled, pass2_tables, words, Pass2};
use crate::scout::{plain, Plain};
use core::ops::Range;
use hakmem::Bits;

/// The tables of the passes, built once.
pub struct Segmenter {
    t: Tables,
    q: Pass2,
    pl: Plain,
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
            let (q, pl) = (pass2_tables(&t, &words(&t)), plain(&t));
            Segmenter { t, q, pl }
        })
    }

    /// With the tables read from `ucd/tables.bin`, as the binaries read them.
    pub fn load() -> Option<Segmenter> {
        Segmenter::new(crate::classify::load())
    }

    /// The clusters of a text. One pass over it, and a copy of it for the
    /// pass to read past the ends of: the prototype's, not the method's.
    pub fn clusters<'a>(&self, text: &'a str) -> Clusters<'a> {
        let mut b = bufs(text);
        // SAFETY: `new` saw the features the passes are compiled for.
        unsafe {
            leveled(
                &self.t,
                &self.q,
                &self.pl,
                text,
                &mut b,
                &mut Stats::default(),
                &mut Cache::new(),
                &mut 0,
            )
        };
        Clusters::from_bits(text, b.bounds)
    }
}

/// A text and where its clusters start. Offsets are bytes of the text,
/// indices count clusters from 0.
pub struct Clusters<'a> {
    text: &'a str,
    bits: Vec<u64>,
    before: Vec<usize>,
}

/// Words of the bitmap between two kept counts.
const STEP: usize = 8;

impl<'a> Clusters<'a> {
    /// From a bitmap over the bytes of `text`, a bit at every cluster
    /// start and none past the end.
    pub fn from_bits(text: &'a str, bits: Vec<u64>) -> Clusters<'a> {
        debug_assert!(bits.len() == text.len().div_ceil(64));
        let mut before = Vec::with_capacity(bits.len() / STEP + 2);
        let mut n = 0;
        before.push(0);
        for group in bits.chunks(STEP) {
            n += group.iter().map(|w| w.count_ones() as usize).sum::<usize>();
            before.push(n);
        }
        Clusters { text, bits, before }
    }

    pub fn text(&self) -> &'a str {
        self.text
    }

    /// The bitmap: bit `i % 64` of word `i / 64` is set where a cluster starts at byte `i`.
    pub fn bits(&self) -> &[u64] {
        &self.bits
    }

    /// How many clusters the text has.
    pub fn count(&self) -> usize {
        *self.before.last().unwrap()
    }

    pub fn is_empty(&self) -> bool {
        self.text.is_empty()
    }

    /// Whether a cluster starts or the text ends at byte `at`.
    pub fn is_boundary(&self, at: usize) -> bool {
        at == self.text.len() || at < self.text.len() && self.bits[at / 64] >> (at % 64) & 1 == 1
    }

    /// The last boundary at or before byte `at`: where the cluster that
    /// holds the byte starts. `at` is at most the length of the text.
    pub fn floor(&self, at: usize) -> usize {
        assert!(at <= self.text.len());
        if at == self.text.len() {
            return at;
        }
        let mut w = at / 64;
        let mut x = self.bits[w] & (!0 >> (63 - at % 64));
        // A text starts a cluster at byte 0: the walk ends there at the latest.
        while x == 0 {
            w -= 1;
            x = self.bits[w];
        }
        64 * w + 63 - x.leading_zeros() as usize
    }

    /// The first boundary at or after byte `at`.
    pub fn ceil(&self, at: usize) -> usize {
        assert!(at <= self.text.len());
        let mut w = at / 64;
        if w == self.bits.len() {
            return self.text.len();
        }
        let mut x = self.bits[w] & (!0 << (at % 64));
        while x == 0 {
            w += 1;
            if w == self.bits.len() {
                return self.text.len();
            }
            x = self.bits[w];
        }
        64 * w + x.trailing_zeros() as usize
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

    /// The index of the cluster that holds byte `at`, which is less than
    /// the length of the text.
    pub fn index(&self, at: usize) -> usize {
        assert!(at < self.text.len());
        let (w, g) = (at / 64, at / 64 / STEP);
        let whole: usize = self.bits[STEP * g..w]
            .iter()
            .map(|x| x.count_ones() as usize)
            .sum();
        // The starts up to and with `at`, less the one of its own cluster.
        self.before[g] + whole + (self.bits[w] & (!0 >> (63 - at % 64))).count_ones() as usize - 1
    }

    /// The byte where cluster `k` starts; the length of the text for the
    /// one after the last, `None` further on.
    pub fn offset(&self, k: usize) -> Option<usize> {
        if k >= self.count() {
            return (k == self.count()).then_some(self.text.len());
        }
        // The last kept count that is not above `k`: its eight words hold the cluster.
        let g = self.before.partition_point(|&n| n <= k) - 1;
        let mut left = k - self.before[g];
        for (w, &x) in self.bits.iter().enumerate().skip(STEP * g) {
            let n = x.count_ones() as usize;
            if left < n {
                return Some(64 * w + x.select(left as u32).unwrap() as usize);
            }
            left -= n;
        }
        unreachable!("the kept counts are the counts of the bitmap")
    }

    /// Cluster `k`.
    pub fn get(&self, k: usize) -> Option<&'a str> {
        let from = self.offset(k).filter(|&i| i < self.text.len())?;
        Some(&self.text[from..self.ceil(from + 1)])
    }

    /// The clusters `range`, as much of it as the text has.
    pub fn slice(&self, range: Range<usize>) -> &'a str {
        let end = self.offset(range.end).unwrap_or(self.text.len());
        &self.text[self.offset(range.start).unwrap_or(end).min(end)..end]
    }

    /// The first `n` clusters, or the text where it has no more.
    pub fn truncate(&self, n: usize) -> &'a str {
        self.slice(0..n)
    }

    /// The bytes where clusters start, in order.
    pub fn offsets(&self) -> impl Iterator<Item = usize> + '_ {
        self.bits.iter().enumerate().flat_map(|(w, &x)| {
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

    /// The clusters, in order.
    pub fn iter(&self) -> impl Iterator<Item = &'a str> + '_ {
        let text = self.text;
        let mut starts = self.offsets().chain([text.len()]);
        let mut from = starts.next().unwrap();
        starts.map(move |to| {
            let s = &text[from..to];
            from = to;
            s
        })
    }
}
