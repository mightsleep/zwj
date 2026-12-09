//! The clusters of a text, behind a type that has seen the CPU: the passes
//! are `unsafe` for the features they are compiled with, and this is where
//! that ends.

use crate::classify::{Cache, Stats, Tables};
use crate::pipeline::{bufs, leveled, pass2_tables, words, Pass2};
use crate::scout::{plain, Plain};
use crate::pieces::Pieces;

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
        Pieces::from_bits(text, b.bounds)
    }
}

/// A text and where its clusters start.
pub type Clusters<'a> = Pieces<'a>;
