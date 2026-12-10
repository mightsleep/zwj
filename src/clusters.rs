//! The clusters of a text, behind a type that has seen the CPU: the passes
//! are `unsafe` for the features they are compiled with, and this is where
//! that ends.
//!
//! The clusters of a part of a text need no pass over what is before it.
//! What the rules remember, they remember through runs of Extend, ZWJ and
//! regional indicators: after any other code point the machine is in one
//! state whatever came before. [`Segmenter::clusters_in`] walks back to
//! such a code point and starts there, as at the start of a text. The same
//! lets a whole text be passed where it lies and not from a copy.

use crate::classify::Tables;
use crate::pipeline::{AFTER, BEFORE, Bufs, direct_on};
use crate::pieces::Pieces;
use crate::ucd::{GCBS, INCBS, START, Sym, brk, intern, step};
use core::ops::Range;
use std::sync::Mutex;
use hakmem::Words;

/// The tables of the kernel, built once.
pub struct Segmenter {
    t: Tables,
    k: crate::kernel::Tables,
    /// Per class id: the state after a code point of the class is one,
    /// whatever the state before it.
    resets: Vec<bool>,
    copy_below: usize,
    /// The rules as a table, for a machine the kernel cannot run on.
    machine: Machine,
    /// Whether the kernel can run here.
    wide: bool,
    /// What a pass works in, kept from one text to the next. A lock that
    /// is never waited for: a call that finds it taken works in its own.
    kept: Mutex<Bufs>,
}

/// The most bytes of work arrays kept between calls; a text that needed
/// more has them freed after it.
const KEEP: usize = 1 << 22;

/// The classes as the rules know them, and every state the machine of the rules can be in, the start first.
fn reach(names: &[String]) -> (Vec<Sym>, Vec<crate::ucd::St>) {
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
    (syms, states)
}

/// The classes that forget: worked out from the machine, over every state
/// it can be in, not written down.
pub fn resets(names: &[String]) -> Vec<bool> {
    let (syms, states) = reach(names);
    syms.iter().map(|&x| states.iter().all(|&s| step(s, x) == step(START, x))).collect()
}

/// The machine of the rules as a table: for a state and a class, the state
/// after a code point of the class, and in the top bit whether a cluster
/// starts at it. The way of a machine the kernel cannot run on, and the
/// same answers: both are made from the one set of rules.
struct Machine {
    classes: usize,
    next: Vec<u8>,
}

impl Machine {
    fn new(names: &[String]) -> Machine {
        let (syms, states) = reach(names);
        assert!(states.len() <= 128);
        let at = |s| states.iter().position(|&x| x == s).unwrap() as u8;
        let next = states.iter().flat_map(|&s| syms.iter().map(move |&x| (s, x))).map(|(s, x)| at(step(s, x)) | (brk(s, x) as u8) << 7).collect();
        Machine { classes: syms.len(), next }
    }
}

impl Segmenter {
    /// From the table of classes; `None` on a machine the kernel cannot
    /// run on: it needs AVX-512 with VBMI and BITALG, and BMI2.
    pub fn new(t: Tables) -> Option<Segmenter> {
        let have = is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512bw")
            && is_x86_feature_detected!("avx512vbmi")
            && is_x86_feature_detected!("avx512bitalg")
            && is_x86_feature_detected!("bmi2");
        have.then(|| Segmenter { wide: true, ..Segmenter::portable(t) })
    }

    /// From the table of classes, for any machine: a code point a step,
    /// by the rules as a table. The answers of [`new`](Self::new), slower.
    pub fn portable(t: Tables) -> Segmenter {
        let (k, resets, machine) = (crate::kernel::Tables::from_classes(&t), resets(&t.names), Machine::new(&t.names));
        Segmenter { t, k, resets, copy_below: 1 << 14, machine, wide: false, kept: Mutex::new(Bufs::default()) }
    }

    /// A bit at every byte of `text` where a cluster starts, a code point a step.
    fn walked(&self, text: &str) -> Vec<u64> {
        let mut bits = vec![0u64; text.len().div_ceil(64)];
        let mut state = 0;
        for (i, c) in text.char_indices() {
            let to = self.machine.next[state * self.machine.classes + self.class(c)];
            bits[i / 64] |= u64::from(to >> 7) << (i % 64);
            state = usize::from(to & 0x7F);
        }
        bits
    }

    /// Texts of fewer bytes than this are passed from a copy: where a text
    /// lies its ends are passed apart from its middle, and under some
    /// 16 KiB, the default, the copy costs less.
    pub fn copy_below(self, bytes: usize) -> Segmenter {
        Segmenter { copy_below: bytes, ..self }
    }

    /// With the arrays the passes work in, kept or new.
    fn work<R>(&self, f: impl FnOnce(&mut Bufs) -> R) -> R {
        let Ok(mut kept) = self.kept.try_lock() else { return f(&mut Bufs::default()) };
        let r = f(&mut kept);
        if kept.held() > KEEP {
            *kept = Bufs::default();
        }
        r
    }

    /// With the tables read from `ucd/tables.bin`, as the binaries read them.
    pub fn load() -> Option<Segmenter> {
        Segmenter::new(crate::classify::load())
    }

    /// The clusters of a text. The pass reads the text where it lies, but
    /// for its two ends, which it reads from a copy with room around them.
    pub fn clusters<'a>(&self, text: &'a str) -> Clusters<'a> {
        Pieces::from_bits(text, self.bits(text))
    }

    fn class(&self, c: char) -> usize {
        self.t.rows[self.t.block_row[c as usize >> 6] as usize][c as usize & 63] as usize
    }

    /// The pass over a text in `buf`, as `direct_on` wants it.
    fn pass(&self, text: &str, buf: &[u8], b: &mut Bufs) {
        // SAFETY: `new` saw the features the passes are compiled for.
        unsafe { direct_on(&self.k, text, buf, b) };
    }

    /// A bit at every byte of `text` where a cluster starts, from a copy of it.
    fn copied(&self, text: &str, b: &mut Bufs) -> Vec<u64> {
        b.copy(text);
        let buf = core::mem::take(&mut b.buf);
        self.pass(text, &buf, b);
        b.buf = buf;
        core::mem::take(&mut b.bounds)
    }

    /// A bit at every byte of `text` where a cluster starts.
    ///
    /// The pass reads a few bytes before its text and many after. So the
    /// middle of the text is passed where it lies, from a code point the
    /// rules forget at near the start to one near the end, with the text
    /// around for the bytes the pass reads past it; and the two ends, a
    /// few hundred bytes, from copies. Each pass is right after its first
    /// code point, and the three overlap by one.
    fn bits(&self, text: &str) -> Vec<u64> {
        if !self.wide {
            return self.walked(text);
        }
        self.work(|b| self.bits_in(text, b))
    }

    fn bits_in(&self, text: &str, b: &mut Bufs) -> Vec<u64> {
        let (bytes, len) = (text.as_bytes(), text.len());
        if len < self.copy_below {
            return self.copied(text, b);
        }
        // Where the middle starts: at least `BEFORE` in, and within the first word of the bitmap.
        let enter = text.char_indices().take_while(|&(i, _)| i < 64).find(|&(i, c)| i >= BEFORE && self.resets[self.class(c)]);
        // Where the end starts: the middle goes one code point on, and has `AFTER` bytes after that.
        let last = len.saturating_sub(AFTER + 4);
        let leave = text[..text.floor_char_boundary(last)].char_indices().rev().take(64).find(|&(_, c)| self.resets[self.class(c)]);
        let (Some((e, first)), Some((t, over))) = (enter, leave) else { return self.copied(text, b) };
        if t <= e + first.len_utf8() {
            return self.copied(text, b);
        }
        let until = t + over.len_utf8();
        b.fit(until - e);
        self.pass(&text[e..until], &bytes[e - BEFORE..until + AFTER], b);
        // The bitmap of the middle is the bitmap of the text, `e` bits down.
        let mut bits = core::mem::take(&mut b.bounds);
        bits.resize(len.div_ceil(64), 0);
        for w in (1..bits.len()).rev() {
            bits[w] = bits[w] << e | bits[w - 1] >> (64 - e);
        }
        // Up to the code point the middle starts at, the start says.
        let keep = !0u64 >> (63 - e);
        bits[0] = bits[0] << e & !keep | self.copied(&text[..e + first.len_utf8()], b)[0] & keep;
        // After the one the end starts at, the end says; the middle said the same up to its own end.
        for (w, &x) in self.copied(&text[t..], b).iter().enumerate() {
            let mut x = if w == 0 { x & !1 } else { x };
            while x != 0 {
                let i = t + 64 * w + x.trailing_zeros() as usize;
                bits[i / 64] |= 1 << (i % 64);
                x &= x - 1;
            }
        }
        bits
    }

    /// The start of the last code point before byte `at` whose class
    /// forgets, or 0.
    fn reset_before(&self, text: &str, at: usize) -> usize {
        text[..at].char_indices().rev().find(|&(_, c)| self.resets[self.class(c)]).map_or(0, |(i, _)| i)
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
