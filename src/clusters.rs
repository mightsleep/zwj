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
    /// What the way without the kernel tells calm code points by, made when it is first gone.
    calm: std::sync::OnceLock<Calm>,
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
        Segmenter { t, k, resets, copy_below: 1 << 14, machine, wide: false, calm: std::sync::OnceLock::new(), kept: Mutex::new(Bufs::default()) }
    }

    /// The code points that are calm, and what tells them from bytes. After a calm code point a cluster
    /// starts at any calm one, and the machine forgets what was before: so a run of them needs no machine.
    /// Worked out from the table: the classes that forget, less the smaller class of every two that join.
    fn calm(&self) -> Calm {
        let (m, n) = (&self.machine, self.machine.classes);
        let after = |c: usize| usize::from(m.next[c] & 0x7F);
        let mut size = vec![0usize; n];
        for &r in &self.t.block_row { for &c in &self.t.rows[r as usize] { size[c as usize] += 1; } }
        let mut class: Vec<bool> = self.resets.clone();
        loop {
            let pair = (0..n).flat_map(|a| (0..n).map(move |b| (a, b))).find(|&(a, b)| class[a] && class[b] && m.next[after(a) * n + b] >> 7 == 0);
            let Some((a, b)) = pair else { break };
            class[if size[a] < size[b] { a } else { b }] = false;
        }
        let mut c = Calm { points: Box::new([0; 1024]), lead: [0; 256], pairs: Box::new([0; 1024]) };
        for b in 0..1024 { for (i, &x) in self.t.rows[self.t.block_row[b] as usize].iter().enumerate() { c.points[b] |= u64::from(class[x as usize]) << i; } }
        let all = |b: usize| c.points[b] == !0;
        for b in 0..256usize {
            c.lead[b] = match b { 0..0x80 => (c.points[b >> 6] >> (b & 63) & 1) as u8, 0x80..0xC0 => 1, 0xC0..0xE0 => all(b & 0x1F) as u8, 0xE0..0xF0 => ((b & 0xF) << 6..((b & 0xF) << 6) + 64).all(all) as u8, _ => 0 };
        }
        for p in 0..65536usize {
            let (b0, b1) = (p & 0xFF, p >> 8);
            let whole = match b0 {
                0..0x80 => c.lead[b0] == 1,
                0x80..0xC0 => true,
                // Two bytes are the code point but for its top bits.
                0xC0..0xE0 => c.points[b0 & 0x1F] >> (b1 & 0x3F) & 1 == 1,
                0xE0..0xF0 => all((b0 & 0xF) << 6 | b1 & 0x3F),
                _ => false,
            };
            c.pairs[p / 64] |= u64::from(whole) << (p % 64);
        }
        c
    }

    /// A bit at every byte of `text` where a cluster starts. A code point a step by the machine; but a
    /// run of calm code points is told by its bytes, eight of them a step where all eight are calm, with
    /// no code point made of them and no branch on one.
    fn walked(&self, text: &str) -> Vec<u64> {
        const LOW: u64 = 0x0101_0101_0101_0101;
        let c = self.calm.get_or_init(|| self.calm());
        let (bytes, m) = (text.as_bytes(), &self.machine);
        let bit = |set: &[u64; 1024], i: usize| set[i / 64] >> (i % 64) & 1 == 1;
        let mut bits = vec![0u64; text.len().div_ceil(64) + 1];
        // The word of the bitmap being written, kept out of the array until it is full.
        let (mut acc, mut at) = (0u64, 0usize);
        macro_rules! mark {
            ($i:expr, $m:expr) => {{
                let (w, b, m): (usize, usize, u64) = ($i / 64, $i % 64, $m);
                if w != at { bits[at] |= acc; acc = 0; at = w; }
                acc |= m << b;
                if b > 56 { bits[w + 1] |= m.checked_shr(64 - b as u32).unwrap_or(0); }
            }};
        }
        let (mut state, mut i) = (0, 0);
        let (mut wait, mut tries) = (0usize, 0u32);
        let (mut rest, mut short) = (0usize, 0usize);
        while i < bytes.len() {
            let ch = text[i..].chars().next().unwrap();
            let to = m.next[state * m.classes + self.class(ch)];
            mark!(i, u64::from(to >> 7));
            state = usize::from(to & 0x7F);
            i += ch.len_utf8();
            // A text whose runs are short is not asked for one at every code point: the machine alone for twice
            // as many code points after every short run, and for none after a long one.
            if rest > 0 { rest -= 1; continue; }
            if ch as usize >= 0x10000 || c.points[ch as usize >> 6] >> (ch as usize & 63) & 1 == 0 { continue; }
            // The run: every code point of it starts a cluster.
            let from = i;
            while i < bytes.len() {
                if wait == 0 && i + 10 <= bytes.len() {
                    let w = u64::from_le_bytes(bytes[i..i + 8].try_into().unwrap());
                    // No top bit, none under 0x20, none 0x7F: the tests of bytes in a word, as on a chessboard.
                    let under = w.wrapping_sub(0x20 * LOW) & !w;
                    let del = (w ^ 0x7F * LOW).wrapping_sub(LOW) & !(w ^ 0x7F * LOW);
                    let mut calm = (w | under | del) & 0x80 * LOW == 0;
                    let mut starts = 0xFF;
                    if !calm {
                        // The bytes that are not continuations, a bit a byte, brought together by a
                        // multiplication as the squares of a file are.
                        starts = (!(w >> 7 & !(w >> 6)) & LOW).wrapping_mul(0x0102_0408_1020_4080) >> 56;
                        if w & w << 1 & w << 2 & 0x80 * LOW == 0 {
                            // No lead of three bytes: by the bytes one by one, the lead says it all.
                            calm = w.to_le_bytes().iter().fold(1, |ok, &x| ok & c.lead[x as usize]) == 1;
                        }
                        if !calm {
                            // By a byte and the next: a code point of two bytes, the block of one of three.
                            let two = |k: usize| if k < 7 { (w >> (8 * k)) as usize & 0xFFFF } else { (w >> 56) as usize | (bytes[i + 8] as usize) << 8 };
                            let pairs = |k: usize| c.pairs[two(k) / 64] >> (two(k) % 64);
                            calm = pairs(0) & pairs(1) & pairs(2) & pairs(3) & pairs(4) & pairs(5) & pairs(6) & pairs(7) & 1 == 1;
                        }
                    }
                    if calm {
                        mark!(i, starts);
                        i += 8;
                        tries = 0;
                        continue;
                    }
                    // A text that words are not let through in is not asked every code point: twice as long a
                    // wait after every word that was not.
                    tries = (tries + 1).min(8);
                    wait = 1usize << tries;
                }
                wait = wait.saturating_sub(1);
                // A word ends where it ends: on to the start of a code point.
                while i < bytes.len() && bytes[i] & 0xC0 == 0x80 { i += 1; }
                if i == bytes.len() { break; }
                let b0 = bytes[i] as usize;
                let (calm, len) = match b0 {
                    0..0x80 => (c.lead[b0] == 1, 1),
                    0x80..0xE0 => (bit(&c.pairs, b0 | (bytes[i + 1] as usize) << 8), 2),
                    0xE0..0xF0 => (c.points[(b0 & 0xF) << 6 | bytes[i + 1] as usize & 0x3F] >> (bytes[i + 2] & 0x3F) & 1 == 1, 3),
                    _ => (false, 4),
                };
                if !calm { break; }
                mark!(i, 1);
                i += len;
            }
            // Where the machine is after the run: where the last code point of it leaves any state.
            short = if i - from < 16 { (2 * short + 1).min(255) } else { 0 };
            rest = short;
            if i > from { state = usize::from(m.next[self.class(text[..i].chars().next_back().unwrap())] & 0x7F); }
        }
        bits[at] |= acc;
        bits.truncate(text.len().div_ceil(64));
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

/// The calm code points of the BMP, a bit each, 64 a block; the bytes that are calm whatever follows them;
/// and the pairs of a byte and the next that are calm whatever follows those.
struct Calm {
    points: Box<[u64; 1024]>,
    lead: [u8; 256],
    pairs: Box<[u64; 1024]>,
}

/// A text and where its clusters start.
pub type Clusters<'a> = Pieces<'a>;
