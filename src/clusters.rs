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
#[cfg(target_arch = "x86_64")]
use crate::pipeline::{AFTER, BEFORE, Bufs, direct_on};
use crate::pieces::{FEW, Pieces};
use crate::ucd::{GCBS, INCBS, START, Sym, brk, intern, step};
use core::ops::Range;
#[cfg(target_arch = "x86_64")]
use std::sync::Mutex;
use hakmem::isa::Isa;
use hakmem::{Lanes, Words};

/// A short text the kernel's filter stops goes by the table where it has fewer bytes than this: what the
/// kernel makes for a pass costs more than the table's walk of so few.

const TABLE: usize = 32;

/// And where it has code points of four bytes and no more of them than this, whatever its length: a chunk
/// with one goes the kernel's slow way, which costs more than the table's walk of a text that has few.
const FOURS: usize = 6;

/// And those where the filter stops this many code points at most, a mark or two in a line of text: the
/// table goes from the first of them, and the kernel would make its tables ready for a chunk.
const STOPS: usize = 2;

/// What finds the clusters of a text: the tables, made once, and the way this machine goes by them.
///
/// The clusters of a part of a text need no pass over what is before it. What the rules remember, they
/// remember through runs of marks, joiners and regional indicators: after any other code point they are
/// where they would be at the start of a text. [`clusters_in`](Self::clusters_in) walks back to such a code
/// point and starts there.
///
/// ```
/// let segmenter = zwj::Segmenter::new();
/// let text = "one e\u{301}🇨🇿 two";
/// let (start, clusters) = segmenter.clusters_in(text, 5..7);
/// assert_eq!((start, clusters.text()), (4, "e\u{301}"));
/// ```
pub struct Segmenter {
    t: Tables,
    #[cfg(target_arch = "x86_64")]
    k: Option<crate::kernel::Tables>,
    /// Per class id: the state after a code point of the class is one,
    /// whatever the state before it.
    resets: Vec<bool>,
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    copy_below: usize,
    /// Texts of this many bytes and fewer go the short way.
    short: usize,
    /// Of those, the ones the kernel's filter stops go by the table where they have fewer bytes than this.
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    table: usize,
    /// The rules as a table, for a machine the kernel cannot run on.
    machine: Machine,
    /// Whether the kernel can run here.
    wide: bool,
    /// Whether the way without the kernel asks the kernel's filter: with NEON and with AVX2 it does.
    filter: bool,
    /// What the way without the kernel tells calm code points by, made when it is first gone.
    soft: std::sync::OnceLock<Soft>,
    /// What a pass works in, kept from one text to the next. A lock that
    /// is never waited for: a call that finds it taken works in its own.
    #[cfg(target_arch = "x86_64")]
    kept: Mutex<Bufs>,
}

/// The most bytes of work arrays kept between calls; a text that needed
/// more has them freed after it.
#[cfg(target_arch = "x86_64")]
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

/// The classes that forget and the rule machine, built in one pass over the reachable states.
fn machine_and_resets(names: &[String]) -> (Vec<bool>, Machine) {
    let (syms, states) = reach(names);
    assert!(states.len() <= 128);
    let resets = syms.iter().map(|&x| states.iter().all(|&s| step(s, x) == step(START, x))).collect();
    let at = |s| states.iter().position(|&x| x == s).unwrap() as u8;
    let next = states.iter().flat_map(|&s| syms.iter().map(move |&x| (s, x))).map(|(s, x)| at(step(s, x)) | (brk(s, x) as u8) << 7).collect();
    (resets, Machine { classes: syms.len(), next })
}

/// The machine of the rules as a table: for a state and a class, the state
/// after a code point of the class, and in the top bit whether a cluster
/// starts at it. The way of a machine the kernel cannot run on, and the
/// same answers: both are made from the one set of rules.
struct Machine {
    classes: usize,
    next: Vec<u8>,
}

/// How many bytes at the start of `bytes` are ASCII with no CR among them, as far as whole blocks of 64 tell:
/// the end of a text shorter than a block is not looked at. Every such byte starts a cluster where the byte
/// before the first is no CR: a letter does, and a control does but for the LF of a CR LF.
#[cfg(not(target_arch = "aarch64"))]
#[inline(always)]
fn ascii<I: Isa>(cpu: I, bytes: &[u8]) -> usize {
    let cr = I::U8x64::splat(cpu, b'\r');
    let mut n = 0;
    for chunk in bytes.chunks_exact(64) {
        let v = I::U8x64::load(cpu, chunk);
        let other = v.or(v.cmp_eq(cr)).to_bitmask();
        if other != 0 { return n + other.trailing_zeros() as usize; }
        n += 64;
    }
    n
}

/// [`ascii`] by the vectors of this machine. Out of line: the loop of words is not to pay for a call it makes
/// once a run.
#[cfg(not(target_arch = "aarch64"))]
#[inline(never)]
fn ascii_run(bytes: &[u8]) -> usize {
    hakmem::dispatch!(|cpu| ascii(cpu, bytes))
}

/// The same by NEON, which has no bit a byte to give and is not asked for one: the four vectors of a
/// block are brought together and asked once whether any byte of them is other, and where is asked
/// only of the block that ends the run. A vector's bytes narrowed to four bits each are a word, and
/// the first that is set is the byte.
#[cfg(target_arch = "aarch64")]
#[inline(never)]
fn ascii_run(bytes: &[u8]) -> usize {
    use core::arch::aarch64::*;
    let mut n = 0;
    for chunk in bytes.chunks_exact(64) {
        // SAFETY: NEON is of every aarch64 this is compiled for, and the chunk is 64 bytes.
        unsafe {
            let other = |k: usize| {
                let v = vld1q_u8(chunk.as_ptr().add(16 * k));
                vorrq_u8(v, vceqq_u8(v, vdupq_n_u8(b'\r')))
            };
            let o = [other(0), other(1), other(2), other(3)];
            if vmaxvq_u8(vorrq_u8(vorrq_u8(o[0], o[1]), vorrq_u8(o[2], o[3]))) >= 0x80 {
                for (k, v) in o.into_iter().enumerate() {
                    let top = vreinterpretq_u16_u8(vcltzq_s8(vreinterpretq_s8_u8(v)));
                    let nibbles = vget_lane_u64::<0>(vreinterpret_u64_u8(vshrn_n_u16::<4>(top)));
                    if nibbles != 0 { return n + 16 * k + nibbles.trailing_zeros() as usize / 4; }
                }
            }
        }
        n += 64;
    }
    n
}

/// Whether the bytes are ASCII with no CR among them: every such byte starts a cluster. Eight bytes a step,
/// as a word: a byte with its top bit, or a CR, which is a zero byte of the word xored with CRs. The last
/// word is the last eight bytes, over those already seen; fewer than eight are asked one by one. A text
/// that is not such is mostly told by its first word.
#[inline]
fn plain(bytes: &[u8]) -> bool {
    const LOW: u64 = 0x0101_0101_0101_0101;
    let bad = |at: usize| {
        let w = u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap());
        let cr = w ^ 0x0D * LOW;
        (w | cr.wrapping_sub(LOW) & !cr) & 0x80 * LOW != 0
    };
    if bytes.len() < 8 { return bytes.iter().all(|&b| b < 0x80 && b != b'\r'); }
    for at in (0..bytes.len() - 8).step_by(8) { if bad(at) { return false; } }
    !bad(bytes.len() - 8)
}

/// Whether the kernel can run here: it is written for AVX-512 with VBMI and BITALG, and BMI2.
#[cfg(target_arch = "x86_64")]
fn wide() -> bool {
    is_x86_feature_detected!("avx512f")
        && is_x86_feature_detected!("avx512bw")
        && is_x86_feature_detected!("avx512vbmi")
        && is_x86_feature_detected!("avx512bitalg")
        && is_x86_feature_detected!("bmi2")
}

#[cfg(not(target_arch = "x86_64"))]
fn wide() -> bool {
    false
}

/// Whether the kernel's filter can be asked on the way without the kernel: with NEON, which every aarch64
/// has, and with AVX2.
fn filter() -> bool {
    #[cfg(target_arch = "x86_64")]
    return is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    cfg!(target_arch = "aarch64")
}

impl Segmenter {
    /// A segmenter for the machine it is made on. With AVX-512 (VBMI and BITALG) and BMI2 the kernel passes
    /// the text; without them the rules go as a table, eight bytes a step where the text lets them. The
    /// answers are the same. Its tables take a fraction of a millisecond to make: make one and keep it, or ask
    /// [`clusters`](fn@crate::clusters), which keeps one for all.
    pub fn new() -> Segmenter {
        Segmenter::with(crate::classify::load())
    }

    /// From a table of classes that is not the library's own: for the tests, which make theirs from the files
    /// of the UCD.
    #[doc(hidden)]
    pub fn with(t: Tables) -> Segmenter {
        let (resets, machine) = machine_and_resets(&t.names);
        let wide = wide();
        Segmenter {
            #[cfg(target_arch = "x86_64")]
            k: wide.then(|| crate::kernel::Tables::from_classes(&t)),
            #[cfg(target_arch = "x86_64")]
            kept: Mutex::new(Bufs::default()),
            t,
            resets,
            copy_below: 1 << 14,
            short: FEW,
            table: TABLE,
            machine,
            wide,
            filter: filter(),
            soft: std::sync::OnceLock::new(),
        }
    }

    /// The same segmenter going by the table alone, without the kernel and without its filter, whatever the
    /// machine has: for the tests and the benches.
    #[doc(hidden)]
    pub fn portable(self) -> Segmenter {
        Segmenter { wide: false, filter: false, ..self }
    }

    /// The same segmenter with the filter asked on the way without the kernel, where the machine can: what
    /// [`portable`](Self::portable) took away, for the tests and the benches of a machine with the kernel,
    /// which are to see the way of a machine without it.
    #[doc(hidden)]
    pub fn filtered(self) -> Segmenter {
        Segmenter { filter: filter(), ..self }
    }

    /// Whether the kernel passes the text here.
    #[doc(hidden)]
    pub fn kernel(&self) -> bool {
        self.wide
    }

    /// What the way without the kernel knows of a code point from its bytes: whether it is soft, and what
    /// kind. A soft code point is calm, or it is a mark that sticks, or a consonant that a linker joins. Calm:
    /// after a calm code point a cluster starts at any calm one and the machine forgets what was before;
    /// worked out from the table, the classes that forget less the smaller class of every two that join.
    fn soft(&self) -> Soft {
        let (m, n) = (&self.machine, self.machine.classes);
        let (syms, states) = reach(&self.t.names);
        let after = |c: usize| usize::from(m.next[c] & 0x7F);
        let mut size = vec![0usize; n];
        for &r in &self.t.block_row { for &c in &self.t.rows[r as usize] { size[c as usize] += 1; } }
        let mut calm: Vec<bool> = self.resets.clone();
        loop {
            let pair = (0..n).flat_map(|a| (0..n).map(move |b| (a, b))).find(|&(a, b)| calm[a] && calm[b] && m.next[after(a) * n + b] >> 7 == 0);
            let Some((a, b)) = pair else { break };
            calm[if size[a] < size[b] { a } else { b }] = false;
        }
        let kind: Vec<u8> = syms.iter().enumerate().map(|(c, x)| {
            let stick = matches!(x.gcb, "Extend" | "SpacingMark");
            if !(calm[c] || stick) { return 0; }
            OK | if stick { STICK } else { 0 } | if stick && x.incb == "Linker" { LNK } else { 0 } | if stick && x.incb == "Extend" { IEXT } else { 0 } | if calm[c] && x.incb == "Consonant" { CONS } else { 0 }
        }).collect();
        // The machine is asked whether the sum is right: after a soft class, whatever came before it, a cluster
        // must start at a soft class where the sum says one does, at a mark never and at any other always, at a
        // consonant as the linker reaches. A class the sum is wrong after is not soft. A control is such: a mark
        // after it starts a cluster.
        let mut kind = kind;
        // The filter on this way stands on it: a pictograph it lets through starts a cluster after
        // anything soft.
        assert_eq!(kind[self.class('\u{200D}')], 0, "a ZWJ is not soft");
        let brk = |s: usize, b: usize| m.next[s * n + b] >> 7 == 1;
        let to = |s: usize, b: usize| usize::from(m.next[s * n + b] & 0x7F);
        let cons = (0..n).find(|&c| kind[c] & CONS != 0);
        loop {
            let right = |a: usize, b: usize| (0..states.len()).all(|s| {
                let r = to(s, a);
                let said = if kind[b] & STICK != 0 { false } else if kind[b] & CONS != 0 { cons.is_some_and(|c| brk(r, c)) } else { true };
                brk(r, b) == said
            });
            let wrong = (0..n).find(|&a| kind[a] != 0 && (0..n).any(|b| kind[b] != 0 && !right(a, b)));
            let Some(a) = wrong else { break };
            kind[a] = 0;
        }
        let of = |c: usize| kind[self.class(char::from_u32(c as u32).unwrap_or('\u{FFFD}'))];
        let mut s = Soft { kind: kind.clone(), armed: Vec::new(), magic: Box::new([0; 256]), table: Box::new([0; 1 << MB]) };
        // Black magic, as for a rook: the bits of a code point that its kind can hang on, the lead and the low six
        // of the two bytes after it, are kept and the rest made ones; one multiplication by a number of the lead
        // and a shift bring them to an index, and one read gives the kind.
        // Fast path: fill the 64 KiB table directly from `MAGIC` and the deduplicated 64-cp rows without
        // materializing a million `(key, kind)` pairs. Falls back to `search` only if UCD tables moved.
        let fill_with_magic = || -> Option<Box<[u8; 1 << MB]>> {
            let row_kind: Vec<[u8; 64]> = self.t.rows.iter().map(|r| core::array::from_fn(|i| kind[r[i] as usize])).collect();
            let row_uniform: Vec<Option<u8>> = row_kind.iter().map(|r| r.iter().all(|&x| x == r[0]).then_some(r[0])).collect();
            let mut table = vec![EMPTY; 1 << MB];
            let put = |table: &mut [u8], i: usize, k: u8| -> bool {
                let slot = &mut table[i];
                if *slot != EMPTY && *slot != k { return false; }
                *slot = k;
                true
            };
            for l in 0..256usize {
                let m = MAGIC[l];
                let base_l = l as u64 | !MASK;
                match l {
                    0..0xC0 => {
                        let k = if l < 0x80 { of(l) } else { OK };
                        if m == 0 {
                            if !put(&mut table, 0, k) { return None; }
                        } else if m == 1 {
                            if !put(&mut table, (!MASK >> (64 - MB)) as usize, k) { return None; }
                        } else {
                            for c1 in 0..64u64 {
                                for c2 in 0..64u64 {
                                    let idx = ((base_l | c1 << 8 | c2 << 16).wrapping_mul(m) >> (64 - MB)) as usize;
                                    if !put(&mut table, idx, k) { return None; }
                                }
                            }
                        }
                    }
                    0xC2..0xE0 => {
                        let r = self.t.block_row[l & 0x1F] as usize;
                        if m == 0 {
                            if let Some(k) = row_uniform[r] {
                                if !put(&mut table, 0, k) { return None; }
                            } else {
                                for &k in &row_kind[r] { if !put(&mut table, 0, k) { return None; } }
                            }
                        } else if m & 0x0000_FFFF_FFFF_FFFF == 0 {
                            for c1 in 0..64usize {
                                let idx = ((base_l | (c1 as u64) << 8).wrapping_mul(m) >> (64 - MB)) as usize;
                                if !put(&mut table, idx, row_kind[r][c1]) { return None; }
                            }
                        } else {
                            for c1 in 0..64usize {
                                let k = row_kind[r][c1];
                                let base = base_l | (c1 as u64) << 8;
                                for c2 in 0..64u64 {
                                    let idx = ((base | c2 << 16).wrapping_mul(m) >> (64 - MB)) as usize;
                                    if !put(&mut table, idx, k) { return None; }
                                }
                            }
                        }
                    }
                    0xE0..0xF0 => {
                        for c1 in 0..64usize {
                            let blk = ((l & 0xF) << 6) | c1;
                            if blk < 0x20 || (0x360..0x380).contains(&blk) { continue; }
                            let r = self.t.block_row[blk] as usize;
                            if m == 0 {
                                if let Some(k) = row_uniform[r] {
                                    if !put(&mut table, 0, k) { return None; }
                                } else {
                                    for &k in &row_kind[r] { if !put(&mut table, 0, k) { return None; } }
                                }
                            } else {
                                let base = base_l | (c1 as u64) << 8;
                                let rk = &row_kind[r];
                                for c2 in 0..64usize {
                                    let idx = ((base | (c2 as u64) << 16).wrapping_mul(m) >> (64 - MB)) as usize;
                                    if !put(&mut table, idx, rk[c2]) { return None; }
                                }
                            }
                        }
                    }
                    0xF0..0xF5 => {
                        for c1 in 0..64usize {
                            for c2 in 0..64usize {
                                let blk = ((l & 7) << 12) | (c1 << 6) | c2;
                                if !(0x400..0x4400).contains(&blk) { continue; }
                                let k = row_uniform[self.t.block_row[blk] as usize].unwrap_or(0);
                                let idx = if m == 0 { 0 } else { ((base_l | (c1 as u64) << 8 | (c2 as u64) << 16).wrapping_mul(m) >> (64 - MB)) as usize };
                                if !put(&mut table, idx, k) { return None; }
                            }
                        }
                    }
                    _ => {}
                }
            }
            for k in &mut table { if *k == EMPTY { *k = 0; } }
            Some(table.into_boxed_slice().try_into().unwrap())
        };
        let (magic, table) = match fill_with_magic() {
            Some(table) => (Box::new(MAGIC), table),
            None => {
                let keys = |l: usize| -> Vec<(u64, u8)> {
                    let mut v = Vec::with_capacity(4096);
                    for c1 in 0..64usize {
                        for c2 in 0..64usize {
                            let k = match l {
                                0..0x80 => of(l),
                                0x80..0xC0 => OK,
                                0xC0 | 0xC1 => ANY,
                                0xC2..0xE0 => of((l & 0x1F) << 6 | c1),
                                0xE0..0xF0 => { let cp = (l & 0xF) << 12 | c1 << 6 | c2; if cp < 0x800 || (0xD800..0xE000).contains(&cp) { ANY } else { of(cp) } }
                                0xF0..0xF5 => {
                                    let cp = (l & 7) << 18 | c1 << 12 | c2 << 6;
                                    if !(0x10000..0x110000).contains(&cp) { ANY } else if (1..64).all(|c3| of(cp | c3) == of(cp)) { of(cp) } else { 0 }
                                }
                                _ => ANY,
                            };
                            if k != ANY { v.push((l as u64 | (c1 as u64) << 8 | (c2 as u64) << 16 | !MASK, k)); }
                        }
                    }
                    v
                };
                let leads: Vec<Vec<(u64, u8)>> = (0..256).map(keys).collect();
                let magic = search(&leads);
                if std::env::var_os("ZWJ_MAGIC").is_some() { eprintln!("const MAGIC: [u64; 256] = {magic:#x?};"); }
                let table = place(&leads, &magic).unwrap();
                (magic, table)
            }
        };
        s.magic = magic;
        s.table = table;
        // The states a linker has left the machine in: where no cluster starts at a consonant.
        let cons = syms.iter().position(|x| x.incb == "Consonant" && x.gcb == "Other" && !x.pict);
        s.armed = (0..states.len()).map(|st| cons.is_some_and(|c| m.next[st * n + c] >> 7 == 0)).collect();
        s
    }

    /// The state of the machine at byte `to`, after a run of soft code points that began at `from` in
    /// `entry`: from the last code point of the run that forgets, or from its start.
    fn settle(&self, text: &str, from: usize, entry: usize, to: usize) -> usize {
        let (m, n) = (&self.machine, self.machine.classes);
        let back = text[from..to].char_indices().rev().find(|&(_, ch)| self.resets[self.class(ch)]).map_or(from, |(at, _)| from + at);
        text[back..to].chars().fold(entry, |state, ch| usize::from(m.next[state * n + self.class(ch)] & 0x7F))
    }

    /// A bit at every byte of `text` where a cluster starts. A code point a step by the machine; but a
    /// run of soft code points is told eight bytes a step, by the kernel's own sum: a cluster starts at
    /// every code point that is no mark, and at no consonant that a linker reaches through marks, which
    /// one addition says. No code point is made of the bytes and there is no branch on one.
    fn walked(&self, text: &str) -> Vec<u64> {
        let mut bits = vec![0u64; text.len().div_ceil(64) + 1];
        self.walk(text, &mut bits);
        bits.truncate(text.len().div_ceil(64));
        bits
    }

    /// [`walked`](Self::walked) into `bits`, which are zeros and a word more than the text has.
    fn walk(&self, text: &str, bits: &mut [u64]) {
        self.walk_from(text, bits, 0, 0)
    }

    /// The walk, the filter not asked before the byte `ask`: whoever asked it of the bytes before was
    /// stopped there, and that counts as the first stop. And from the byte `start`, a code point's first,
    /// as if the text began there: the bits before it are the caller's, and so is its own.
    fn walk_from(&self, text: &str, bits: &mut [u64], start: usize, ask: usize) {
        use crate::filter::STEP;
        const LOW: u64 = 0x0101_0101_0101_0101;
        // A bit of every byte brought together, as the squares of a file are by a multiplication.
        let gather = |x: u64| (x & LOW).wrapping_mul(0x0102_0408_1020_4080) >> 56;
        let c = self.soft.get_or_init(|| self.soft());
        let (bytes, m) = (text.as_bytes(), &self.machine);
        // The word of the bitmap being written, kept out of the array until it is full.
        let (mut acc, mut at) = (0u64, 0usize);
        macro_rules! mark {
            ($i:expr, $m:expr) => { mark!($i, $m, 8) };
            ($i:expr, $m:expr, $n:expr) => {{
                let (w, b, m): (usize, usize, u64) = ($i / 64, $i % 64, $m);
                if w != at { bits[at] |= acc; acc = 0; at = w; }
                acc |= m << b;
                if b > 64 - $n { bits[w + 1] |= m.checked_shr(64 - b as u32).unwrap_or(0); }
            }};
        }
        let (mut state, mut i) = (0, start);
        let (mut rest, mut short) = (0usize, 0usize);
        // The filter is not asked every step of a text it stops: after a stop not for some bytes, twice as
        // many after every stop that follows one soon, and none after a step let through. `ask` is the
        // byte it is next asked at, which no text has where there is no filter: one compare a step is
        // all a text of marks pays.
        let (mut ask, mut waits) = (if self.filter { ask } else { usize::MAX }, usize::from(ask > 0));
        while i < bytes.len() {
            let ch = text[i..].chars().next().unwrap();
            let class = self.class(ch);
            let to = m.next[state * m.classes + class];
            mark!(i, u64::from(to >> 7));
            state = usize::from(to & 0x7F);
            i += ch.len_utf8();
            // A text whose runs are short is not asked for one at every code point: the machine alone for twice
            // as many code points after every short run, and for none after a long one.
            if rest > 0 { rest -= 1; continue; }
            if c.kind[class] == 0 { continue; }
            let (from, entry) = (i, state);
            let mut armed = u64::from(c.armed[state]);
            while i + 16 <= bytes.len() {
                let b = &bytes[i..i + 16];
                let w = u64::from_le_bytes(bytes[i..i + 8].try_into().unwrap());
                // No top bit, none under 0x20, none 0x7F: the tests of bytes in a word, as on a chessboard.
                let under = w.wrapping_sub(0x20 * LOW) & !w;
                let del = (w ^ 0x7F * LOW).wrapping_sub(LOW) & !(w ^ 0x7F * LOW);
                if (w | under | del) & 0x80 * LOW == 0 {
                    // Sixteen bytes a step where the next eight are such too: the tests of two words and one
                    // write to the bitmap.
                    let v = u64::from_le_bytes(bytes[i + 8..i + 16].try_into().unwrap());
                    let more = v | v.wrapping_sub(0x20 * LOW) & !v | (v ^ 0x7F * LOW).wrapping_sub(LOW) & !(v ^ 0x7F * LOW);
                    if more & 0x80 * LOW == 0 {
                        // Sixteen such bytes say more may follow: 64 a step by whatever vectors the machine
                        // has, up to the byte that is not ASCII, so that no run is asked about twice. A
                        // control ends the run there, as a mark after one starts a cluster and the words
                        // would not know: the machine goes on from it.
                        let wide = ascii_run(&bytes[i..]);
                        if wide > 0 {
                            for k in (0..wide).step_by(64) { mark!(i + k, !0 >> (64 - (wide - k).min(64)), 64); }
                            i += wide;
                            armed = 0;
                            if bytes[i - 1] < 0x20 || bytes[i - 1] == 0x7F { break; }
                            continue;
                        }
                        mark!(i, 0xFFFF, 16);
                        armed = 0;
                        i += 16;
                        continue;
                    }
                    mark!(i, 0xFF);
                    armed = 0;
                    i += 8;
                    continue;
                }
                // The kernel's filter, a step of its own at a time: where none of the bytes is of a code point
                // the rules look at, a cluster starts at every code point. But for the first, which what is
                // before may reach: a linker, which the sum has. A ZWJ would reach a pictograph, and it is
                // not soft: the run ends at one, and none is before the step.
                if i >= ask {
                    if armed != 0 {
                        ask = i + 64;
                    } else if i + STEP + 2 > bytes.len() {
                        ask = usize::MAX;
                    } else {
                        bits[at] |= acc;
                        acc = 0;
                        // SAFETY: a code point is before `i` (`i >= 1`), `bits` has a spare word, and
                        // `filter` is set where the machine has what the filter is compiled for.
                        let end = unsafe { crate::filter::run(bytes, i, bits) };
                        if end > i {
                            i = end;
                            at = i / 64;
                            if i + STEP + 2 > bytes.len() {
                                ask = usize::MAX;
                            } else {
                                waits = 1;
                                ask = i + 16;
                            }
                            // What the filter let through may end in a code point that is not soft, a control: a
                            // mark after it would stick here. The machine goes on from it.
                            let last = text[text.floor_char_boundary(i - 1)..].chars().next().unwrap();
                            if c.kind[self.class(last)] == 0 { break; }
                            continue;
                        }
                        waits = (2 * waits + 1).min(255);
                        ask = i + 16 * waits;
                    }
                }
                let kind = |k: usize| {
                    // From the text and not from a copy of it: a word read across two writes of a copy waits for both.
                    let x = u64::from_le_bytes(b[k..k + 8].try_into().unwrap());
                    u64::from(c.table[((x | !MASK).wrapping_mul(c.magic[x as u8 as usize]) >> (64 - MB)) as usize]) << (8 * k)
                };
                let kinds = kind(0) | kind(1) | kind(2) | kind(3) | kind(4) | kind(5) | kind(6) | kind(7);
                // The bytes that stop the run, and as A/B bitboards take a ray up to its first blocker, the bytes
                // below the first of them: no byte changes what is below it, so they are taken and the machine
                // goes on from the blocker, which is a lead, as a continuation is soft.
                let stop = !kinds & LOW;
                let below = (stop & stop.wrapping_neg()).wrapping_sub(1);
                // The kernel's sum with the bytes left where they are: a byte that lets a linker through is all
                // ones, so one more runs through the whole of it and into the next byte. What a vector keeps
                // apart a word carries across, and one multiplication at the end brings the answer together.
                let first = !(w >> 7 & !(w >> 6)) & LOW;
                let lnk = kinds >> 2 & LOW;
                let pass = (!first | kinds >> 2 | kinds >> 3) & LOW;
                let (sum, d1) = lnk.overflowing_add(pass * 0xFF);
                let (sum, d2) = sum.overflowing_add(armed);
                armed = u64::from(d1 | d2);
                let starts = gather(first & !(kinds >> 1) & !(sum & !pass & kinds >> 4));
                if stop != 0 {
                    mark!(i, starts & gather(below));
                    i += stop.trailing_zeros() as usize / 8;
                    break;
                }
                mark!(i, starts);
                i += 8;
            }
            // A word ends where it ends: on to the start of a code point.
            while i < bytes.len() && bytes[i] & 0xC0 == 0x80 { i += 1; }
            short = if i - from < 16 { (2 * short + 1).min(255) } else { 0 };
            rest = short;
            if i > from { state = self.settle(text, from, entry, i); }
        }
        bits[at] |= acc;
    }

    /// Texts of fewer bytes than this are passed from a copy: where a text
    /// lies its ends are passed apart from its middle, and under some
    /// 16 KiB, the default, the copy costs less.
    #[doc(hidden)]
    pub fn copy_below(self, bytes: usize) -> Segmenter {
        Segmenter { copy_below: bytes, ..self }
    }

    /// Texts of fewer bytes than this go the short way, and none where it is zero: for the tests, which ask
    /// the long way about short texts too.
    #[doc(hidden)]
    pub fn short_below(self, bytes: usize) -> Segmenter {
        Segmenter { short: bytes.min(FEW + 1).saturating_sub(1), ..self }
    }

    /// With the arrays the passes work in, kept or new.
    #[cfg(target_arch = "x86_64")]
    fn work<R>(&self, f: impl FnOnce(&mut Bufs) -> R) -> R {
        let Ok(mut kept) = self.kept.try_lock() else { return f(&mut Bufs::default()) };
        let r = f(&mut kept);
        if kept.held() > KEEP {
            *kept = Bufs::default();
        }
        r
    }

    /// The clusters of a text. The pass reads the text where it lies, but
    /// for its two ends, which it reads from a copy with room around them.
    pub fn clusters<'a>(&self, text: &'a str) -> Clusters<'a> {
        if text.len() <= self.short {
            Pieces::few(text, self.few(text))
        } else {
            let (bits, len) = self.bits(text);
            Pieces::from_bits_len(text, bits, len)
        }
    }

    /// The bitmap of a short text, with nothing asked of the allocator and no lock taken: most texts a
    /// program is handed are short. One that is ASCII is told by a look. Another is asked of the kernel's
    /// filter where it lies. What the filter stops goes by the table where it has few bytes or few code
    /// points of four, and through the kernel from a copy on the stack otherwise. Without the kernel the filter is asked where
    /// there is NEON, and what it stops, or all, goes by the table, which is told where the filter stopped;
    /// a text with a lead of four bytes among its first sixteen is not asked at all.
    fn few(&self, text: &str) -> [u64; FEW / 64] {
        let (bytes, mut bits) = (text.as_bytes(), [0u64; FEW / 64]);
        if plain(bytes) {
            for (w, word) in bits.iter_mut().enumerate().take(bytes.len().div_ceil(64)) { *word = !0 >> (64 - (bytes.len() - 64 * w).min(64)); }
            return bits;
        }
        #[cfg(target_arch = "x86_64")]
        if self.wide {
            // SAFETY: `with` saw the features the kernel is compiled for, which is what `wide` says.
            let chunks = bytes.len().div_ceil(64);
            // The filter alone, where it lets the text through: no copy and nothing made for a pass.
            // SAFETY, here and below: `with` saw the features the kernel is compiled for, which is what
            // `wide` says.
            let k = self.k.as_ref().unwrap();
            if let Some((fours, stop, stops)) = unsafe { crate::kernel::calm(k, bytes, STOPS, &mut bits) } {
                // Or where it has a few code points of four bytes, an emoji or a flag or two in a line of
                // text: those send a chunk the kernel's slow way, and the table has little to do.
                if bytes.len() < self.table || self.table > 0 && ((1..=FOURS).contains(&fours) || stops <= STOPS) {
                    // A stop among the first bytes leaves nothing to skip: the table from the start, as ever.
                    if stop < 16 { return self.few_walked(text); }
                    return self.few_stopped(text, bits, stop, stop + 1);
                }
                let mut buf = [0u8; BEFORE + FEW + AFTER];
                buf[BEFORE..BEFORE + bytes.len()].copy_from_slice(bytes);
                unsafe { crate::kernel::kernel(k, &buf, BEFORE, chunks, &mut bits) };
            }
            // The last chunk was read to its end, past the text.
            if bytes.len() % 64 != 0 { bits[chunks - 1] &= (1 << (bytes.len() % 64)) - 1; }
            return bits;
        }
        // Without the kernel its filter is still to be asked, sixteen or thirty-two bytes a step.
        #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
        if self.filter {
            // A lead of four bytes among the first sixteen is mostly an emoji, which the filter stops: a
            // look that costs less than the filter's tables do.
            if bytes.len() >= 16 && bytes[..16].iter().fold(0, |m, &b| m.max(b)) >= 0xF0 { return self.few_from(text, 0, 16); }
            #[allow(unused_unsafe)]
            match unsafe { crate::filter::calm(bytes, &mut bits) } {
                Ok(()) => {
                    if bytes.len() % 64 != 0 { bits[bytes.len() / 64] &= (1 << (bytes.len() % 64)) - 1; }
                    return bits;
                }
                // The table is told where the filter stopped, and does not ask it of those bytes again.
                #[cfg(target_arch = "x86_64")]
                Err(at) if at >= 32 => return self.few_stopped(text, bits, at, at + crate::filter::STEP),
                Err(at) => return self.few_from(text, 0, at + crate::filter::STEP),
            }
        }
        self.few_walked(text)
    }

    /// The bitmap of a short text the filter stopped first at the byte `stop`, where `bits` are the starts
    /// of its code points up to there. All before the stop is let through: the table goes from the code
    /// point before the stop, which nothing before it reaches, as it is calm and so are all before it. Its
    /// own bit is the filter's, which knows a CR before an LF; and the filter is not asked before `ask`.
    #[cfg(target_arch = "x86_64")]
    #[inline(never)]
    fn few_stopped(&self, text: &str, mut bits: [u64; FEW / 64], stop: usize, ask: usize) -> [u64; FEW / 64] {
        let bytes = text.as_bytes();
        let from = (0..stop).rev().find(|&i| bytes[i] & 0xC0 != 0x80).unwrap_or(0);
        let walked = self.few_from(text, from, ask);
        for (w, word) in bits.iter_mut().enumerate() {
            let kept = if from / 64 > w { !0 } else if from / 64 == w { !0 >> (63 - from % 64) } else { 0 };
            *word = *word & kept | walked[w] & !kept;
        }
        bits
    }

    /// The bitmap of a short text by the table.
    fn few_walked(&self, text: &str) -> [u64; FEW / 64] {
        self.few_from(text, 0, 0)
    }

    /// The same from the byte `start`, the filter not asked before the byte `ask`.
    fn few_from(&self, text: &str, start: usize, ask: usize) -> [u64; FEW / 64] {
        let (mut room, mut bits) = ([0u64; FEW / 64 + 1], [0u64; FEW / 64]);
        self.walk_from(text, &mut room, start, ask);
        bits.copy_from_slice(&room[..FEW / 64]);
        bits
    }

    /// Short texts the kernel's filter stops go by the table where they have fewer bytes than this, and
    /// through the kernel where they have more, but for those with a few code points of four bytes; with
    /// zero none goes by the table. For the measuring of where the one overtakes the other.
    #[doc(hidden)]
    pub fn table_below(self, bytes: usize) -> Segmenter {
        Segmenter { table: bytes, ..self }
    }

    /// How many clusters a text has, where no more is asked of it: a text that is ASCII is told by a look
    /// at its bytes, and for no text is a directory made.
    pub fn count(&self, text: &str) -> usize {
        let bytes = text.as_bytes();
        let seen = if bytes.len() >= 64 { ascii_run(bytes) } else { 0 };
        // Where the blocks stopped at a byte, the rest starts with it.
        if plain(&bytes[seen..]) {
            return bytes.len();
        }
        if bytes.len() <= self.short {
            return self.few(text)[..bytes.len().div_ceil(64)].iter().map(|w| w.count_ones() as usize).sum();
        }
        self.bits(text).1
    }

    fn class(&self, c: char) -> usize {
        self.t.rows[self.t.block_row[c as usize >> 6] as usize][c as usize & 63] as usize
    }

    /// The pass over a text in `buf`, as `direct_on` wants it.
    #[cfg(target_arch = "x86_64")]
    fn pass(&self, text: &str, buf: &[u8], b: &mut Bufs) -> usize {
        assert!(self.wide);
        // SAFETY: `with` saw the features the passes are compiled for, which is what `wide` says.
        unsafe { direct_on(self.k.as_ref().unwrap(), text, buf, b) }
    }

    /// A bit at every byte of `text` where a cluster starts, from a copy of it, and how many there are.
    #[cfg(target_arch = "x86_64")]
    fn copied(&self, text: &str, b: &mut Bufs) -> (Vec<u64>, usize) {
        b.copy(text);
        let buf = core::mem::take(&mut b.buf);
        let count = self.pass(text, &buf, b);
        b.buf = buf;
        (core::mem::take(&mut b.bounds), count)
    }

    /// A bit at every byte of `text` where a cluster starts, and how many there are.
    ///
    /// The pass reads a few bytes before its text and many after. So the
    /// middle of the text is passed where it lies, from a code point the
    /// rules forget at near the start to one near the end, with the text
    /// around for the bytes the pass reads past it; and the two ends, a
    /// few hundred bytes, from copies. Each pass is right after its first
    /// code point, and the three overlap by one.
    fn bits(&self, text: &str) -> (Vec<u64>, usize) {
        #[cfg(target_arch = "x86_64")]
        if self.wide {
            return self.work(|b| self.bits_in(text, b));
        }
        let bits = self.walked(text);
        let count = bits.count_ones();
        (bits, count)
    }

    #[cfg(target_arch = "x86_64")]
    fn bits_in(&self, text: &str, b: &mut Bufs) -> (Vec<u64>, usize) {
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
        let mid_len = until - e;
        let words = len.div_ceil(64);
        let mut bits = Vec::with_capacity(words);
        // SAFETY: `with` saw the features the kernel is compiled for, `bytes[e - BEFORE..until + AFTER]`
        // has `BEFORE` bytes before and `AFTER` after `text[e..until]`, and `kernel_shifted` writes every
        // word of `bits[..words]`.
        let mut count = unsafe {
            let n = crate::kernel::kernel_shifted(
                self.k.as_ref().unwrap(),
                &bytes[e - BEFORE..until + AFTER],
                BEFORE,
                mid_len,
                e,
                &mut bits.spare_capacity_mut()[..words],
            );
            bits.set_len(words);
            n
        };
        // Up to the code point the middle starts at, the start says.
        let keep = !0u64 >> (63 - e);
        let head = self.copied(&text[..e + first.len_utf8()], b).0[0];
        count -= bits[0].count_ones() as usize;
        bits[0] = (bits[0] & !keep) | (head & keep);
        count += bits[0].count_ones() as usize;
        // After the one the end starts at, the end says; the middle said the same up to its own end.
        for (w, &x) in self.copied(&text[t..], b).0.iter().enumerate() {
            let mut x = if w == 0 { x & !1 } else { x };
            while x != 0 {
                let i = t + 64 * w + x.trailing_zeros() as usize;
                let mask = 1u64 << (i % 64);
                if bits[i / 64] & mask == 0 {
                    bits[i / 64] |= mask;
                    count += 1;
                }
                x &= x - 1;
            }
        }
        (bits, count)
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
            let (bits, _) = self.bits(&text[from..to]);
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

/// The kinds of a code point, a bit each: soft at all; a mark that sticks; a linker; a mark that a linker
/// goes on through; a consonant that a linker joins.
const OK: u8 = 1;
const STICK: u8 = 2;
const LNK: u8 = 4;
const IEXT: u8 = 8;
const CONS: u8 = 16;

/// The bits of three bytes that a kind hangs on, and the bits of the index of the table of kinds.
const MASK: u64 = 0x3F_3FFF;
const MB: u32 = 16;

/// A slot no code point has, and a code point that is no text.
const EMPTY: u8 = 0xFF;
const ANY: u8 = 0xFE;

/// The numbers of the leads, as `search` found them for the tables of now.
#[rustfmt::skip]
const MAGIC: [u64; 256] = [
    0x0000000000000001, 0x0000000000000001, 0x0000000000000001, 0x0000000000000001, 0x0000000000000001, 0x0000000000000001, 0x0000000000000001, 0x0000000000000001,
    0x0000000000000001, 0x0000000000000001, 0x0000000000000001, 0x0000000000000001, 0x0000000000000001, 0x0000000000000001, 0x0000000000000001, 0x0000000000000001,
    0x0000000000000001, 0x0000000000000001, 0x0000000000000001, 0x0000000000000001, 0x0000000000000001, 0x0000000000000001, 0x0000000000000001, 0x0000000000000001,
    0x0000000000000001, 0x0000000000000001, 0x0000000000000001, 0x0000000000000001, 0x0000000000000001, 0x0000000000000001, 0x0000000000000001, 0x0000000000000001,
    0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000,
    0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000,
    0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000,
    0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000,
    0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000,
    0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000,
    0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000,
    0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000,
    0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000,
    0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000,
    0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000,
    0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000001,
    0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000,
    0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000,
    0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000,
    0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000,
    0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000,
    0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000,
    0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000,
    0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000,
    0x0000000000000000, 0x0000000000000000, 0x4801000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000,
    0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0200000000000001, 0x1b02000000000000, 0x0000000000000000, 0x0000000000000000,
    0x0000000000000000, 0x0000000000000000, 0x4a01000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x4801000000000001, 0x2602000000000000,
    0x0e01000000000001, 0x2004000000000001, 0x0000000000000000, 0xe902000000000000, 0x1202000000000000, 0x0802000000000000, 0x0205000000000000, 0xa102000000000000,
    0x0001000400000000, 0x0001000400000000, 0x2401000400000000, 0xaa01000400000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000,
    0x0000000000000000, 0x0000000000000000, 0x0001000400000000, 0x0000000000000000, 0x0000000000000000, 0x1801000400000000, 0x0000000000000000, 0x0001000400000000,
    0x0201000400000000, 0x0000000000000000, 0x0000000000000000, 0x2a01000400000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000,
    0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000,
];

/// The table of kinds that the numbers `magic` make of the code points of every lead, if no two of another kind
/// meet in a slot.
fn place(leads: &[Vec<(u64, u8)>], magic: &[u64; 256]) -> Option<Box<[u8; 1 << MB]>> {
    let mut table = vec![EMPTY; 1 << MB];
    for (v, &m) in leads.iter().zip(magic) {
        for &(t, k) in v {
            let slot = &mut table[(t.wrapping_mul(m) >> (64 - MB)) as usize];
            if *slot != EMPTY && *slot != k { return None; }
            *slot = k;
        }
    }
    for k in &mut table { if *k == EMPTY { *k = 0; } }
    Some(table.into_boxed_slice().try_into().unwrap())
}

/// A number for every lead. For a lead of three bytes or of four the numbers are made, not looked for: 2^34
/// brings the low bits of the third byte into the index and 2^48 those of the second above them, and the lowest
/// bit of the third byte falls off the top; the bits of the index under them are then the lead's own, from its low
/// bits, so a lead takes every fourth slot of 16384 and four leads lie in one another. The top seven bits of a
/// number multiply only the low seven of the lead: they move all the code points of a lead by the same number of
/// slots, as the offset of a fancy magic does. For the other leads a number is looked for among those of two bits
/// and a move. Of the numbers that fit what the table has, the one that takes fewest new slots; the leads of three
/// bytes and of four first, the rest after, in the room they leave.
fn search(leads: &[Vec<(u64, u8)>]) -> Box<[u64; 256]> {
    let mut cands = vec![0u64];
    for k in 0..128u64 { for a in 0..57 { cands.push(1 << a | k << 57); } }
    for k in 0..128u64 { for a in 0..57 { for b in a + 1..57 { cands.push(1 << a | 1 << b | k << 57); } } }
    let made: Vec<u64> = (0..128u64).map(|k| (1u64 << 34 | 1u64 << 48).wrapping_add(k << 57)).collect();
    let mut table = vec![EMPTY; 1 << MB];
    let (mut stamp, mut scratch, mut round) = (vec![0u32; 1 << MB], vec![0u8; 1 << MB], 0u32);
    let kinds = |v: &[(u64, u8)]| { let mut k: Vec<u8> = v.iter().map(|x| x.1).collect(); k.sort(); k.dedup(); k.len() };
    let mut order: Vec<usize> = (0..256).collect();
    order.sort_by_key(|&l| std::cmp::Reverse(((0xE0..0xF5).contains(&l) && kinds(&leads[l]) > 1, kinds(&leads[l]), leads[l].len())));
    let mut magic = Box::new([0u64; 256]);
    for l in order {
        let v = &leads[l];
        let (mut best, mut fewest) = (None, usize::MAX);
        let three = (0xE0..0xF5).contains(&l) && kinds(v) > 1;
        for &m in if three { &made } else { &cands } {
            round += 1;
            let (mut new, mut ok) = (0, true);
            for &(t, k) in v {
                let i = (t.wrapping_mul(m) >> (64 - MB)) as usize;
                let cur = if stamp[i] == round { scratch[i] } else { table[i] };
                if cur == EMPTY { new += 1; } else if cur != k { ok = false; break; }
                if new >= fewest { ok = false; break; }
                stamp[i] = round;
                scratch[i] = k;
            }
            if ok { (best, fewest) = (Some(m), new); if new == 0 { break; } }
        }
        let m = best.unwrap_or_else(|| panic!("no number for the lead {l:#x} in a table of {} slots", 1 << MB));
        for &(t, k) in v { table[(t.wrapping_mul(m) >> (64 - MB)) as usize] = k; }
        magic[l] = m;
    }
    magic
}

/// The kinds by class; by bytes, a number for every lead and the table of kinds that the numbers index; and
/// the states of the machine that a linker has left.
struct Soft {
    kind: Vec<u8>,
    magic: Box<[u64; 256]>,
    table: Box<[u8; 1 << MB]>,
    armed: Vec<bool>,
}

impl Default for Segmenter {
    fn default() -> Segmenter {
        Segmenter::new()
    }
}

impl core::fmt::Debug for Segmenter {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Segmenter").field("kernel", &self.wide).finish_non_exhaustive()
    }
}

/// The clusters of a text, by a segmenter made at the first call and kept for all that follow, from any thread.
pub fn clusters(text: &str) -> Clusters<'_> {
    static SHARED: std::sync::OnceLock<Segmenter> = std::sync::OnceLock::new();
    SHARED.get_or_init(Segmenter::new).clusters(text)
}

/// A text and where its clusters start.
pub type Clusters<'a> = Pieces<'a>;

#[cfg(test)]
mod tests {
    use super::*;

    /// The numbers in the source fit the tables: else every segmenter that goes without the kernel looks for them
    /// again, a second each.
    #[test]
    fn the_magic_numbers_fit_the_tables() {
        let s = Segmenter::new().portable();
        assert!(s.soft().magic[..] == MAGIC[..], "the tables have moved under the numbers: put in MAGIC what `ZWJ_MAGIC=1` prints");
    }
}
