//! Whole grapheme segmentation, UTF-8 in, a bitmap of cluster starts over the
//! bytes out, in three passes over the text: classes in code point order by
//! the AVX-512 classifier (vpcompressb), the break formula over words of 64
//! code points (masks by vpshufbitqmb, one instruction each), and the breaks
//! deposited onto the start bytes of the code points (pdep).
use std::arch::x86_64::*;

use crate::classify::*;
use crate::deposit::deposit;
use crate::masks::{self, Classes};
use crate::rules::*;

/// Membership words: bit c set when class id c is in the mask.
pub struct Words { w: [u64; 17] }

pub fn words(t: &Tables) -> Words {
    let mut w = [0u64; 17];
    for (c, line) in t.names.iter().enumerate() {
        let f: Vec<&str> = line.split(' ').collect();
        let (g, pict, incb) = (f[0], f[1] == "1", f[2]);
        let tests = [g == "CR", g == "LF", g == "Control", g == "Extend", g == "ZWJ", g == "Regional_Indicator",
            g == "Prepend", g == "SpacingMark", g == "L", g == "V", g == "T", g == "LV", g == "LVT", pict,
            incb == "Linker", incb == "Consonant", incb == "Extend"];
        for (i, &b) in tests.iter().enumerate() { if b { w[i] |= 1 << c } }
    }
    Words { w }
}

pub fn to_masks(m: [u64; 17]) -> Masks {
    Masks { cr: m[0], lf: m[1], ctl: m[2], ext: m[3], zwj: m[4], ri: m[5], pre: m[6], sm: m[7], l: m[8], v: m[9], t: m[10], lv: m[11], lvt: m[12], pict: m[13], lnk: m[14], cons: m[15], iext: m[16] }
}

#[target_feature(enable = "avx512f,avx512bw,avx512bitalg")]
pub unsafe fn pass2(w: &Words, cps: &[u8], n: usize, brk: &mut [u64]) {
    unsafe {
        let ws: [__m512i; 17] = core::array::from_fn(|i| _mm512_set1_epi64(w.w[i] as i64));
        let mut k = Carry::default();
        for i in 0..n.div_ceil(64) {
            let valid = if n - 64 * i >= 64 { !0u64 } else { (1u64 << (n - 64 * i)) - 1 };
            let cls = _mm512_maskz_loadu_epi8(valid, cps.as_ptr().add(64 * i) as *const _);
            let m: [u64; 17] = core::array::from_fn(|j| _mm512_mask_bitshuffle_epi64_mask(valid, ws[j], cls));
            brk[i] = breaks(&to_masks(m), &mut k, i == 0);
        }
    }
}

#[derive(Default)]
pub struct Bufs { pub buf: Vec<u8>, pub cps: Vec<u8>, pub starts: Vec<u64>, pub brk: Vec<u64>, pub bounds: Vec<u64>, pub plain: Vec<u64>, pub fast: Vec<u64> }

impl Bufs {
    /// Room for a text of `len` bytes in arrays that held another: they
    /// are not cleared, a pass writes what it reads of them. But
    /// `bounds`, which a pass adds to: that one is new, and the caller's
    /// to keep.
    pub fn fit(&mut self, len: usize) {
        let chunks = len.div_ceil(64);
        // New where too short, and not grown: what was in them is not wanted,
        // and zeros asked of the allocator are pages not yet touched.
        if self.cps.len() < len + 128 { self.cps = vec![0; len + 128]; }
        if self.starts.len() < chunks { self.starts = vec![0; chunks]; }
        if self.brk.len() < len / 64 + 3 { self.brk = vec![0; len / 64 + 3]; }
        if self.plain.len() < chunks / 64 + 1 { self.plain = vec![0; chunks / 64 + 1]; }
        if self.fast.len() < chunks / 64 + 1 { self.fast = vec![0; chunks / 64 + 1]; }
        self.bounds = vec![0; chunks];
    }

    /// `fit`, and the text copied into `buf` with zeros around it.
    pub fn copy(&mut self, text: &str) {
        self.fit(text.len());
        self.buf.clear();
        self.buf.extend_from_slice(&[0u8; BEFORE]);
        self.buf.extend_from_slice(text.as_bytes());
        self.buf.extend_from_slice(&[0u8; AFTER]);
    }

    /// Bytes held.
    pub fn held(&self) -> usize {
        self.buf.capacity() + self.cps.capacity() + 8 * (self.starts.capacity() + self.brk.capacity() + self.plain.capacity() + self.fast.capacity())
    }
}

/// Bytes a pass reads before the text it is given.
pub const BEFORE: usize = 4;
/// Bytes a pass reads after the text it is given.
pub const AFTER: usize = 128;

pub fn bufs(text: &str) -> Bufs {
    let mut buf = Vec::with_capacity(BEFORE + text.len() + AFTER);
    buf.extend_from_slice(&[0u8; BEFORE]);
    buf.extend_from_slice(text.as_bytes());
    buf.extend_from_slice(&[0u8; AFTER]);
    Bufs { buf, ..work(text.len()) }
}

/// What the passes write, for a text of `len` bytes read where it lies:
/// `buf` is empty.
pub fn work(len: usize) -> Bufs {
    let chunks = len.div_ceil(64);
    let buf = Vec::new();
    Bufs { buf, cps: vec![0; len + 128], starts: vec![0; chunks], brk: vec![0; len / 64 + 3], bounds: vec![0; chunks], plain: vec![0; chunks / 64 + 1], fast: vec![0; chunks / 64 + 1] }
}

pub fn pipeline(t: &Tables, q: &Pass2, text: &str, b: &mut Bufs, st: &mut Stats) -> usize {
    let n = unsafe {
        let mut s = Compress { cps: &mut b.cps, starts: &mut b.starts, n: 0 };
        simd(t, &b.buf, text.len(), &mut s, st);
        s.n
    };
    hakmem::dispatch!(|cpu| {
        masks::breaks(cpu, &q.m, &b.cps, n, &mut b.brk, &mut 0, &mut SOT.clone());
        deposit(cpu, &b.brk, &b.starts, &mut b.bounds)
    });
    b.bounds.iter().map(|x| x.count_ones() as usize).sum()
}

/// Reference: scalar classes from the tables, the formula on scalar masks.
pub fn reference(t: &Tables, w: &Words, text: &str) -> Vec<usize> {
    let cls: Vec<(usize, u8)> = text.char_indices().map(|(i, c)| { let cp = c as usize; (i, t.rows[t.block_row[cp >> 6] as usize][cp & 63]) }).collect();
    let mut k = Carry::default();
    let mut out = Vec::new();
    for (wi, ch) in cls.chunks(64).enumerate() {
        let m: [u64; 17] = core::array::from_fn(|j| ch.iter().enumerate().fold(0, |a, (i, &(_, c))| a | ((w.w[j] >> c & 1) << i)));
        let b = breaks(&to_masks(m), &mut k, wi == 0);
        for (i, &(off, _)) in ch.iter().enumerate() { if b >> i & 1 == 1 { out.push(off) } }
    }
    out
}

/// Diagnostic: pass 2 without the formula, masks folded by XOR.
#[target_feature(enable = "avx512f,avx512bw,avx512bitalg")]
pub unsafe fn pass2_masks(w: &Words, cps: &[u8], n: usize, brk: &mut [u64]) {
    unsafe {
        let ws: [__m512i; 17] = core::array::from_fn(|i| _mm512_set1_epi64(w.w[i] as i64));
        for i in 0..n.div_ceil(64) {
            let valid = if n - 64 * i >= 64 { !0u64 } else { (1u64 << (n - 64 * i)) - 1 };
            let cls = _mm512_maskz_loadu_epi8(valid, cps.as_ptr().add(64 * i) as *const _);
            let m: [u64; 17] = core::array::from_fn(|j| _mm512_mask_bitshuffle_epi64_mask(valid, ws[j], cls));
            brk[i] = m.iter().fold(0, |a, x| a ^ x.rotate_left(a as u32 & 7));
        }
    }
}

/// The tables of pass 2: the classes as the masks read them.
pub struct Pass2 { pub m: Classes }

pub use crate::masks::SOT;

pub fn pass2_tables(t: &Tables, _w: &Words) -> Pass2 {
    Pass2 { m: masks::classes(&t.names) }
}

/// The first index from `from` up whose bit is `want`, or `end`.
fn find(w: &[u64], from: usize, end: usize, want: bool) -> usize {
    let mut i = from;
    while i < end {
        let x = (if want { w[i / 64] } else { !w[i / 64] }) >> (i % 64);
        if x != 0 { return (i + x.trailing_zeros() as usize).min(end); }
        i = (i / 64 + 1) * 64;
    }
    end
}

/// The kernel over the whole text, and the three passes over what it
/// leaves: a chunk is done where the kernel took it and the chunk before
/// it. A run of fewer than four done chunks stays in its stretch, which
/// costs less than leaving it. A stretch is entered with the class of the
/// code point before it and nothing else: `resets` says of a class whether
/// the rules forget at it.
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vbmi2,avx512bitalg,bmi2,bmi1,popcnt,lzcnt")]
pub unsafe fn direct(t: &Tables, q: &Pass2, k: &crate::kernel::Tables, resets: &[bool], text: &str, b: &mut Bufs, st: &mut Stats, cache: &mut Cache, segs: &mut u64) -> usize {
    let buf = core::mem::take(&mut b.buf);
    let n = unsafe { direct_on(t, q, k, resets, text, &buf, b, st, cache, segs) };
    b.buf = buf;
    n
}

/// [`direct`] with the text where the caller has it: `buf` is `BEFORE`
/// bytes, the text, and `AFTER` bytes. The bytes around the text are read
/// and need not be zeros: they may be the text it is a part of, whole
/// characters on both sides. Then the bit of byte 0 is not to be used,
/// and the part is to start at a code point the rules forget at.
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vbmi2,avx512bitalg,bmi2,bmi1,popcnt,lzcnt")]
pub unsafe fn direct_on(t: &Tables, q: &Pass2, k: &crate::kernel::Tables, resets: &[bool], text: &str, buf: &[u8], b: &mut Bufs, st: &mut Stats, cache: &mut Cache, segs: &mut u64) -> usize {
    assert!(buf.len() == BEFORE + text.len() + AFTER);
    unsafe {
        let cpu = hakmem::isa::X86V4::detect().expect("x86-64-v4");
        let bytes = text.as_bytes();
        let len = bytes.len();
        let chunks = len.div_ceil(64);
        crate::kernel::kernel(k, buf, BEFORE, chunks, &mut b.bounds, &mut b.plain);
        // The last chunk was read to its end, past the text.
        if len % 64 != 0 { b.bounds[chunks - 1] &= (1u64 << (len % 64)) - 1; }
        let mut before = true;
        for (f, &p) in b.fast.iter_mut().zip(&b.plain).take(chunks.div_ceil(64)) {
            *f = p & ((p << 1) | before as u64);
            before = p >> 63 == 1;
        }
        let cont = |i: usize| (bytes[i] as i8) < -64;
        let class = |cp: usize| t.rows[t.block_row[cp >> 6] as usize][cp & 63];
        let (mut from, mut c) = (0, 0);
        loop {
            // The next run of done chunks long enough to leave the stretch for.
            let run = find(&b.fast, c, chunks, true);
            let run_end = find(&b.fast, run, chunks, false);
            if run < chunks && run_end - run < 4 { c = run_end; continue; }
            if from < run {
                *segs += 1;
                // A stretch is entered after a code point the rules forget at, which hands on
                // nothing but its own class: chunks earlier, until there is one.
                while from > 0 {
                    let mut i = if cont(64 * from) { 64 * from } else { 64 * from - 1 };
                    while cont(i) { i -= 1; }
                    if resets[class(text[i..].chars().next().unwrap() as usize) as usize] { break; }
                    from -= 1;
                }
                let (start, end) = (64 * from, (64 * run).min(len));
                // A code point that starts in the stretch ends in it for the classes.
                let over = (end..len).take_while(|&i| cont(i)).count();
                let mut s = Compress { cps: &mut b.cps, starts: &mut b.starts[from..], n: 0 };
                simd_cached(t, &buf[start..], end + over - start, &mut s, st, cache);
                let n = s.n;
                // One that ends in it and started before is the class before, not a class of it.
                let (skip, mut prev) = if from == 0 { (0, SOT) } else if cont(start) { (1, b.cps[0]) } else {
                    (0, class(text[..start].chars().next_back().unwrap() as usize))
                };
                masks::breaks(cpu, &q.m, &b.cps[skip..], n - skip, &mut b.brk, &mut 0, &mut prev);
                deposit(cpu, &b.brk, &b.starts[from..run], &mut b.bounds[from..run]);
            }
            if run == chunks { break; }
            (from, c) = (run_end, run_end);
        }
        b.bounds[..chunks].iter().map(|x| x.count_ones() as usize).sum()
    }
}
