//! Whole grapheme segmentation, UTF-8 in, a bitmap of cluster starts over the
//! bytes out, in three passes over the text: classes in code point order by
//! the AVX-512 classifier (vpcompressb), the break formula over words of 64
//! code points (masks by vpshufbitqmb, one instruction each), and the breaks
//! deposited onto the start bytes of the code points (pdep).
use std::arch::x86_64::*;

use crate::classify::*;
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

#[target_feature(enable = "bmi2")]
pub unsafe fn pass3(brk: &[u64], starts: &[u64], bounds: &mut [u64]) {
    let mut pos = 0usize;
    for (c, &s) in starts.iter().enumerate() {
        let (q, r) = (pos / 64, pos % 64);
        let bits = if r == 0 { brk[q] } else { brk[q] >> r | brk[q + 1] << (64 - r) };
        bounds[c] = _pdep_u64(bits, s);
        pos += s.count_ones() as usize;
    }
}

pub struct Bufs { pub buf: Vec<u8>, pub cps: Vec<u8>, pub starts: Vec<u64>, pub brk: Vec<u64>, pub bounds: Vec<u64> }

pub fn bufs(text: &str) -> Bufs {
    let len = text.len();
    let mut buf = vec![0u8; 4];
    buf.extend_from_slice(text.as_bytes());
    buf.extend_from_slice(&[0u8; 128]);
    let chunks = len.div_ceil(64);
    Bufs { buf, cps: vec![0; len + 128], starts: vec![0; chunks], brk: vec![0; len / 64 + 3], bounds: vec![0; chunks] }
}

pub fn pipeline(t: &Tables, q: &Pass2, text: &str, b: &mut Bufs, st: &mut Stats) -> usize {
    unsafe {
        let mut s = Compress { cps: &mut b.cps, starts: &mut b.starts, n: 0 };
        simd(t, &b.buf, text.len(), &mut s, st);
        let n = s.n;
        let mut fast = 0;
        pass2b(q, &b.cps, n, &mut b.brk, &mut fast, &mut SOT.clone());
        pass3(&b.brk, &b.starts, &mut b.bounds);
    }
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

/// Pass 2, second shape: the pairwise rules GB3..GB9b as one table P[prev][cur]
/// (byte prev*3 + cur/8, bit cur%8), seven masks for the three scans only, and
/// a fast path when a word holds none of the scan classes and nothing carries in.
pub struct Pass2 { p: [u8; 64], mul3: [u8; 64], spec: u64, w7: [u64; 7] }

pub const SOT: u8 = 19;

pub fn pass2_tables(t: &Tables, w: &Words) -> Pass2 {
    let g: Vec<String> = t.names.iter().map(|l| l.split(' ').next().unwrap().to_string()).collect();
    let mut p = [0u8; 64];
    for a in 0..g.len() {
        for c in 0..g.len() {
            let (pa, cu) = (g[a].as_str(), g[c].as_str());
            let ctl = |x: &str| matches!(x, "CR" | "LF" | "Control");
            let nb = if pa == "CR" && cu == "LF" { true } else if ctl(pa) || ctl(cu) { false } else {
                (pa == "L" && matches!(cu, "L" | "V" | "LV" | "LVT")) || (matches!(pa, "LV" | "V") && matches!(cu, "V" | "T"))
                    || (matches!(pa, "LVT" | "T") && cu == "T") || matches!(cu, "Extend" | "ZWJ" | "SpacingMark") || pa == "Prepend"
            };
            if nb { p[a * 3 + c / 8] |= 1 << (c % 8); }
        }
    }
    // Masks 5 ri, 13 pict, 3 ext, 4 zwj, 14 lnk, 16 iext, 15 cons of `words`.
    let w7 = [w.w[5], w.w[13], w.w[3], w.w[4], w.w[14], w.w[16], w.w[15]];
    let mul3 = core::array::from_fn(|i| if i < 22 { (3 * i) as u8 } else { 0 });
    Pass2 { p, mul3, spec: w7.iter().fold(0, |a, x| a | x), w7 }
}

#[derive(Default)]
pub struct Carry2 { ri: bool, pict: bool, lnk: bool, emo: bool, riodd: bool, c_ri: bool, c_emo: bool, c_lnk: bool }

#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512bitalg")]
pub unsafe fn pass2b(q: &Pass2, cps: &[u8], n: usize, brk: &mut [u64], fast: &mut u64, prev: &mut u8) {
    unsafe {
        let pt = _mm512_loadu_si512(q.p.as_ptr() as *const _);
        let mul3 = _mm512_loadu_si512(q.mul3.as_ptr() as *const _);
        let offs = _mm512_set1_epi64(0x3830_2820_1810_0800);
        let spec = _mm512_set1_epi64(q.spec as i64);
        let rare = _mm512_set1_epi64((q.w7[0] | q.w7[1]) as i64);
        let ws: [__m512i; 7] = core::array::from_fn(|i| _mm512_set1_epi64(q.w7[i] as i64));
        let shift_idx = _mm512_loadu_si512(core::array::from_fn::<u8, 64, _>(|j| if j == 0 { 63 } else { 63 + j as u8 }).as_ptr() as *const _);
        let mut prev_cls = _mm512_set1_epi8(*prev as i8);
        let mut k = Carry2::default();
        for i in 0..n.div_ceil(64) {
            let valid = if n - 64 * i >= 64 { !0u64 } else { (1u64 << (n - 64 * i)) - 1 };
            let cls = _mm512_maskz_loadu_epi8(valid, cps.as_ptr().add(64 * i) as *const _);
            let prv = _mm512_permutex2var_epi8(prev_cls, shift_idx, cls);
            let idx = _mm512_add_epi8(_mm512_permutexvar_epi8(prv, mul3), _mm512_and_si512(_mm512_srli_epi16(cls, 3), _mm512_set1_epi8(0x1F)));
            let bytes = _mm512_permutexvar_epi8(idx, pt);
            let ctrl = _mm512_ternarylogic_epi32(cls, _mm512_set1_epi8(7), offs, 0xEA);
            let pnb = _mm512_bitshuffle_epi64_mask(bytes, ctrl);
            prev_cls = cls;
            let any = _mm512_mask_bitshuffle_epi64_mask(valid, spec, cls);
            if any == 0 && !(k.ri | k.pict | k.lnk | k.emo | k.riodd | k.c_ri | k.c_emo | k.c_lnk) {
                *fast += 1;
                brk[i] = !pnb;
                continue;
            }
            // No RI or Pict in the word and none carried in: only the conjunct scan is live.
            if !(k.ri | k.pict | k.emo | k.riodd | k.c_ri | k.c_emo) && _mm512_mask_bitshuffle_epi64_mask(valid, rare, cls) == 0 {
                let [lnk, iext, cons] = [4, 5, 6].map(|j| _mm512_mask_bitshuffle_epi64_mask(valid, ws[j], cls));
                let adv = (lnk << 1) | k.lnk as u64;
                let (s1, o1) = (adv & iext).overflowing_add(iext);
                let (s2, o2) = s1.overflowing_add(k.c_lnk as u64);
                k.c_lnk = o1 | o2;
                let lnk_land = (s2 & !iext) | (adv & !iext);
                k.lnk = lnk >> 63 == 1;
                brk[i] = !(pnb | (lnk_land & cons));
                continue;
            }
            let m: [u64; 7] = core::array::from_fn(|j| _mm512_mask_bitshuffle_epi64_mask(valid, ws[j], cls));
            let [ri, pict, ext, zwj, lnk, iext, cons] = m;
            let ri_start = ri & !((ri << 1) | k.ri as u64);
            let mut c = k.c_ri;
            let fill_even = ri & !{ let (s1, o1) = ri.overflowing_add(ri_start & EVEN); let (s2, o2) = s1.overflowing_add(c as u64); c = o1 | o2; s2 };
            k.c_ri = c;
            let ri_odd = ri & !(fill_even ^ EVEN);
            let scan = |adv: u64, run: u64, cin: &mut bool| { let (s1, o1) = (adv & run).overflowing_add(run); let (s2, o2) = s1.overflowing_add(*cin as u64); *cin = o1 | o2; (s2 & !run) | (adv & !run) };
            let emo_land = scan((pict << 1) | k.pict as u64, ext, &mut k.c_emo);
            let emo_z = emo_land & zwj;
            let lnk_land = scan((lnk << 1) | k.lnk as u64, iext, &mut k.c_lnk);
            let nb = pnb | (lnk_land & cons) | (((emo_z << 1) | k.emo as u64) & pict) | (((ri_odd << 1) | k.riodd as u64) & ri);
            k.ri = ri >> 63 == 1; k.pict = pict >> 63 == 1; k.lnk = lnk >> 63 == 1; k.emo = emo_z >> 63 == 1; k.riodd = ri_odd >> 63 == 1;
            brk[i] = !nb;
        }
        if n > 0 { *prev = cps[n - 1]; }
    }
}

/// One pass: each chunk of 64 bytes runs the formula on the code points that
/// end in it (k of them, carries read at bit k - 1) and queues their break
/// bits; the chunk before gets its boundaries once every code point starting
/// in it has ended. All-ASCII chunks skip the classes: a break everywhere but
/// CR LF, and before the first byte the pair table decides.
pub struct Fused<'a> {
    pt: __m512i, mul3: __m512i, offs: __m512i, spec: __m512i, ws: [__m512i; 7], shift_idx: __m512i,
    r0: __m512i, r1: __m512i, last_idx: __m512i,
    prev: __m512i, k: Carry2,
    acc: u128, nbits: u32, odd: bool, prev_starts: u64, prev_off: Option<usize>,
    bounds: &'a mut [u64], fast: u64, ascii_chunks: u64,
}

impl<'a> Fused<'a> {
    #[target_feature(enable = "avx512f,avx512bw")]
    pub unsafe fn new(t: &Tables, q: &Pass2, bounds: &'a mut [u64]) -> Self {
        unsafe {
            Fused {
                pt: _mm512_loadu_si512(q.p.as_ptr() as *const _), mul3: _mm512_loadu_si512(q.mul3.as_ptr() as *const _),
                offs: _mm512_set1_epi64(0x3830_2820_1810_0800), spec: _mm512_set1_epi64(q.spec as i64),
                ws: core::array::from_fn(|i| _mm512_set1_epi64(q.w7[i] as i64)),
                shift_idx: _mm512_loadu_si512(core::array::from_fn::<u8, 64, _>(|j| if j == 0 { 63 } else { 63 + j as u8 }).as_ptr() as *const _),
                r0: _mm512_loadu_si512(t.rows[t.block_row[0] as usize].as_ptr() as *const _),
                r1: _mm512_loadu_si512(t.rows[t.block_row[1] as usize].as_ptr() as *const _),
                last_idx: _mm512_set1_epi8(63), prev: _mm512_set1_epi8(SOT as i8), k: Carry2::default(), acc: 0, nbits: 0, odd: false, prev_starts: 0, prev_off: None, bounds, fast: 0, ascii_chunks: 0,
            }
        }
    }

    #[inline(always)]
    fn flush(&mut self) {
        if let Some(po) = self.prev_off {
            let m = self.prev_starts.count_ones();
            let bits = if m == 64 { self.acc as u64 } else { self.acc as u64 & ((1u64 << m) - 1) };
            self.acc >>= m;
            self.nbits -= m;
            self.bounds[po / 64] = unsafe { _pdep_u64(bits, self.prev_starts) };
        }
    }
}

impl Sink for Fused<'_> {
    #[inline(always)]
    unsafe fn chunk(&mut self, off: usize, e: u64, starts: u64, ascii: bool, v0: __m512i, cls: __m512i) {
        unsafe {
            let kc = e.count_ones();
            let valid = if kc == 64 { !0u64 } else { (1u64 << kc) - 1 };
            // Classes in code point order; an ASCII chunk is its own.
            let comp = if ascii { _mm512_permutex2var_epi8(self.r0, v0, self.r1) } else { _mm512_maskz_compress_epi8(e, cls) };
            let prv = _mm512_permutex2var_epi8(self.prev, self.shift_idx, comp);
            let idx = _mm512_add_epi8(_mm512_permutexvar_epi8(prv, self.mul3), _mm512_and_si512(_mm512_srli_epi16(comp, 3), _mm512_set1_epi8(0x1F)));
            let bytes = _mm512_permutexvar_epi8(idx, self.pt);
            let ctrl = _mm512_ternarylogic_epi32(comp, _mm512_set1_epi8(7), self.offs, 0xEA);
            let pnb = _mm512_mask_bitshuffle_epi64_mask(valid, bytes, ctrl);
            self.prev = _mm512_permutexvar_epi8(if kc == 64 { self.last_idx } else { _mm512_set1_epi8(kc.max(1) as i8 - 1) }, comp);
            let k = &mut self.k;
            let carried = k.ri | k.pict | k.lnk | k.emo | k.riodd | k.c_ri | k.c_emo | k.c_lnk;
            let brk = if ascii {
                // No scan class is ASCII: every scan lands on a non-member and stops.
                self.ascii_chunks += 1;
                *k = Carry2::default();
                !pnb & valid
            } else if !carried && _mm512_mask_bitshuffle_epi64_mask(valid, self.spec, comp) == 0 {
                self.fast += 1;
                !pnb & valid
            } else {
                let m: [u64; 7] = core::array::from_fn(|j| _mm512_mask_bitshuffle_epi64_mask(valid, self.ws[j], comp));
                let [ri, pict, ext, zwj, lnk, iext, cons] = m;
                // a + b + carry over the k valid bits; the carry out is bit k of the sum.
                let add = |a: u64, b: u64, c: &mut bool| -> u64 {
                    let (s1, o1) = a.overflowing_add(b);
                    let (s2, o2) = s1.overflowing_add(*c as u64);
                    *c = if kc == 64 { o1 | o2 } else { s2 >> kc & 1 == 1 };
                    s2 & valid
                };
                // The parity trick counts positions in the text, and this word
                // does not start on a multiple of 64 code points.
                let even = if self.odd { !EVEN } else { EVEN };
                let ri_start = ri & !((ri << 1) | k.ri as u64);
                let fill_even = ri & !add(ri, ri_start & even, &mut k.c_ri);
                let ri_odd = ri & !(fill_even ^ even);
                let emo_adv = ((pict << 1) | k.pict as u64) & valid;
                let emo_land = (add(emo_adv & ext, ext, &mut k.c_emo) & !ext) | (emo_adv & !ext);
                let emo_z = emo_land & zwj;
                let lnk_adv = ((lnk << 1) | k.lnk as u64) & valid;
                let lnk_land = (add(lnk_adv & iext, iext, &mut k.c_lnk) & !iext) | (lnk_adv & !iext);
                let nb = pnb | (lnk_land & cons) | (((emo_z << 1) | k.emo as u64) & pict) | (((ri_odd << 1) | k.riodd as u64) & ri);
                let top = kc.max(1) - 1;
                k.ri = ri >> top & 1 == 1; k.pict = pict >> top & 1 == 1; k.lnk = lnk >> top & 1 == 1;
                k.emo = emo_z >> top & 1 == 1; k.riodd = ri_odd >> top & 1 == 1;
                !nb & valid
            };
            // A chunk that begins on a code point start closes the one before; a
            // chunk that also ends on a code point end needs no queue at all.
            self.odd ^= kc & 1 == 1;
            let begins = starts & 1 == 1;
            let complete = kc > 0 && starts.count_ones() == kc && begins;
            if begins && self.prev_off.is_some() { self.flush(); self.prev_off = None; }
            if self.prev_off.is_none() && self.nbits == 0 && complete {
                self.bounds[off / 64] = _pdep_u64(brk, starts);
                return;
            }
            self.acc |= (brk as u128) << self.nbits;
            self.nbits += kc;
            if self.prev_off.is_some() { self.flush(); }
            self.prev_off = Some(off);
            self.prev_starts = starts;
        }
    }
}

pub fn fused(t: &Tables, q: &Pass2, text: &str, b: &mut Bufs, st: &mut Stats) -> (usize, u64, u64) {
    unsafe {
        let mut f = Fused::new(t, q, &mut b.bounds);
        simd(t, &b.buf, text.len(), &mut f, st);
        f.flush();
        let (fa, ac) = (f.fast, f.ascii_chunks);
        (b.bounds.iter().map(|x| x.count_ones() as usize).sum(), fa, ac)
    }
}

/// Segments: runs of all-ASCII chunks go through a tight loop (a break
/// everywhere but CR LF, the pair table for the first byte of the run), the
/// chunks between them through the three passes. Segment edges are code point
/// edges, so only the class of the last code point crosses them.
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vbmi2,avx512bitalg,bmi2")]
pub unsafe fn segmented(t: &Tables, q: &Pass2, ascii_cls: &[u8; 128], text: &str, b: &mut Bufs, st: &mut Stats, cache: &mut Cache, segs: &mut u64, runs: bool) -> usize {
    unsafe {
        let bytes = text.as_bytes();
        let len = bytes.len();
        let chunks = len.div_ceil(64);
        let lim = |c: usize| if len - 64 * c >= 64 { !0u64 } else { (1u64 << (len - 64 * c)) - 1 };
        let ld = |c: usize| _mm512_loadu_si512(b.buf.as_ptr().add(4 + 64 * c) as *const _);
        let is_ascii = |c: usize| runs && _mm512_movepi8_mask(ld(c)) & lim(c) == 0;
        // Only runs of at least four ASCII chunks leave a segment: a short run costs
        // more in segment overhead than it saves.
        let long_run = |c: usize| (c..(c + 4).min(chunks)).all(|x| is_ascii(x));
        let pair = |a: u8, c: u8| (q.p[a as usize * 3 + c as usize / 8] >> (c % 8) & 1) as u64;
        let (cr_v, lf_v) = (_mm512_set1_epi8(b'\r' as i8), _mm512_set1_epi8(b'\n' as i8));
        let mut prev = SOT;
        let mut c = 0;
        while c < chunks {
            if long_run(c) {
                let mut nb0 = pair(prev, ascii_cls[bytes[64 * c] as usize]);
                let mut cr_in = 0u64;
                loop {
                    // Four full chunks of ASCII without CR: a boundary before every byte.
                    if nb0 == 0 && cr_in == 0 && 64 * (c + 4) <= len {
                        let (a, b2, c2, d) = (ld(c), ld(c + 1), ld(c + 2), ld(c + 3));
                        let or = _mm512_ternarylogic_epi32(_mm512_or_si512(a, b2), c2, d, 0xFE);
                        if _mm512_movepi8_mask(or) == 0
                            && (_mm512_cmpeq_epi8_mask(a, cr_v) | _mm512_cmpeq_epi8_mask(b2, cr_v) | _mm512_cmpeq_epi8_mask(c2, cr_v) | _mm512_cmpeq_epi8_mask(d, cr_v)) == 0 {
                            b.bounds[c..c + 4].fill(!0);
                            c += 4;
                            if c == chunks || !is_ascii(c) { break; }
                            continue;
                        }
                    }
                    let v = ld(c);
                    let cr = _mm512_cmpeq_epi8_mask(v, cr_v);
                    let lf = _mm512_cmpeq_epi8_mask(v, lf_v);
                    b.bounds[c] = !((((cr << 1) | cr_in) & lf) | nb0) & lim(c);
                    cr_in = cr >> 63;
                    nb0 = 0;
                    c += 1;
                    if c == chunks || !is_ascii(c) { break; }
                }
                prev = ascii_cls[bytes[(64 * c).min(len) - 1] as usize];
            } else {
                *segs += 1;
                let mut end = c + 1;
                while end < chunks && !long_run(end) { end += 1; }
                let seg_len = (64 * end).min(len) - 64 * c;
                let mut s = Compress { cps: &mut b.cps, starts: &mut b.starts[c..], n: 0 };
                simd_cached(t, &b.buf[64 * c..], seg_len, &mut s, st, cache);
                let n = s.n;
                let mut fast = 0;
                pass2b(q, &b.cps, n, &mut b.brk, &mut fast, &mut prev);
                pass3(&b.brk, &b.starts[c..end], &mut b.bounds[c..end]);
                c = end;
            }
        }
        b.bounds[..chunks].iter().map(|x| x.count_ones() as usize).sum()
    }
}

