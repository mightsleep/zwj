//! Whole grapheme segmentation, UTF-8 in, a bitmap of cluster starts over the
//! bytes out, in three passes over the text: classes in code point order by
//! the AVX-512 classifier (vpcompressb), the break formula over words of 64
//! code points (masks by vpshufbitqmb, one instruction each), and the breaks
//! deposited onto the start bytes of the code points (pdep).
use std::arch::x86_64::*;
use std::time::Instant;
use std::{env, fs, hint::black_box};
use unicode_segmentation::UnicodeSegmentation;

#[path = "../classify_core.rs"]
mod cc;
#[path = "../formula.rs"]
mod formula;
use cc::*;
use formula::*;

/// Membership words: bit c set when class id c is in the mask.
struct Words { w: [u64; 17] }

fn words(t: &Tables) -> Words {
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

fn to_masks(m: [u64; 17]) -> Masks {
    Masks { cr: m[0], lf: m[1], ctl: m[2], ext: m[3], zwj: m[4], ri: m[5], pre: m[6], sm: m[7], l: m[8], v: m[9], t: m[10], lv: m[11], lvt: m[12], pict: m[13], lnk: m[14], cons: m[15], iext: m[16] }
}

#[target_feature(enable = "avx512f,avx512bw,avx512bitalg")]
unsafe fn pass2(w: &Words, cps: &[u8], n: usize, brk: &mut [u64]) {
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
unsafe fn pass3(brk: &[u64], starts: &[u64], bounds: &mut [u64]) {
    let mut pos = 0usize;
    for (c, &s) in starts.iter().enumerate() {
        let (q, r) = (pos / 64, pos % 64);
        let bits = if r == 0 { brk[q] } else { brk[q] >> r | brk[q + 1] << (64 - r) };
        bounds[c] = _pdep_u64(bits, s);
        pos += s.count_ones() as usize;
    }
}

struct Bufs { buf: Vec<u8>, cps: Vec<u8>, starts: Vec<u64>, brk: Vec<u64>, bounds: Vec<u64> }

fn bufs(text: &str) -> Bufs {
    let len = text.len();
    let mut buf = vec![0u8; 4];
    buf.extend_from_slice(text.as_bytes());
    buf.extend_from_slice(&[0u8; 128]);
    let chunks = len.div_ceil(64);
    Bufs { buf, cps: vec![0; len + 128], starts: vec![0; chunks], brk: vec![0; len / 64 + 3], bounds: vec![0; chunks] }
}

fn pipeline(t: &Tables, q: &Pass2, text: &str, b: &mut Bufs, st: &mut Stats) -> usize {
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
fn reference(t: &Tables, w: &Words, text: &str) -> Vec<usize> {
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

fn bench(reps: usize, mut f: impl FnMut() -> usize) -> (f64, usize) {
    let mut r = 0;
    let t0 = Instant::now();
    for _ in 0..reps { r = black_box(f()); }
    (t0.elapsed().as_secs_f64(), r)
}

fn main() {
    let t = load();
    let w = words(&t);
    let q = pass2_tables(&t, &w);
    if std::env::var_os("LIBS").is_some() { return libs(&t, &q); }
    println!("{:>6} {:>7} | GB/s: pipeline (classify only) | xutf | unicode-seg | x xutf | clusters: ours / xutf / useg", "corpus", "bytes");
    for f in env::args().skip(1) {
        let text = fs::read_to_string(&f).unwrap();
        let len = text.len();
        let mut b = bufs(&text);
        let mut st = Stats::default();
        pipeline(&t, &q, &text, &mut b, &mut st);
        let ours: Vec<usize> = b.bounds.iter().enumerate().flat_map(|(c, &x)| (0..64).filter(move |i| x >> i & 1 == 1).map(move |i| 64 * c + i)).collect();
        let refr = reference(&t, &w, &text);
        let useg: Vec<usize> = text.grapheme_indices(true).map(|(i, _)| i).collect();
        let name = std::path::Path::new(&f).file_stem().unwrap().to_string_lossy().to_string();
        if ours != refr { println!("{name}: MISMATCH vs reference ({} vs {} clusters)", ours.len(), refr.len()); }
        let reps = (300_000_000 / len).max(3);
        let (tp, np) = bench(reps, || pipeline(&t, &q, black_box(&text), &mut b, &mut st));
        let (tc, _) = bench(reps, || { let mut s = Compress { cps: &mut b.cps, starts: &mut b.starts, n: 0 }; unsafe { simd(&t, &b.buf, len, &mut s, &mut st) }; s.n });
        let n = { let mut s = Compress { cps: &mut b.cps, starts: &mut b.starts, n: 0 }; unsafe { simd(&t, &b.buf, len, &mut s, &mut st) }; s.n };
        let (t2, _) = bench(reps, || { unsafe { pass2(&w, &b.cps, n, &mut b.brk) }; 0 });
        let (t2m, _) = bench(reps, || { unsafe { pass2_masks(&w, &b.cps, n, &mut b.brk) }; 0 });
        eprintln!("{name}: pass2 masks only {:.1} ns / 64 cp", t2m * 1e9 / (reps * n / 64) as f64);
        let mut fast = 0;
        unsafe { pass2b(&q, &b.cps, n, &mut b.brk, &mut fast, &mut SOT.clone()) };
        let mut chk = vec![0u64; b.brk.len()];
        unsafe { pass2(&w, &b.cps, n, &mut chk) };
        let words = n.div_ceil(64);
        let agree = (0..words).all(|i| { let v = if n - 64 * i >= 64 { !0 } else { (1u64 << (n - 64 * i)) - 1 }; (chk[i] ^ b.brk[i]) & v == 0 });
        let (t2b, _) = bench(reps, || { unsafe { pass2b(&q, &b.cps, n, &mut b.brk, &mut fast, &mut SOT.clone()) }; 0 });
        eprintln!("{name}: pass2b {:.1} ns / 64 cp, agrees with pass2: {agree}, fast words {:.0}%", t2b * 1e9 / (reps * n / 64) as f64, 100.0 * (fast as f64 / (reps + 1) as f64) / words as f64);
        let (t3, _) = bench(reps, || { unsafe { pass3(&b.brk, &b.starts, &mut b.bounds) }; 0 });
        eprintln!("{name}: ns per 64 cp: pass1 {:.1}  pass2 {:.1}  pass3 {:.1}  (cps {n})", tc * 1e9 / (reps * n / 64) as f64, t2 * 1e9 / (reps * n / 64) as f64, t3 * 1e9 / (reps * n / 64) as f64);
        let three = b.bounds.clone();
        let (_, fast_c, ascii_c) = fused(&t, &q, &text, &mut b, &mut st);
        let same = three == b.bounds;
        let (tf, nf) = bench(reps, || fused(&t, &q, black_box(&text), &mut b, &mut st).0);
        let chunks = len.div_ceil(64) as f64;
        println!("{name:>6}: fused {:.2} GB/s ({:.1}x xutf after), same bounds as 3-pass: {same}, clusters {nf}, chunks ascii {:.0}% fast {:.0}%", (len * reps) as f64 / 1e9 / tf, 0.0, 100.0 * ascii_c as f64 / chunks, 100.0 * fast_c as f64 / chunks);
        let ascii_cls: [u8; 128] = core::array::from_fn(|c| t.rows[t.block_row[c >> 6] as usize][c & 63]);
        let mut cache = unsafe { Cache::new() };
        let mut segs = 0;
        unsafe { segmented(&t, &q, &ascii_cls, &text, &mut b, &mut st, &mut cache, &mut segs, true) };
        let same_s = three == b.bounds;
        let (ts, ns) = bench(reps, || unsafe { segmented(&t, &q, &ascii_cls, black_box(&text), &mut b, &mut st, &mut cache, &mut 0, true) });
        let (t1, _) = bench(reps, || unsafe { segmented(&t, &q, &ascii_cls, black_box(&text), &mut b, &mut st, &mut cache, &mut 0, false) });
        eprintln!("{name}: one segment {:.2} GB/s", (len * reps) as f64 / 1e9 / t1);
        println!("{name:>6}: segmented {:.2} GB/s, same bounds: {same_s}, clusters {ns}, non-ASCII segments {segs}", (len * reps) as f64 / 1e9 / ts);
        let (tx, nx) = bench(reps, || xutf::graphemes_str(black_box(&text)).count());
        let (tu, nu) = bench(reps, || black_box(&text).graphemes(true).count());
        let gb = (len * reps) as f64 / 1e9;
        let diff = useg.iter().filter(|o| ours.binary_search(o).is_err()).count() + ours.iter().filter(|o| useg.binary_search(o).is_err()).count();
        println!("{:>6} {:>7} | {:>6.2} ({:>5.2}) | {:>5.2} | {:>5.2} | {:>5.1}x | {} / {} / {} (diff vs useg {})", name, len, gb / tp, gb / tc, gb / tx, gb / tu, tx / tp, np, nx, nu, diff);
    }
}

/// Diagnostic: pass 2 without the formula, masks folded by XOR.
#[target_feature(enable = "avx512f,avx512bw,avx512bitalg")]
unsafe fn pass2_masks(w: &Words, cps: &[u8], n: usize, brk: &mut [u64]) {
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
struct Pass2 { p: [u8; 64], mul3: [u8; 64], spec: u64, w7: [u64; 7] }

const SOT: u8 = 19;

fn pass2_tables(t: &Tables, w: &Words) -> Pass2 {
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
struct Carry2 { ri: bool, pict: bool, lnk: bool, emo: bool, riodd: bool, c_ri: bool, c_emo: bool, c_lnk: bool }

#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512bitalg")]
unsafe fn pass2b(q: &Pass2, cps: &[u8], n: usize, brk: &mut [u64], fast: &mut u64, prev: &mut u8) {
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
struct Fused<'a> {
    pt: __m512i, mul3: __m512i, offs: __m512i, spec: __m512i, ws: [__m512i; 7], shift_idx: __m512i,
    r0: __m512i, r1: __m512i, last_idx: __m512i,
    prev: __m512i, k: Carry2,
    acc: u128, nbits: u32, prev_starts: u64, prev_off: Option<usize>,
    bounds: &'a mut [u64], fast: u64, ascii_chunks: u64,
}

impl<'a> Fused<'a> {
    #[target_feature(enable = "avx512f,avx512bw")]
    unsafe fn new(t: &Tables, q: &Pass2, bounds: &'a mut [u64]) -> Self {
        unsafe {
            Fused {
                pt: _mm512_loadu_si512(q.p.as_ptr() as *const _), mul3: _mm512_loadu_si512(q.mul3.as_ptr() as *const _),
                offs: _mm512_set1_epi64(0x3830_2820_1810_0800), spec: _mm512_set1_epi64(q.spec as i64),
                ws: core::array::from_fn(|i| _mm512_set1_epi64(q.w7[i] as i64)),
                shift_idx: _mm512_loadu_si512(core::array::from_fn::<u8, 64, _>(|j| if j == 0 { 63 } else { 63 + j as u8 }).as_ptr() as *const _),
                r0: _mm512_loadu_si512(t.rows[t.block_row[0] as usize].as_ptr() as *const _),
                r1: _mm512_loadu_si512(t.rows[t.block_row[1] as usize].as_ptr() as *const _),
                last_idx: _mm512_set1_epi8(63), prev: _mm512_set1_epi8(SOT as i8), k: Carry2::default(), acc: 0, nbits: 0, prev_starts: 0, prev_off: None, bounds, fast: 0, ascii_chunks: 0,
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
                let ri_start = ri & !((ri << 1) | k.ri as u64);
                let fill_even = ri & !add(ri, ri_start & EVEN, &mut k.c_ri);
                let ri_odd = ri & !(fill_even ^ EVEN);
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

fn fused(t: &Tables, q: &Pass2, text: &str, b: &mut Bufs, st: &mut Stats) -> (usize, u64, u64) {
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
unsafe fn segmented(t: &Tables, q: &Pass2, ascii_cls: &[u8; 128], text: &str, b: &mut Bufs, st: &mut Stats, cache: &mut Cache, segs: &mut u64, runs: bool) -> usize {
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

/// Compact comparison with every Rust segmenter at hand: GB/s and cluster counts.
fn libs(t: &Tables, q: &Pass2) {
    use bstr::ByteSlice;
    let icu = icu_segmenter::GraphemeClusterSegmenter::new();
    let ascii_cls: [u8; 128] = core::array::from_fn(|c| t.rows[t.block_row[c >> 6] as usize][c & 63]);
    println!("{:>6} | {:>6} {:>6} | {:>6} {:>6} {:>6} {:>6} {:>6} {:>6} | counts differ", "corpus", "ours3", "ourSeg", "xutf", "fastgs", "finl", "icu4x", "bstr", "useg");
    for f in env::args().skip(1) {
        let text = fs::read_to_string(&f).unwrap();
        let len = text.len();
        let mut b = bufs(&text);
        let mut st = Stats::default();
        let mut cache = unsafe { Cache::new() };
        let reps = (200_000_000 / len).max(3);
        let gb = (len * reps) as f64 / 1e9;
        let mut res: Vec<(f64, usize)> = Vec::new();
        let mut run = |f: &mut dyn FnMut() -> usize| { let (s, n) = bench(reps, f); res.push((gb / s, n)); };
        run(&mut || pipeline(t, q, black_box(&text), &mut b, &mut st));
        run(&mut || unsafe { segmented(t, q, &ascii_cls, black_box(&text), &mut b, &mut st, &mut cache, &mut 0, true) });
        run(&mut || xutf::graphemes_str(black_box(&text)).count());
        run(&mut || fast_grapheme_segmenter::graphemes(black_box(&text)).count());
        run(&mut || finl_unicode::grapheme_clusters::Graphemes::new(black_box(&text)).count());
        run(&mut || icu.segment_str(black_box(&text)).count() - 1);
        run(&mut || black_box(&text).as_bytes().graphemes().count());
        run(&mut || black_box(&text).graphemes(true).count());
        let names = ["ours3", "ourSeg", "xutf", "fastgs", "finl", "icu4x", "bstr", "useg"];
        let diff: Vec<String> = res.iter().zip(names).filter(|((_, n), _)| *n != res[0].1).map(|((_, n), nm)| format!("{nm} {n}")).collect();
        let name = std::path::Path::new(&f).file_stem().unwrap().to_string_lossy().to_string();
        println!("{:>6} | {:>6.2} {:>6.2} | {} | {} (ours {})", name, res[0].0, res[1].0,
            res[2..].iter().map(|(g, _)| format!("{g:>6.2}")).collect::<Vec<_>>().join(" "), if diff.is_empty() { "-".into() } else { diff.join(", ") }, res[0].1);
    }
}
