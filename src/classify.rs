//! Grapheme property classes from UTF-8 bytes without decoding, the first pass.
use std::arch::x86_64::*;
use std::fs;

pub struct Tables { pub block_row: Vec<u8>, pub rows: Vec<[u8; 64]>, pub bitmap: [u8; 128], pub names: Vec<String>, m7: [u8; 256], tr: [u8; 64] }

pub fn load() -> Tables { Tables::from_bytes(&fs::read("ucd/tables.bin").expect("run `zwj tables` first")) }

impl Tables {
/// From the layout `ucd::table_bytes` writes.
pub fn from_bytes(b: &[u8]) -> Tables {
    let n = 0x110000 / 64;
    let block_row = b[..n].to_vec();
    let nr = b[n] as usize;
    let rows = (0..nr).map(|r| b[n + 1 + 64 * r..n + 1 + 64 * (r + 1)].try_into().unwrap()).collect();
    let at = n + 1 + 64 * nr;
    let bitmap = b[at..at + 128].try_into().unwrap();
    let names = String::from_utf8(b[at + 128..].to_vec()).unwrap().lines().map(str::to_string).collect();
    // m mod 7 for idx8 = block - 0x280, m = idx8 - 0x30; r = (-8m) mod 28.
    let mut m7 = [0u8; 256];
    for (i, x) in m7.iter_mut().enumerate().skip(0x30) { *x = ((i - 0x30) % 7) as u8; }
    let tr = core::array::from_fn(|k| ((28 - (8 * (k % 7)) % 28) % 28) as u8);
    Tables { block_row, rows, bitmap, names, m7, tr }
}
}

pub fn scalar(t: &Tables, text: &str, out: &mut [u8]) {
    for (i, c) in text.char_indices() {
        let cp = c as usize;
        out[i + c.len_utf8() - 1] = t.rows[t.block_row[cp >> 6] as usize][cp & 63];
    }
}

pub const OTHER: u8 = 11;
pub const SLOTS: usize = 8;

#[derive(Default)]
pub struct Stats { pub slow: u64, pub chunks: u64, pub nonascii: u64, pub slot_iters: u64, pub l1: u64, pub uniform: u64, pub hist: [u64; 10] }
/// Counting costs a little; off for timing.
pub const COUNT: bool = false;

/// Receives each chunk of 64 bytes: its offset in the text, the code point ends
/// `e` and starts, whether it is all ASCII, the bytes, and the class at each end.
/// Implementations are `#[inline(always)]` so they compile under `simd`'s features.
pub trait Sink { unsafe fn chunk(&mut self, off: usize, e: u64, starts: u64, ascii: bool, v0: __m512i, cls: __m512i); }

pub struct Store<'a>(pub &'a mut [u8]);
impl Sink for Store<'_> {
    #[inline(always)]
    unsafe fn chunk(&mut self, off: usize, e: u64, _: u64, _: bool, _: __m512i, cls: __m512i) {
        unsafe { _mm512_mask_storeu_epi8(self.0.as_mut_ptr().add(off) as *mut _, e, cls) }
    }
}

pub struct Compress<'a> { pub cps: &'a mut [u8], pub starts: &'a mut [u64], pub n: usize }
impl Sink for Compress<'_> {
    #[inline(always)]
    unsafe fn chunk(&mut self, off: usize, e: u64, starts: u64, _: bool, _: __m512i, cls: __m512i) {
        unsafe {
            self.starts[off / 64] = starts;
            _mm512_storeu_si512(self.cps.as_mut_ptr().add(self.n) as *mut _, _mm512_maskz_compress_epi8(e, cls));
            self.n += e.count_ones() as usize;
        }
    }
}

/// The row cache, kept across calls so segments of one text share it.
pub struct Cache { keys: [[__m512i; 3]; SLOTS], rows: [__m512i; SLOTS], rows_hi: [__m512i; SLOTS], clock: usize }

/// Rows of 128 code points: the two halves of a script block share a slot.
pub const WIDE: bool = true;
/// Slots tried before the all-Other bitmap.
pub const L1_AT: usize = 2;
/// Compare only the key bytes the chunk can tell apart (measured: slower on ar/ru).
pub const NARROW_KEYS: bool = true;
impl Cache {
    #[target_feature(enable = "avx512f")]
    pub unsafe fn new() -> Self { Cache { keys: [[_mm512_set1_epi8(-1); 3]; SLOTS], rows: [_mm512_setzero_si512(); SLOTS], rows_hi: [_mm512_setzero_si512(); SLOTS], clock: 0 } }
}

/// `buf` = 4 bytes of padding, the text, 128 bytes of padding.
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vbmi2,avx512bitalg,bmi2,bmi1,popcnt,lzcnt")]
pub unsafe fn simd<S: Sink>(t: &Tables, buf: &[u8], len: usize, sink: &mut S, st: &mut Stats) {
    unsafe { simd_cached(t, buf, len, sink, st, &mut Cache::new()) }
}

/// As `simd`, with the caller's row cache.
#[inline(never)]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vbmi2,avx512bitalg,bmi2,bmi1,popcnt,lzcnt")]
pub unsafe fn simd_cached<S: Sink>(t: &Tables, buf: &[u8], len: usize, sink: &mut S, st: &mut Stats, cache: &mut Cache) {
    unsafe {
        let ld = |p: usize| _mm512_loadu_si512(buf.as_ptr().add(p) as *const _);
        let c0 = _mm512_set1_epi8(0xC0u8 as i8);
        let c80 = _mm512_set1_epi8(0x80u8 as i8);
        // 0x80..0xBF are exactly the bytes below -64 as i8: one compare.
        let neg64 = _mm512_set1_epi8(-64);
        let cont = |x: __m512i| _mm512_cmplt_epi8_mask(x, neg64);
        let _ = (c0, c80);
        let r0 = _mm512_loadu_si512(t.rows[t.block_row[0] as usize].as_ptr() as *const _);
        let r1 = _mm512_loadu_si512(t.rows[t.block_row[1] as usize].as_ptr() as *const _);
        let bm_lo = _mm512_loadu_si512(t.bitmap.as_ptr() as *const _);
        let bm_hi = _mm512_loadu_si512(t.bitmap.as_ptr().add(64) as *const _);
        let offs = _mm512_set1_epi64(0x3830_2820_1810_0800);
        let other = _mm512_set1_epi8(OTHER as i8);

        let t_m7: [__m512i; 4] = core::array::from_fn(|q| _mm512_loadu_si512(t.m7.as_ptr().add(64 * q) as *const _));
        let t_r = _mm512_loadu_si512(t.tr.as_ptr() as *const _);
        let hangul_row = &t.rows[t.block_row[0x2B0] as usize];
        // Kana and CJK punctuation, U+3000..30FF: two wide rows held like ASCII.
        // Loaded where used: four zmm held across the loop cost the ASCII path its registers.
        let kana_rows: [*const u8; 4] = core::array::from_fn(|i| t.rows[t.block_row[0xC0 + i] as usize].as_ptr());
        let (lv_c, lvt) = (_mm512_set1_epi8(hangul_row[0] as i8), _mm512_set1_epi8(hangul_row[1] as i8));
        let Cache { keys, rows, rows_hi, clock } = cache; // a key byte of 0xFF never matches
        // One continuation mask per chunk; the masks of the neighbouring bytes are its
        // shifts, with the bits of the chunks around carried in.
        let mut p = 4;
        let mut v0 = ld(p);
        let mut k0 = cont(v0);
        let mut pk = (((buf[p - 1] as i8) < -64) as u64) << 63 | (((buf[p - 2] as i8) < -64) as u64) << 62;
        while p < 4 + len {
            let vn = ld(p + 64);
            let kn = cont(vn);
            let lim = if 4 + len - p >= 64 { !0u64 } else { (1u64 << (4 + len - p)) - 1 };
            let e = !((k0 >> 1) | (kn << 63)) & lim;
            let km1 = (k0 << 1) | (pk >> 63);
            let km2 = (k0 << 2) | (pk >> 62);
            let hi = _mm512_movepi8_mask(v0);
            // ASCII: blocks 0 and 1, one vpermi2b.
            let mut cls = _mm512_permutex2var_epi8(r0, v0, r1);
            let mut todo = e & hi;
            if todo != 0 {
                let (vm1, vm2, vm3) = (ld(p - 1), ld(p - 2), ld(p - 3));
                // ASCII lanes never reach the keys, so the byte before is k1 as it stands.
                let k1 = vm1;
                let k2 = _mm512_maskz_mov_epi8(k0 & km1, vm2);
                let k3 = _mm512_maskz_mov_epi8(k0 & km1 & km2, vm3);
                // Hangul syllables: cp - 0xAC00 = 64m + o and 64 = 8 (mod 28), so the class
                // depends on m mod 7 and o only: three compares, no row. Block 0x35E also
                // holds Jamo Extended-B and goes through the cache.
                let is3 = todo & k0 & km1 & !km2;
                // One compare splits the leads: below 0xE3 (Indic, Thai, punctuation) skips
                // both Hangul and the bitmap-first order.
                let big = if is3 != 0 { _mm512_mask_cmpge_epu8_mask(is3, k2, _mm512_set1_epi8(0xE3u8 as i8)) } else { 0 };
                let lead_hangul = if big != 0 { _mm512_mask_cmpge_epu8_mask(big, k2, _mm512_set1_epi8(0xEAu8 as i8))
                    & _mm512_cmple_epu8_mask(k2, _mm512_set1_epi8(0xEDu8 as i8)) } else { 0 };
                let mut syl = 0;
                if lead_hangul != 0 {
                    // idx8 = block - 0x280 = (lead - 0xEA) << 6 | (b2 & 0x3F); the 16-bit shift leaks
                    // into the byte above only bits the 0xC0 mask drops.
                    let lead2 = _mm512_and_si512(_mm512_sub_epi8(k2, _mm512_set1_epi8(0xEAu8 as i8)), _mm512_set1_epi8(3));
                    let idx8 = _mm512_ternarylogic_epi32(_mm512_slli_epi16(lead2, 6), _mm512_set1_epi8(0xC0u8 as i8),
                        _mm512_and_si512(k1, _mm512_set1_epi8(0x3F)), 0xEA);
                    syl = _mm512_mask_cmpge_epu8_mask(lead_hangul, idx8, _mm512_set1_epi8(0x30))
                        & _mm512_cmple_epu8_mask(idx8, _mm512_set1_epi8(0xDDu8 as i8));
                    let lo = _mm512_permutex2var_epi8(t_m7[0], idx8, t_m7[1]);
                    let m7 = _mm512_mask_mov_epi8(lo, _mm512_movepi8_mask(idx8), _mm512_permutex2var_epi8(t_m7[2], idx8, t_m7[3]));
                    // LV iff (8m + o) % 28 == 0 iff o - r is 0, 28 or 56, r = (-8m) mod 28.
                    let r = _mm512_permutexvar_epi8(m7, t_r);
                    let d = _mm512_sub_epi8(_mm512_and_si512(v0, _mm512_set1_epi8(0x3F)), r);
                    let lv = syl & (_mm512_cmpeq_epi8_mask(d, _mm512_setzero_si512())
                        | _mm512_cmpeq_epi8_mask(d, _mm512_set1_epi8(28)) | _mm512_cmpeq_epi8_mask(d, _mm512_set1_epi8(56)));
                    cls = _mm512_mask_mov_epi8(cls, syl, lvt);
                    cls = _mm512_mask_mov_epi8(cls, lv, lv_c);
                    todo &= !syl;
                }
                let is3 = is3 & !syl;
                // Wide rows: key without bit 0 of k1, index (bit 0 << 6) | low six bits.
                let (kq, idx) = if WIDE {
                    (_mm512_and_si512(k1, _mm512_set1_epi8(0xFEu8 as i8)),
                     // The last byte is 10xxxxxx: bit 7 is ignored by vpermi2b, bit 6 is free for bit 0 of k1.
                     _mm512_ternarylogic_epi32(v0, _mm512_slli_epi16(k1, 6), _mm512_set1_epi8(0x40), 0xF8))
                } else { (k1, v0) };
                // Kana: lead E3, second byte 0x80..0x83; bit 1 of it picks the wide row.
                if big & todo != 0 {
                    let kana = _mm512_mask_cmpeq_epi8_mask(is3 & todo & _mm512_cmpeq_epi8_mask(k2, _mm512_set1_epi8(0xE3u8 as i8)),
                        _mm512_and_si512(k1, _mm512_set1_epi8(0xFCu8 as i8)), _mm512_set1_epi8(0x80u8 as i8));
                    if kana != 0 {
                        let kr = |i: usize| _mm512_loadu_si512(kana_rows[i] as *const _);
                        let a = _mm512_permutex2var_epi8(kr(0), idx, kr(1));
                        let b = _mm512_permutex2var_epi8(kr(2), idx, kr(3));
                        let v = _mm512_mask_mov_epi8(a, _mm512_test_epi8_mask(k1, _mm512_set1_epi8(2)), b);
                        cls = _mm512_mask_mov_epi8(cls, kana, v);
                        todo &= !kana;
                    }
                }
                // Early exit at the first slot that leaves nothing to do; a hit in a slot whose
                // neighbour before it had none swaps the two, so hot rows drift to the front.
                // Two rows a chunk needs both stay where they are: swapped on every hit they
                // would change places chunk by chunk, ten registers through memory each time.
                // Level 1 (3-byte code points in all-Other BMP blocks) runs after the first
                // L1_AT slots and only on what they left: a script the cache holds skips it.
                // Lead bytes from 0xE3 up (kana, CJK) mean the bitmap goes first.
                let l1_at = if is3 & todo == 0 { usize::MAX } else if big & todo != 0 { 0 } else { L1_AT };
                if COUNT {
                    st.nonascii += 1;
                    // Uniform: every 3/4-byte lane shares one (k2, k3) with the lowest such lane.
                    let m34 = todo & k0 & km1;
                    if m34 != 0 {
                        let j = m34.trailing_zeros() as i8;
                        let b2 = _mm512_permutexvar_epi8(_mm512_set1_epi8(j), k2);
                        let b3 = _mm512_permutexvar_epi8(_mm512_set1_epi8(j), k3);
                        if (_mm512_cmpeq_epi8_mask(k2, b2) & _mm512_cmpeq_epi8_mask(k3, b3)) & m34 == m34 { st.uniform += 1; }
                    } else { st.uniform += 1; }
                }
                let mut iters = 0usize;
                let mut hit_before = true;
                for s in 0..=SLOTS {
                    if todo == 0 { break; }
                    if s == l1_at && is3 & todo != 0 {
                        if COUNT { st.l1 += 1; }
                        let is3 = is3 & todo;
                    let idx = _mm512_or_si512(
                        _mm512_and_si512(_mm512_slli_epi16(k2, 3), _mm512_set1_epi8(0x78)),
                        _mm512_and_si512(_mm512_srli_epi16(k1, 3), _mm512_set1_epi8(0x07)));
                    let bytes = _mm512_permutex2var_epi8(bm_lo, idx, bm_hi);
                    let ctrl = _mm512_ternarylogic_epi32(k1, _mm512_set1_epi8(7), offs, 0xEA);
                    let all_other = _mm512_mask_bitshuffle_epi64_mask(is3, bytes, ctrl);
                    cls = _mm512_mask_mov_epi8(cls, all_other, other);
                    todo &= !all_other;
                    }
                    if s == SLOTS { break; }
                    iters += 1;
                    // Only the key bytes the chunk can tell apart: lead bytes of 2-byte code points
                    // (C2..DF) never equal continuation bytes, so without 3- or 4-byte code points k1
                    // decides, and without 4-byte ones k1 and k2 do.
                    let m = if NARROW_KEYS {
                        let t34 = todo & k0 & km1;
                        let mut m = _mm512_cmpeq_epi8_mask(kq, keys[s][0]);
                        if t34 != 0 { m = _mm512_mask_cmpeq_epi8_mask(m, k2, keys[s][1]); }
                        if t34 & km2 != 0 { m = _mm512_mask_cmpeq_epi8_mask(m, k3, keys[s][2]); }
                        m & todo
                    } else {
                        let m = _mm512_cmpeq_epi8_mask(kq, keys[s][0]);
                        let m = _mm512_mask_cmpeq_epi8_mask(m, k2, keys[s][1]);
                        _mm512_mask_cmpeq_epi8_mask(m & todo, k3, keys[s][2])
                    };
                    cls = if WIDE { _mm512_mask_mov_epi8(cls, m, _mm512_permutex2var_epi8(rows[s], idx, rows_hi[s])) } else { _mm512_mask_permutexvar_epi8(cls, m, v0, rows[s]) };
                    todo &= !m;
                    if m != 0 && !hit_before { keys.swap(s, s - 1); rows.swap(s, s - 1); rows_hi.swap(s, s - 1); }
                    hit_before = m != 0;
                }
                if COUNT { st.slot_iters += iters as u64; st.hist[iters.min(9)] += 1; }
                // Misses: fetch the block of the lowest lane, then sweep that slot.
                while todo != 0 {
                    st.slow += 1;
                    let j = todo.trailing_zeros() as usize;
                    let lane = |k: __m512i| { let mut a = [0u8; 64]; _mm512_storeu_si512(a.as_mut_ptr() as *mut _, k); a[j] as usize };
                    let (kk1, kk2, kk3) = (lane(k1), lane(k2), lane(k3));
                    let block = match (kk3, kk2) {
                        (0, 0) => kk1 & 0x1F,
                        (0, _) => (kk2 & 0xF) << 6 | (kk1 & 0x3F),
                        _ => (kk3 & 7) << 12 | (kk2 & 0x3F) << 6 | (kk1 & 0x3F),
                    };
                    let s = *clock % SLOTS;
                    *clock += 1;
                    let kk1 = if WIDE { kk1 & 0xFE } else { kk1 };
                    keys[s] = [_mm512_set1_epi8(kk1 as i8), _mm512_set1_epi8(kk2 as i8), _mm512_set1_epi8(kk3 as i8)];
                    let row = |b: usize| _mm512_loadu_si512(t.rows[t.block_row[b] as usize].as_ptr() as *const _);
                    if WIDE { rows[s] = row(block & !1); rows_hi[s] = row(block | 1); } else { rows[s] = row(block); }
                    let m = _mm512_cmpeq_epi8_mask(kq, keys[s][0]);
                    let m = _mm512_mask_cmpeq_epi8_mask(m, k2, keys[s][1]);
                    let m = _mm512_mask_cmpeq_epi8_mask(m & todo, k3, keys[s][2]);
                    debug_assert!(m >> j & 1 == 1);
                    assert!(m >> j & 1 == 1, "slow path missed its own lane");
                    cls = if WIDE { _mm512_mask_mov_epi8(cls, m, _mm512_permutex2var_epi8(rows[s], idx, rows_hi[s])) } else { _mm512_mask_permutexvar_epi8(cls, m, v0, rows[s]) };
                    todo &= !m;
                }
            }
            sink.chunk(p - 4, e, !k0 & lim, hi == 0, v0, cls);
            pk = k0;
            v0 = vn;
            k0 = kn;
            p += 64;
        }
    }
}
