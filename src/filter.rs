//! The filter of the kernel where there is no kernel. Its four tables are a few hundred bytes that any
//! machine can ask: a code point's key has a slot of 128, the slot an owner and an interval of the next
//! byte, and a text with no code point in its interval has its boundaries at the starts of its code points.
//! `src/kernel.rs` makes the tables and says what they are; the example `tables` writes them down. NEON
//! looks a byte up in 64 with one instruction, and AVX2 in sixteen, so a table is four lookups or eight.

/// The lead's offset by its low six bits, whose lead a slot is, and a slot's interval of the next byte, its
/// first and its length less one: 64, 128, 128 and 128 bytes.
pub const BYTES: &[u8; 448] = include_bytes!("filter.bin");

/// The leads of two bytes whose interval stops more than it need, and the two runs of the byte after that
/// are the code points the rules look at. A slot has one interval, and a code point that stands apart from
/// the others of its slot stretches the interval over all between them: the Arabic digits and the Arabic
/// comma, which a text of Kurdish or Persian is full of, for the sake of U+0670 and of U+0600 to U+0605.
/// Found by the example `boxes`, which says what each is worth. Asked where the filter stops and nowhere
/// else, and with NEON not at all: there a compare in every step cost a text of Korean a seventh of its
/// speed, and one where the filter stops a quarter, on a Neoverse-N2, which has as many registers as the
/// tables fill.
pub const TOLD: [(u8, [u8; 2], [u8; 2]); 2] = [(0xD8, [0x80, 0x85], [0x90, 0x9A]), (0xD9, [0xB0, 0xB0], [0x8B, 0x9F])];

/// Whether a code point of two bytes is one the rules look at, where its lead is one of [`TOLD`].
#[inline(always)]
pub fn real(lead: u8, next: u8) -> Option<bool> {
    TOLD.iter().find(|t| t.0 == lead).map(|&(_, a, b)| (a[0]..=a[1]).contains(&next) || (b[0]..=b[1]).contains(&next))
}

/// Whether a code point of two bytes is of the run that stands apart, the first of the two of [`TOLD`].
pub fn told(lead: u8, next: u8) -> bool {
    TOLD.iter().any(|&(l, [first, last], _)| lead == l && (first..=last).contains(&next))
}

/// The tables a row of sixteen bytes at a time, each row twice over: what AVX2 looks a byte up in, in
/// each half of a vector. Four rows of the key, and eight of whose a slot is, of an interval's first byte
/// and of its length.
#[cfg(target_arch = "x86_64")]
static ROWS: [[u8; 32]; 28] = {
    let mut rows = [[0u8; 32]; 28];
    let mut r = 0;
    while r < 28 {
        let mut k = 0;
        while k < 32 { rows[r][k] = BYTES[16 * r + k % 16]; k += 1; }
        r += 1;
    }
    rows
};

/// 64-bit bitset (8 bytes, repeated in both 128-bit lanes) of UTF-8 lead bytes `0xC0..=0xFF` that
/// appear in at least one active filter slot. Any chunk containing no lead from this set is calm
/// without touching the 128-slot tables.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
static DANGER: [u8; 32] = {
    let mut t = [0u8; 32];
    let mut s = 0;
    while s < 128 {
        let lead = BYTES[64 + s];
        let lo = BYTES[192 + s];
        if lead >= 0xC0 && lead != 0xFF && lo != 0 {
            let idx = (lead - 0xC0) as usize;
            t[idx >> 3] |= 1 << (idx & 7);
            t[16 + (idx >> 3)] |= 1 << (idx & 7);
        }
        s += 1;
    }
    t
};

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
static BIT_LUT: [u8; 32] = [
    1, 2, 4, 8, 16, 32, 64, 128, 0, 0, 0, 0, 0, 0, 0, 0,
    1, 2, 4, 8, 16, 32, 64, 128, 0, 0, 0, 0, 0, 0, 0, 0,
];

// Compile-time proof that the Stage-1.5 fast ranges for Hangul (`EA`/`ED`), kana (`E3`), fullwidth
// (`EF`), and Arabic (`D8`/`D9`, matching `TOLD`) agree with `filter.bin` on every mid-byte.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
const _: () = {
    const fn slot_of(lead: u8, b1: u8) -> usize {
        let g = BYTES[(lead & 63) as usize];
        ((if lead >= 0xE0 { g.wrapping_add(b1) } else { g }) & 127) as usize
    }
    const fn active(lead: u8, b1: u8) -> bool {
        let s = slot_of(lead, b1);
        BYTES[64 + s] == lead && BYTES[192 + s] != 0
    }
    let mut b1 = 0x80u8;
    while b1 <= 0xBF {
        // EA: active only for b1 <= 0xAF (all Hangul syllables EA B0..BF are calm).
        if b1 >= 0xB0 { assert!(!active(0xEA, b1)); }
        // ED: active only for b1 >= 0x9E (all Hangul syllables ED 80..9D are calm).
        if b1 < 0x9E { assert!(!active(0xED, b1)); }
        // E3: active only for b1 == 0x80 (lo=0xAA, len=5) and b1 == 0x82 (lo=0x99, len=1).
        if b1 == 0x80 {
            let s = slot_of(0xE3, b1);
            assert!(BYTES[64 + s] == 0xE3 && BYTES[192 + s] == 0xAA && BYTES[320 + s] == 5);
        } else if b1 == 0x82 {
            let s = slot_of(0xE3, b1);
            assert!(BYTES[64 + s] == 0xE3 && BYTES[192 + s] == 0x99 && BYTES[320 + s] == 1);
        } else {
            assert!(!active(0xE3, b1));
        }
        // EF: active only for b1 in {0xAC, 0xB8, 0xBE}.
        if b1 != 0xAC && b1 != 0xB8 && b1 != 0xBE { assert!(!active(0xEF, b1)); }
        b1 += 1;
    }
    assert!(matches!(TOLD, [(0xD8, [0x80, 0x85], [0x90, 0x9A]), (0xD9, [0xB0, 0xB0], [0x8B, 0x9F])]));
};

/// Cold Stage-2 table lookup (28 `vpshufb` over the 128-slot tables in [`ROWS`]): kept out of line
/// with its own `#[target_feature(enable = "avx2")]` (just like `kernel::whole`) so the hot
/// Stage-1 and Stage-1.5 loops keep all YMM constants in registers.
#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[target_feature(enable = "avx2")]
unsafe fn stage2_table_avx2(v0: core::arch::x86_64::__m256i, v1: core::arch::x86_64::__m256i, v2: core::arch::x86_64::__m256i, calm_ar: core::arch::x86_64::__m256i) -> bool {
    use core::arch::x86_64::*;
    unsafe {
        let b = |x: u8| _mm256_set1_epi8(x as i8);
        let row = |r: usize| _mm256_load_si256(ROWS.as_ptr().add(r).cast());
        // A lead of two bytes is its own key; of three and four the byte after is added.
        let long = _mm256_cmpeq_epi8(_mm256_max_epu8(v0, b(0xE0)), v0);
        let low = _mm256_and_si256(v0, b(63));
        let mut key = _mm256_setzero_si256();
        for r in 0..4 {
            key = _mm256_or_si256(key, _mm256_shuffle_epi8(row(r), _mm256_adds_epu8(_mm256_xor_si256(low, b(16 * r as u8)), b(0x70))));
        }
        let slot = _mm256_and_si256(_mm256_add_epi8(key, _mm256_and_si256(v1, long)), b(0x7F));
        let mut whose = _mm256_setzero_si256();
        for r in 0..8 {
            let i = _mm256_adds_epu8(_mm256_xor_si256(slot, b(16 * r as u8)), b(0x70));
            whose = _mm256_or_si256(whose, _mm256_shuffle_epi8(row(4 + r), i));
        }
        let hit = _mm256_cmpeq_epi8(whose, v0);
        if _mm256_testz_si256(hit, hit) != 0 {
            return true;
        }
        let last = _mm256_blendv_epi8(v1, v2, long);
        let (mut lo, mut len) = (_mm256_setzero_si256(), _mm256_setzero_si256());
        for r in 0..8 {
            let i = _mm256_adds_epu8(_mm256_xor_si256(slot, b(16 * r as u8)), b(0x70));
            lo = _mm256_or_si256(lo, _mm256_shuffle_epi8(row(12 + r), i));
            len = _mm256_or_si256(len, _mm256_shuffle_epi8(row(20 + r), i));
        }
        // A byte is zero where a code point may be one the rules look at.
        // (`D8`/`D9` stops were already rejected in Stage 1.5; any remaining zero here is a real stop.)
        let stopped = _mm256_or_si256(_mm256_subs_epu8(_mm256_sub_epi8(last, lo), len), _mm256_xor_si256(whose, v0));
        let stopped = _mm256_or_si256(stopped, calm_ar);
        _mm256_movemask_epi8(_mm256_cmpeq_epi8(stopped, _mm256_setzero_si256())) == 0
    }
}

/// Stage 1.5 + cold Stage 2 of the AVX2 filter: asked only when a 32-byte chunk contains a lead byte
/// from [`DANGER`]. First clears provably calm Hangul (`EA`/`ED`), kana (`E3`), fullwidth (`EF`), and
/// Arabic (`D8`/`D9`) leads in ~20 vector ops (and exits immediately on known stops for `E3`/`D8`/`D9`).
/// Calls [`stage2_table_avx2`] only if another dangerous lead remains.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn stage2_avx2(p: *const u8, v0: core::arch::x86_64::__m256i, d: core::arch::x86_64::__m256i) -> bool {
    use core::arch::x86_64::*;
    unsafe {
        let b = |x: u8| _mm256_set1_epi8(x as i8);
        let (v1, v2) = (_mm256_loadu_si256(p.add(1).cast()), _mm256_loadu_si256(p.add(2).cast()));

        // Signed compares on continuation bytes `0x80..=0xBF` match unsigned order (`-128..=-65`).
        let is_ea = _mm256_cmpeq_epi8(v0, b(0xEA));
        let is_ed = _mm256_cmpeq_epi8(v0, b(0xED));
        let is_e3 = _mm256_cmpeq_epi8(v0, b(0xE3));
        let is_ef = _mm256_cmpeq_epi8(v0, b(0xEF));
        let is_d8 = _mm256_cmpeq_epi8(v0, b(0xD8));
        let is_d9 = _mm256_cmpeq_epi8(v0, b(0xD9));

        let calm_ko = _mm256_or_si256(
            _mm256_and_si256(is_ea, _mm256_cmpgt_epi8(v1, b(0xAF))),
            _mm256_and_si256(is_ed, _mm256_cmpgt_epi8(b(0x9E), v1)),
        );
        let e3_stop = _mm256_and_si256(
            is_e3,
            _mm256_or_si256(
                _mm256_and_si256(_mm256_cmpeq_epi8(v1, b(0x80)), _mm256_and_si256(_mm256_cmpgt_epi8(v2, b(0xA9)), _mm256_cmpgt_epi8(b(0xB0), v2))),
                _mm256_and_si256(_mm256_cmpeq_epi8(v1, b(0x82)), _mm256_and_si256(_mm256_cmpgt_epi8(v2, b(0x98)), _mm256_cmpgt_epi8(b(0x9B), v2))),
            ),
        );
        let calm_e3 = _mm256_andnot_si256(e3_stop, is_e3);
        let ef_bad = _mm256_or_si256(_mm256_cmpeq_epi8(v1, b(0xAC)), _mm256_or_si256(_mm256_cmpeq_epi8(v1, b(0xB8)), _mm256_cmpeq_epi8(v1, b(0xBE))));
        let calm_ef = _mm256_andnot_si256(ef_bad, is_ef);
        let d8_stop = _mm256_and_si256(
            is_d8,
            _mm256_or_si256(_mm256_cmpgt_epi8(b(0x86), v1), _mm256_and_si256(_mm256_cmpgt_epi8(v1, b(0x8F)), _mm256_cmpgt_epi8(b(0x9B), v1))),
        );
        let d9_stop = _mm256_and_si256(
            is_d9,
            _mm256_or_si256(_mm256_cmpeq_epi8(v1, b(0xB0)), _mm256_and_si256(_mm256_cmpgt_epi8(v1, b(0x8A)), _mm256_cmpgt_epi8(b(0xA0), v1))),
        );
        let known_stop = _mm256_or_si256(e3_stop, _mm256_or_si256(d8_stop, d9_stop));
        if _mm256_testz_si256(known_stop, known_stop) == 0 {
            return false;
        }
        let calm_ar = _mm256_or_si256(is_d8, is_d9);
        let calm = _mm256_or_si256(_mm256_or_si256(calm_ko, calm_e3), _mm256_or_si256(calm_ef, calm_ar));
        let rem = _mm256_andnot_si256(calm, d);
        if _mm256_testz_si256(rem, rem) != 0 {
            return true;
        }
        stage2_table_avx2(v0, v1, v2, calm_ar)
    }
}

/// Thirty-two bytes with AVX2: Stage 1 rejects non-calm leads in two shuffles (`DANGER`), Stage 2 asks
/// the 128-slot tables only when needed.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn check_avx2(p: *const u8, danger_tbl: core::arch::x86_64::__m256i, bit_tbl: core::arch::x86_64::__m256i) -> Option<u32> {
    use core::arch::x86_64::*;
    unsafe {
        let b = |x: u8| _mm256_set1_epi8(x as i8);
        let v0 = _mm256_loadu_si256(p.cast());
        // Map 0xC0..=0xFF -> 0..=7 (MSB=0), 0x00..=0xBF -> 232..=255 (MSB=1 -> pshufb yields 0).
        let hi = _mm256_add_epi8(_mm256_and_si256(_mm256_srli_epi16(v0, 3), b(0x1F)), b((-24i8) as u8));
        let d = _mm256_and_si256(_mm256_shuffle_epi8(danger_tbl, hi), _mm256_shuffle_epi8(bit_tbl, _mm256_and_si256(v0, b(7))));
        if _mm256_testz_si256(d, d) == 0 && !stage2_avx2(p, v0, d) {
            return None;
        }
        let before = _mm256_loadu_si256(p.offset(-1).cast());
        let crlf = _mm256_and_si256(_mm256_cmpeq_epi8(before, b(13)), _mm256_cmpeq_epi8(v0, b(10)));
        Some(_mm256_movemask_epi8(_mm256_andnot_si256(crlf, _mm256_cmpgt_epi8(v0, b(0xBF)))) as u32)
    }
}

/// Pass consecutive 32-byte blocks through the AVX2 filter starting at byte `start`, writing cluster
/// starts directly into `bits` (which must have all bits at and after `start` zeroed and length at
/// least `bytes.len().div_ceil(64) + 1`). Returns the first byte offset not passed.
///
/// # Safety
///
/// The machine has AVX2, and `start >= 1`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn run(bytes: &[u8], start: usize, bits: &mut [u64]) -> usize {
    use core::arch::x86_64::*;
    assert!(start >= 1 && bits.len() >= bytes.len().div_ceil(64) + 1);
    unsafe {
        let b = |x: u8| _mm256_set1_epi8(x as i8);
        let danger_tbl = _mm256_load_si256(DANGER.as_ptr().cast());
        let bit_tbl = _mm256_load_si256(BIT_LUT.as_ptr().cast());
        let (mut i, mut w, mut bit) = (start, start >> 6, start & 63);
        let mut acc = *bits.get_unchecked(w);
        // Fast 64-byte Stage-1 loop: two 32-byte vectors checked with one `vptest`, one word store.
        let (m1f, m24, m7, cr, lf, bf) = (b(0x1F), b((-24i8) as u8), b(7), b(13), b(10), b(0xBF));
        while i + 66 <= bytes.len() {
            let p = bytes.as_ptr().add(i);
            let (v0, v1) = (_mm256_loadu_si256(p.cast()), _mm256_loadu_si256(p.add(32).cast()));
            let d0 = _mm256_and_si256(
                _mm256_shuffle_epi8(danger_tbl, _mm256_add_epi8(_mm256_and_si256(_mm256_srli_epi16(v0, 3), m1f), m24)),
                _mm256_shuffle_epi8(bit_tbl, _mm256_and_si256(v0, m7)),
            );
            let d1 = _mm256_and_si256(
                _mm256_shuffle_epi8(danger_tbl, _mm256_add_epi8(_mm256_and_si256(_mm256_srli_epi16(v1, 3), m1f), m24)),
                _mm256_shuffle_epi8(bit_tbl, _mm256_and_si256(v1, m7)),
            );
            let both = _mm256_or_si256(d0, d1);
            if _mm256_testz_si256(both, both) != 0 {
                let (b0, b1) = (_mm256_loadu_si256(p.offset(-1).cast()), _mm256_loadu_si256(p.add(31).cast()));
                let c0 = _mm256_and_si256(_mm256_cmpeq_epi8(b0, cr), _mm256_cmpeq_epi8(v0, lf));
                let c1 = _mm256_and_si256(_mm256_cmpeq_epi8(b1, cr), _mm256_cmpeq_epi8(v1, lf));
                let s0 = _mm256_movemask_epi8(_mm256_andnot_si256(c0, _mm256_cmpgt_epi8(v0, bf))) as u32;
                let s1 = _mm256_movemask_epi8(_mm256_andnot_si256(c1, _mm256_cmpgt_epi8(v1, bf))) as u32;
                let m = u64::from(s0) | (u64::from(s1) << 32);
                *bits.get_unchecked_mut(w) = acc | (m << bit);
                w += 1;
                acc = if bit > 0 { m >> (64 - bit) } else { 0 };
                i += 64;
                continue;
            }
            // Fall back to 32-byte Stage-2 for the failing half (or both halves).
            if _mm256_testz_si256(d0, d0) == 0 && !stage2_avx2(p, v0, d0) {
                break;
            }
            let b0 = _mm256_loadu_si256(p.offset(-1).cast());
            let c0 = _mm256_and_si256(_mm256_cmpeq_epi8(b0, cr), _mm256_cmpeq_epi8(v0, lf));
            let s0 = _mm256_movemask_epi8(_mm256_andnot_si256(c0, _mm256_cmpgt_epi8(v0, bf))) as u32;
            let m0 = u64::from(s0);
            acc |= m0 << bit;
            if bit >= 32 {
                *bits.get_unchecked_mut(w) = acc;
                w += 1;
                acc = if bit > 32 { m0 >> (64 - bit) } else { 0 };
                bit -= 32;
            } else {
                bit += 32;
            }
            i += 32;
            if _mm256_testz_si256(d1, d1) == 0 && !stage2_avx2(p.add(32), v1, d1) {
                break;
            }
            let b1 = _mm256_loadu_si256(p.add(31).cast());
            let c1 = _mm256_and_si256(_mm256_cmpeq_epi8(b1, cr), _mm256_cmpeq_epi8(v1, lf));
            let s1 = _mm256_movemask_epi8(_mm256_andnot_si256(c1, _mm256_cmpgt_epi8(v1, bf))) as u32;
            let m1 = u64::from(s1);
            acc |= m1 << bit;
            if bit >= 32 {
                *bits.get_unchecked_mut(w) = acc;
                w += 1;
                acc = if bit > 32 { m1 >> (64 - bit) } else { 0 };
                bit -= 32;
            } else {
                bit += 32;
            }
            i += 32;
        }
        while i + STEP + 2 <= bytes.len() {
            let Some(starts) = check_avx2(bytes.as_ptr().add(i), danger_tbl, bit_tbl) else { break };
            let m = u64::from(starts);
            acc |= m << bit;
            if bit >= 32 {
                *bits.get_unchecked_mut(w) = acc;
                w += 1;
                acc = if bit > 32 { m >> (64 - bit) } else { 0 };
                bit -= 32;
            } else {
                bit += 32;
            }
            i += STEP;
        }
        *bits.get_unchecked_mut(w) = acc;
        i
    }
}

/// The bitmap of a short text where the AVX2 filter lets all of it through. Where it stops, returns
/// `Err(at)` with `bounds` holding the valid starts up to `at`.
///
/// # Safety
///
/// The machine has AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn calm(text: &[u8], bounds: &mut [u64; crate::pieces::FEW / 64]) -> Result<(), usize> {
    use core::arch::x86_64::*;
    assert!(text.len() <= crate::pieces::FEW);
    unsafe {
        let mut buf = [core::mem::MaybeUninit::<u8>::uninit(); 1 + crate::pieces::FEW + STEP + 2];
        let ptr = buf.as_mut_ptr().cast::<u8>();
        let pad_end = 1 + text.len().next_multiple_of(STEP) + 2;
        *ptr = 0;
        core::ptr::copy_nonoverlapping(text.as_ptr(), ptr.add(1), text.len());
        core::ptr::write_bytes(ptr.add(1 + text.len()), 0, pad_end - (1 + text.len()));
        let danger_tbl = _mm256_load_si256(DANGER.as_ptr().cast());
        let bit_tbl = _mm256_load_si256(BIT_LUT.as_ptr().cast());
        for at in (0..text.len()).step_by(STEP) {
            let starts = check_avx2(ptr.add(1 + at), danger_tbl, bit_tbl).ok_or(at)?;
            bounds[at / 64] |= u64::from(starts) << (at % 64);
        }
        Ok(())
    }
}

/// Cold Stage-2 table lookup on NEON (28 table registers via `vqtbl4q_u8`/`vqtbx4q_u8`): kept out of
/// line so the hot 64-byte Stage-1 loop uses only two table registers and never spills.
#[cfg(target_arch = "aarch64")]
#[inline(never)]
unsafe fn stage2_table_neon(
    v0: core::arch::aarch64::uint8x16_t,
    v1: core::arch::aarch64::uint8x16_t,
    v2: core::arch::aarch64::uint8x16_t,
    calm_ar: core::arch::aarch64::uint8x16_t,
) -> bool {
    use core::arch::aarch64::*;
    // SAFETY: NEON is of every aarch64 this is compiled for; `BYTES` is 448 bytes.
    unsafe {
        let b = |x: u8| vdupq_n_u8(x);
        let two = |at: usize| [vld1q_u8_x4(BYTES.as_ptr().add(at)), vld1q_u8_x4(BYTES.as_ptr().add(at + 64))];
        let (g, v, lo, len) = (vld1q_u8_x4(BYTES.as_ptr()), two(64), two(192), two(320));
        let lead = vcltq_u8(v0, b(0xE0));
        let key = vqtbl4q_u8(g, vandq_u8(v0, b(63)));
        let slot = vandq_u8(vbslq_u8(lead, key, vaddq_u8(key, v1)), b(0x7F));
        let last = vbslq_u8(lead, v1, v2);
        let of = |t: &[uint8x16x4_t; 2]| vqtbx4q_u8(vqtbl4q_u8(t[0], slot), t[1], vsubq_u8(slot, b(64)));
        let stopped = vorrq_u8(vorrq_u8(vqsubq_u8(vsubq_u8(last, of(&lo)), of(&len)), veorq_u8(of(&v), v0)), calm_ar);
        vminvq_u8(stopped) != 0
    }
}

/// Stage 1.5 + cold Stage 2 of the NEON filter: clears provably calm Hangul (`EA`/`ED`), kana (`E3`),
/// fullwidth (`EF`), and Arabic (`D8`/`D9`) leads before calling [`stage2_table_neon`].
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn stage2_neon(p: *const u8, v0: core::arch::aarch64::uint8x16_t, d: core::arch::aarch64::uint8x16_t) -> bool {
    use core::arch::aarch64::*;
    unsafe {
        let b = |x: u8| vdupq_n_u8(x);
        let (v1, v2) = (vld1q_u8(p.add(1)), vld1q_u8(p.add(2)));

        let is_ea = vceqq_u8(v0, b(0xEA));
        let is_ed = vceqq_u8(v0, b(0xED));
        let is_e3 = vceqq_u8(v0, b(0xE3));
        let is_ef = vceqq_u8(v0, b(0xEF));
        let is_d8 = vceqq_u8(v0, b(0xD8));
        let is_d9 = vceqq_u8(v0, b(0xD9));

        let calm_ko = vorrq_u8(
            vandq_u8(is_ea, vcgeq_u8(v1, b(0xB0))),
            vandq_u8(is_ed, vcltq_u8(v1, b(0x9E))),
        );
        let e3_stop = vandq_u8(
            is_e3,
            vorrq_u8(
                vandq_u8(vceqq_u8(v1, b(0x80)), vandq_u8(vcgeq_u8(v2, b(0xAA)), vcleq_u8(v2, b(0xAF)))),
                vandq_u8(vceqq_u8(v1, b(0x82)), vandq_u8(vcgeq_u8(v2, b(0x99)), vcleq_u8(v2, b(0x9A)))),
            ),
        );
        let calm_e3 = vbicq_u8(is_e3, e3_stop);
        let ef_bad = vorrq_u8(vceqq_u8(v1, b(0xAC)), vorrq_u8(vceqq_u8(v1, b(0xB8)), vceqq_u8(v1, b(0xBE))));
        let calm_ef = vbicq_u8(is_ef, ef_bad);
        let d8_stop = vandq_u8(
            is_d8,
            vorrq_u8(vcltq_u8(v1, b(0x86)), vandq_u8(vcgeq_u8(v1, b(0x90)), vcleq_u8(v1, b(0x9A)))),
        );
        let d9_stop = vandq_u8(
            is_d9,
            vorrq_u8(vceqq_u8(v1, b(0xB0)), vandq_u8(vcgeq_u8(v1, b(0x8B)), vcleq_u8(v1, b(0x9F)))),
        );
        let known_stop = vorrq_u8(e3_stop, vorrq_u8(d8_stop, d9_stop));
        if vmaxvq_u8(known_stop) != 0 {
            return false;
        }
        let calm_ar = vorrq_u8(is_d8, is_d9);
        let calm = vorrq_u8(vorrq_u8(calm_ko, calm_e3), vorrq_u8(calm_ef, calm_ar));
        let rem = vbicq_u8(d, calm);
        if vmaxvq_u8(rem) == 0 {
            return true;
        }
        stage2_table_neon(v0, v1, v2, calm_ar)
    }
}

/// Sixteen bytes with NEON: Stage 1 rejects non-calm leads with two `vqtbl1q_u8`, Stage 1.5/2 runs
/// only when a dangerous lead is present.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn check_neon(
    p: *const u8,
    danger_tbl: core::arch::aarch64::uint8x16_t,
    bit_tbl: core::arch::aarch64::uint8x16_t,
    weights: core::arch::aarch64::uint8x16_t,
) -> Option<u32> {
    use core::arch::aarch64::*;
    unsafe {
        let v0 = vld1q_u8(p);
        let hi = vsubq_u8(vshrq_n_u8::<3>(v0), vdupq_n_u8(24));
        let d = vandq_u8(vqtbl1q_u8(danger_tbl, hi), vqtbl1q_u8(bit_tbl, vandq_u8(v0, vdupq_n_u8(7))));
        if vmaxvq_u8(d) != 0 && !stage2_neon(p, v0, d) {
            return None;
        }
        let before = vld1q_u8(p.sub(1));
        let crlf = vandq_u8(vceqq_u8(before, vdupq_n_u8(13)), vceqq_u8(v0, vdupq_n_u8(10)));
        let starts = vandq_u8(vbicq_u8(vcgtq_s8(vreinterpretq_s8_u8(v0), vdupq_n_s8(-65)), crlf), weights);
        Some(vaddv_u8(vget_low_u8(starts)) as u32 | (vaddv_u8(vget_high_u8(starts)) as u32) << 8)
    }
}

/// Pass consecutive blocks through the NEON filter starting at byte `start`: 64 bytes at a time via
/// Stage-1 (`DANGER`) with a single `vmaxvq_u8` and `vpaddq_u8` 64-bit reduction, falling back per
/// 16-byte chunk to Stage 1.5/2 only when needed.
#[cfg(target_arch = "aarch64")]
pub(crate) unsafe fn run(bytes: &[u8], start: usize, bits: &mut [u64]) -> usize {
    use core::arch::aarch64::*;
    const WEIGHTS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
    assert!(start >= 1 && bits.len() >= bytes.len().div_ceil(64) + 1);
    unsafe {
        let danger_tbl = vld1q_u8(DANGER.as_ptr());
        let bit_tbl = vld1q_u8(BIT_LUT.as_ptr());
        let weights = vld1q_u8(WEIGHTS.as_ptr());
        let (c24, c7, cr, lf, bf) = (vdupq_n_u8(24), vdupq_n_u8(7), vdupq_n_u8(13), vdupq_n_u8(10), vdupq_n_s8(-65));
        let (mut i, mut w, mut bit) = (start, start >> 6, start & 63);
        let mut acc = *bits.get_unchecked(w);
        while i + 66 <= bytes.len() {
            let p = bytes.as_ptr().add(i);
            let v = [vld1q_u8(p), vld1q_u8(p.add(16)), vld1q_u8(p.add(32)), vld1q_u8(p.add(48))];
            let danger_of = |x: uint8x16_t| {
                vandq_u8(vqtbl1q_u8(danger_tbl, vsubq_u8(vshrq_n_u8::<3>(x), c24)), vqtbl1q_u8(bit_tbl, vandq_u8(x, c7)))
            };
            let d = [danger_of(v[0]), danger_of(v[1]), danger_of(v[2]), danger_of(v[3])];
            let all_d = vorrq_u8(vorrq_u8(d[0], d[1]), vorrq_u8(d[2], d[3]));
            let starts_w = |x: uint8x16_t, prev: uint8x16_t| {
                let crlf = vandq_u8(vceqq_u8(prev, cr), vceqq_u8(x, lf));
                vandq_u8(vbicq_u8(vcgtq_s8(vreinterpretq_s8_u8(x), bf), crlf), weights)
            };
            if vmaxvq_u8(all_d) == 0 {
                let p0 = starts_w(v[0], vld1q_u8(p.sub(1)));
                let p1 = starts_w(v[1], vld1q_u8(p.add(15)));
                let p2 = starts_w(v[2], vld1q_u8(p.add(31)));
                let p3 = starts_w(v[3], vld1q_u8(p.add(47)));
                let lo = vpaddq_u8(p0, p1);
                let hi = vpaddq_u8(p2, p3);
                let sum = vpaddq_u8(lo, hi);
                let m = vgetq_lane_u64::<0>(vreinterpretq_u64_u8(vpaddq_u8(sum, sum)));
                *bits.get_unchecked_mut(w) = acc | (m << bit);
                w += 1;
                acc = if bit > 0 { m >> (64 - bit) } else { 0 };
                i += 64;
                continue;
            }
            for k in 0..4usize {
                if vmaxvq_u8(d[k]) != 0 && !stage2_neon(p.add(16 * k), v[k], d[k]) {
                    *bits.get_unchecked_mut(w) = acc;
                    return i;
                }
                let prev = vld1q_u8(p.offset(16 * k as isize - 1));
                let s = starts_w(v[k], prev);
                let m = u64::from(vaddv_u8(vget_low_u8(s))) | (u64::from(vaddv_u8(vget_high_u8(s))) << 8);
                acc |= m << bit;
                if bit >= 48 {
                    *bits.get_unchecked_mut(w) = acc;
                    w += 1;
                    acc = if bit > 48 { m >> (64 - bit) } else { 0 };
                    bit -= 48;
                } else {
                    bit += 16;
                }
                i += 16;
            }
        }
        while i + STEP + 2 <= bytes.len() {
            let Some(starts) = check_neon(bytes.as_ptr().add(i), danger_tbl, bit_tbl, weights) else { break };
            let m = u64::from(starts);
            acc |= m << bit;
            if bit >= 48 {
                *bits.get_unchecked_mut(w) = acc;
                w += 1;
                acc = if bit > 48 { m >> (64 - bit) } else { 0 };
                bit -= 48;
            } else {
                bit += 16;
            }
            i += STEP;
        }
        *bits.get_unchecked_mut(w) = acc;
        i
    }
}

/// How many bytes the filter is asked of at a time.
#[cfg(target_arch = "x86_64")]
pub(crate) const STEP: usize = 32;
#[cfg(not(target_arch = "x86_64"))]
pub(crate) const STEP: usize = 16;

/// No filter on a machine that has neither.
#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
pub(crate) unsafe fn run(_: &[u8], start: usize, _: &mut [u64]) -> usize {
    start
}

/// The bitmap of a short text where the NEON filter lets all of it through. Where it stops, returns
/// `Err(at)` with `bounds` holding the valid starts up to `at`.
#[cfg(target_arch = "aarch64")]
pub fn calm(text: &[u8], bounds: &mut [u64; crate::pieces::FEW / 64]) -> Result<(), usize> {
    use core::arch::aarch64::*;
    const WEIGHTS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
    assert!(text.len() <= crate::pieces::FEW);
    unsafe {
        let mut buf = [core::mem::MaybeUninit::<u8>::uninit(); 1 + crate::pieces::FEW + STEP + 2];
        let ptr = buf.as_mut_ptr().cast::<u8>();
        let pad_end = 1 + text.len().next_multiple_of(STEP) + 2;
        *ptr = 0;
        core::ptr::copy_nonoverlapping(text.as_ptr(), ptr.add(1), text.len());
        core::ptr::write_bytes(ptr.add(1 + text.len()), 0, pad_end - (1 + text.len()));
        let danger_tbl = vld1q_u8(DANGER.as_ptr());
        let bit_tbl = vld1q_u8(BIT_LUT.as_ptr());
        let weights = vld1q_u8(WEIGHTS.as_ptr());
        for at in (0..text.len()).step_by(STEP) {
            let starts = check_neon(ptr.add(1 + at), danger_tbl, bit_tbl, weights).ok_or(at)?;
            bounds[at / 64] |= u64::from(starts) << (at % 64);
        }
        Ok(())
    }
}
