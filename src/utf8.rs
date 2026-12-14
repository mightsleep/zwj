//! Whether bytes are UTF-8, for a text that comes as bytes: asked before the clusters, a pass of its own.
//!
//! Two questions a chunk of 64 bytes. Whether the continuations are where the leads want them: three masks
//! of leads, shifted by one, two and three, against the mask of continuations. And whether a lead and the
//! byte after it are a pair that UTF-8 has: overlong forms, surrogates, what is past U+10FFFF and the leads
//! that are never right are all told by that pair, by one sum and its top bit.
//!
//! The masks that answer are the lengths of the text too: its code points are its bytes less the
//! continuations, and its units of UTF-16 are the code points and the leads of four bytes. [`lengths`] counts
//! both in the same pass.

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;
use hakmem::Lanes;
use hakmem::isa::{Isa, Kernel, Level};

/// By a lead's low six bits: what added to the continuation after it leaves the top bit clear where the pair
/// is right. 0x80 takes any continuation; 0x60 and 0x70 want it from A0 and from 90, after E0 and F0; 0xE0
/// and 0xF0 want it up to 9F and up to 8F, after ED and F4; zero takes none, after C0, C1 and F5 on.
#[cfg(target_arch = "x86_64")]
static PAIR: [u8; 64] = {
    let mut t = [0x80u8; 64];
    t[0] = 0; t[1] = 0; t[0x20] = 0x60; t[0x2D] = 0xE0; t[0x30] = 0x70; t[0x34] = 0xF0;
    let mut i = 0x35;
    while i < 64 { t[i] = 0; i += 1; }
    t
};

/// The wrong bytes of the chunk at `p` as bits, some of them a byte late. Reads 65 bytes. `owed` is the
/// continuations that the chunk before left to this one, and then what this one leaves. With `COUNT`, `n`
/// grows by the chunk's continuations and by its leads of four bytes.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn chunk<const COUNT: bool>(p: *const u8, pair: __m512i, owed: &mut u64, n: &mut [u64; 2]) -> u64 {
    unsafe {
        let (v0, v1) = (_mm512_loadu_si512(p.cast()), _mm512_loadu_si512(p.add(1).cast()));
        let high = _mm512_movepi8_mask(v0);
        // ASCII after a character that was whole: most chunks of most texts that have any.
        if high | *owed == 0 { return 0; }
        let b = |x: u8| _mm512_set1_epi8(x as i8);
        let (lead, three, four) = (_mm512_cmpge_epu8_mask(v0, b(0xC0)), _mm512_cmpge_epu8_mask(v0, b(0xE0)), _mm512_cmpge_epu8_mask(v0, b(0xF0)));
        let must = lead << 1 | three << 2 | four << 3 | *owed;
        *owed = lead >> 63 | three >> 62 | four >> 61;
        // Right for a byte after the lead that is a continuation; one that is not is the masks' matter.
        let wrong = _mm512_movepi8_mask(_mm512_add_epi8(_mm512_permutexvar_epi8(v0, pair), v1));
        if COUNT { n[0] += (high & !lead).count_ones() as u64; n[1] += four.count_ones() as u64; }
        must ^ (high & !lead) | wrong & lead
    }
}

/// Whether the bytes are UTF-8, and with `COUNT` their continuations and their leads of four bytes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,popcnt")]
unsafe fn pass<const COUNT: bool>(bytes: &[u8]) -> (bool, [u64; 2]) {
    unsafe {
        let pair = _mm512_loadu_si512(PAIR.as_ptr().cast());
        let (mut bad, mut owed, mut at, mut n) = (0u64, 0u64, 0, [0u64; 2]);
        while at + 65 <= bytes.len() { bad |= chunk::<COUNT>(bytes.as_ptr().add(at), pair, &mut owed, &mut n); at += 64; }
        // The end, 64 bytes at most, with zeros after it: a character cut short has a zero where it wants a
        // continuation, or it owes one after the last chunk. The zeros are counted as nothing.
        let mut end = [0u8; 65];
        end[..bytes.len() - at].copy_from_slice(&bytes[at..]);
        bad |= chunk::<COUNT>(end.as_ptr(), pair, &mut owed, &mut n);
        (bad | owed == 0, n)
    }
}

/// Three 16-byte tables for checking forbidden lead/second-byte pairs over any SIMD carrier (`lut16`):
/// bit 0: `C0..=C1`, bit 1: `F5..=FF`, bit 2: `E0` + `80..=9F`, bit 3: `ED` + `A0..=BF`,
/// bit 4: `F0` + `80..=8F`, bit 5: `F4` + `90..=BF`.
const HI0: [u8; 16] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0x01,
    0,
    0x04 | 0x08,
    0x02 | 0x10 | 0x20,
];
const LO0: [u8; 16] = [
    0x01 | 0x04 | 0x10,
    0x01,
    0, 0,
    0x20,
    0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02,
    0x08 | 0x02,
    0x02, 0x02,
];
const HI1: [u8; 16] = [
    0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03,
    0x03 | 0x04 | 0x10,
    0x03 | 0x04 | 0x20,
    0x03 | 0x08 | 0x20,
    0x03 | 0x08 | 0x20,
    0x03, 0x03, 0x03, 0x03,
];

/// One 64-byte chunk over `hakmem::Lanes`: `s` has 65 bytes.
#[inline(always)]
fn chunk_lanes<I: Isa, const COUNT: bool>(
    cpu: I,
    s: &[u8],
    limits: [I::U8x64; 3],
    owed: &mut u64,
    bad: &mut u64,
    bad_vec: &mut I::U8x64,
    n: &mut [u64; 2],
) {
    let (v0, v1) = (I::U8x64::load(cpu, &s[..64]), I::U8x64::load(cpu, &s[1..65]));
    let high = v0.to_bitmask();
    if high | *owed == 0 { return; }
    let (lead, three, four) = (
        v0.cmp_ge(limits[0]).to_bitmask(),
        v0.cmp_ge(limits[1]).to_bitmask(),
        v0.cmp_ge(limits[2]).to_bitmask(),
    );
    let must = lead << 1 | three << 2 | four << 3 | *owed;
    *owed = lead >> 63 | three >> 62 | four >> 61;
    let cont = high & !lead;
    *bad |= must ^ cont;
    *bad_vec = bad_vec.or(v0.lut16_nibbles(LO0, HI0).and(v1.shr(4).lut16(HI1)));
    if COUNT {
        n[0] += cont.count_ones() as u64;
        n[1] += four.count_ones() as u64;
    }
}

/// The same pass over the byte lanes of `hakmem` (AVX2, SSE4.2, NEON), 64 bytes at a step.
#[inline(always)]
fn pass_lanes<I: Isa, const COUNT: bool>(cpu: I, bytes: &[u8]) -> (bool, [u64; 2]) {
    let limits = [I::U8x64::splat(cpu, 0xC0), I::U8x64::splat(cpu, 0xE0), I::U8x64::splat(cpu, 0xF0)];
    let (mut bad, mut owed, mut at, mut n) = (0u64, 0u64, 0usize, [0u64; 2]);
    let mut bad_vec = I::U8x64::zero(cpu);

    while at + 65 <= bytes.len() {
        chunk_lanes::<I, COUNT>(cpu, &bytes[at..at + 65], limits, &mut owed, &mut bad, &mut bad_vec, &mut n);
        at += 64;
    }
    let mut end = [0u8; 65];
    end[..bytes.len() - at].copy_from_slice(&bytes[at..]);
    chunk_lanes::<I, COUNT>(cpu, &end, limits, &mut owed, &mut bad, &mut bad_vec, &mut n);
    let ok = (bad | owed == 0) && bad_vec.cmp_eq(I::U8x64::zero(cpu)).to_bitmask() == !0;
    (ok, n)
}

/// Pure 64-bit SWAR pass, 8 bytes at a step, for machines without SIMD.
fn pass_swar<const COUNT: bool>(bytes: &[u8]) -> (bool, [u64; 2]) {
    const HI: u64 = 0x8080_8080_8080_8080;
    const LO: u64 = 0x0101_0101_0101_0101;
    let sum8 = |x: u64| -> u64 {
        let w = (x & 0x00FF_00FF_00FF_00FF) + ((x >> 8) & 0x00FF_00FF_00FF_00FF);
        w.wrapping_mul(0x0001_0001_0001_0001) >> 48
    };
    let step = |w: u64, w1: u64, owed: &mut u64, acc0: &mut u64, acc1: &mut u64| -> u64 {
        let high = w & HI;
        if high | *owed == 0 { return 0; }
        let b6 = (w << 1) & HI;
        let lead = high & b6;
        let cont = high & !b6;
        let three = lead & (w << 2);
        let four = three & (w << 3);
        let must = (lead << 8) | (three << 16) | (four << 24) | *owed;
        *owed = (lead >> 56) | (three >> 48) | (four >> 40);
        let has_zero = |x: u64| x.wrapping_sub(LO) & !x & HI;
        let eq = |x: u64, c: u8| has_zero(x ^ (c as u64 * LO));
        let bad_c0 = has_zero((w & (0xFE * LO)) ^ (0xC0 * LO));
        let bad_f5 = four & ((w & (0x0F * LO)) + (0x7B * LO));
        let v1_a0 = w1 << 2;
        let v1_90 = v1_a0 | (w1 << 3);
        let bad_pair = bad_c0
            | bad_f5
            | (eq(w, 0xE0) & !v1_a0)
            | (eq(w, 0xED) & v1_a0)
            | (eq(w, 0xF0) & !v1_90)
            | (eq(w, 0xF4) & v1_90);
        if COUNT {
            *acc0 += cont >> 7;
            *acc1 += four >> 7;
        }
        (must ^ cont) | bad_pair
    };

    let (mut bad, mut owed, mut at) = (0u64, 0u64, 0usize);
    let (mut n, mut acc0, mut acc1, mut block) = ([0u64; 2], 0u64, 0u64, 0usize);
    while at + 9 <= bytes.len() {
        if owed == 0 {
            while at + 32 <= bytes.len() {
                let w0 = u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap());
                let w1 = u64::from_le_bytes(bytes[at + 8..at + 16].try_into().unwrap());
                let w2 = u64::from_le_bytes(bytes[at + 16..at + 24].try_into().unwrap());
                let w3 = u64::from_le_bytes(bytes[at + 24..at + 32].try_into().unwrap());
                if (w0 | w1 | w2 | w3) & HI != 0 { break; }
                at += 32;
            }
            if at + 9 > bytes.len() { break; }
        }
        let w = u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap());
        let w1 = u64::from_le_bytes(bytes[at + 1..at + 9].try_into().unwrap());
        bad |= step(w, w1, &mut owed, &mut acc0, &mut acc1);
        at += 8;
        if COUNT {
            block += 1;
            if block == 255 {
                n[0] += sum8(acc0);
                n[1] += sum8(acc1);
                acc0 = 0;
                acc1 = 0;
                block = 0;
            }
        }
    }
    let mut end = [0u8; 9];
    end[..bytes.len() - at].copy_from_slice(&bytes[at..]);
    let w = u64::from_le_bytes(end[0..8].try_into().unwrap());
    let w1 = u64::from_le_bytes(end[1..9].try_into().unwrap());
    bad |= step(w, w1, &mut owed, &mut acc0, &mut acc1);
    if COUNT {
        n[0] += sum8(acc0);
        n[1] += sum8(acc1);
    }
    (bad | owed == 0, n)
}

/// Dispatch the non-AVX-512 path: SIMD via `hakmem::isa::Kernel` where available, pure SWAR otherwise.
fn pass_portable<const COUNT: bool>(bytes: &[u8]) -> (bool, [u64; 2]) {
    pass_at::<COUNT>(hakmem::isa::detect(), bytes)
}

/// The same at a level the caller names: the words of 64 bits where the level is the one with no vectors.
fn pass_at<const COUNT: bool>(level: Level, bytes: &[u8]) -> (bool, [u64; 2]) {
    struct Check<'a, const COUNT: bool>(&'a [u8]);
    impl<const COUNT: bool> Kernel for Check<'_, COUNT> {
        type Output = (bool, [u64; 2]);
        #[inline(always)]
        fn run<I: Isa>(self, cpu: I) -> (bool, [u64; 2]) { pass_lanes::<I, COUNT>(cpu, self.0) }
    }
    match level {
        Level::Portable(_) => pass_swar::<COUNT>(bytes),
        level => level.call(Check::<COUNT>(bytes)),
    }
}

#[cfg(target_arch = "x86_64")]
fn wide() -> bool { is_x86_feature_detected!("avx512vbmi") && is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("popcnt") }

/// Whether `bytes` are UTF-8, as [`core::str::from_utf8`] answers: in one pass, over AVX-512 VBMI,
/// the byte lanes of `hakmem` (AVX2, SSE4.2, NEON), or pure 64-bit SWAR.
pub fn valid(bytes: &[u8]) -> bool {
    #[cfg(target_arch = "x86_64")]
    if wide() { return unsafe { pass::<false>(bytes).0 }; }
    pass_portable::<false>(bytes).0
}

/// The bytes as a text, if they are one.
pub fn text(bytes: &[u8]) -> Option<&str> {
    // The bytes were asked just now.
    valid(bytes).then(|| unsafe { core::str::from_utf8_unchecked(bytes) })
}

/// How long a text is to those who do not count its bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Lengths {
    /// Code points: what `str::chars` gives.
    pub chars: usize,
    /// Units of UTF-16: what `str::encode_utf16` gives, and what an editor's protocol counts columns in.
    pub utf16: usize,
}

/// The lengths of `bytes` as a text, if they are one: the question of [`valid`] and two counts, in one pass.
pub fn lengths(bytes: &[u8]) -> Option<Lengths> {
    #[cfg(target_arch = "x86_64")]
    let (ok, n) = if wide() { unsafe { pass::<true>(bytes) } } else { pass_portable::<true>(bytes) };
    #[cfg(not(target_arch = "x86_64"))]
    let (ok, n) = pass_portable::<true>(bytes);
    let chars = bytes.len() - n[0] as usize;
    ok.then_some(Lengths { chars, utf16: chars + n[1] as usize })
}

/// [`valid`] at a level of the byte lanes, for the tests and the benchmarks: a machine goes by one level
/// only, and this is how the others it has are reached.
#[doc(hidden)]
pub fn valid_lanes(level: Level, bytes: &[u8]) -> bool {
    pass_at::<false>(level, bytes).0
}

/// [`lengths`] at a level of the byte lanes, as [`valid_lanes`] is of [`valid`].
#[doc(hidden)]
pub fn lengths_lanes(level: Level, bytes: &[u8]) -> Option<Lengths> {
    let (ok, n) = pass_at::<true>(level, bytes);
    let chars = bytes.len() - n[0] as usize;
    ok.then_some(Lengths { chars, utf16: chars + n[1] as usize })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn to_lengths(bytes: &[u8], (ok, n): (bool, [u64; 2])) -> Option<Lengths> {
        let chars = bytes.len() - n[0] as usize;
        ok.then_some(Lengths { chars, utf16: chars + n[1] as usize })
    }

    fn check_all_paths(b: &[u8]) {
        let want_str = core::str::from_utf8(b).ok();
        let want_len = want_str.map(|s| Lengths { chars: s.chars().count(), utf16: s.encode_utf16().count() });

        // SWAR
        assert_eq!(pass_swar::<false>(b).0, want_str.is_some(), "swar valid {b:02X?}");
        assert_eq!(to_lengths(b, pass_swar::<true>(b)), want_len, "swar lengths {b:02X?}");

        // SIMD lanes (every x86 level this machine supports)
        struct Run<'a, const COUNT: bool>(&'a [u8]);
        impl<const COUNT: bool> Kernel for Run<'_, COUNT> {
            type Output = (bool, [u64; 2]);
            #[inline(always)]
            fn run<I: Isa>(self, cpu: I) -> (bool, [u64; 2]) { pass_lanes::<I, COUNT>(cpu, self.0) }
        }
        #[cfg(target_arch = "x86_64")]
        {
            if let Some(t) = hakmem::isa::X86V2::detect() {
                assert_eq!(Level::X86V2(t).call(Run::<false>(b)).0, want_str.is_some(), "v2 valid {b:02X?}");
                assert_eq!(to_lengths(b, Level::X86V2(t).call(Run::<true>(b))), want_len, "v2 lengths {b:02X?}");
            }
            if let Some(t) = hakmem::isa::X86V3::detect() {
                assert_eq!(Level::X86V3(t).call(Run::<false>(b)).0, want_str.is_some(), "v3 valid {b:02X?}");
                assert_eq!(to_lengths(b, Level::X86V3(t).call(Run::<true>(b))), want_len, "v3 lengths {b:02X?}");
            }
        }
    }

    #[test]
    fn portable_paths_match_std_on_edges_and_corpus() {
        let edges = [0x00u8, 0x7F, 0x80, 0x8F, 0x90, 0x9F, 0xA0, 0xBF, 0xC0, 0xC2, 0xE0, 0xED, 0xF0, 0xF4, 0xF5, 0xFF];
        // Test every (a, c) pair across 8-byte SWAR and 64-byte SIMD boundaries, plus short truncations.
        for pad in [0usize, 5, 6, 7, 8, 9, 31, 32, 61, 62, 63, 64, 65] {
            let mut v = vec![b'a'; pad + 4 + 16];
            for a in 0..=255u8 {
                for &c in &edges {
                    for &d in &[0x80u8, 0xA0, 0x7F] {
                        v[pad..pad + 4].copy_from_slice(&[a, c, d, 0x80]);
                        check_all_paths(&v);
                        for len in pad + 1..=pad + 4 { check_all_paths(&v[..len]); }
                    }
                }
            }
        }
        // Exhaustive all 65536 (a, c) pairs at key alignments (SWAR boundary 7 and SIMD boundary 63).
        for pad in [0usize, 7, 63] {
            let mut v = vec![b'a'; pad + 4 + 8];
            for a in 0..=255u8 {
                for c in 0..=255u8 {
                    v[pad..pad + 4].copy_from_slice(&[a, c, 0x80, 0x80]);
                    check_all_paths(&v);
                    check_all_paths(&v[..pad + 2]);
                }
            }
        }
        // Empty, short, and long corpus files.
        for b in [&b""[..], b"a", b"\xC3\xA9", b"\xF0\x9F\x87\xA8", b"\xED\xA0\x80", b"\xC0\x80", b"\xF4\x90\x80\x80"] {
            check_all_paths(b);
        }
        for f in std::fs::read_dir("corpus").unwrap() {
            let src = std::fs::read(f.unwrap().path()).unwrap();
            check_all_paths(&src);
        }
    }
}
