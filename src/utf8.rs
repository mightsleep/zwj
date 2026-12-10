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

#[cfg(target_arch = "x86_64")]
fn wide() -> bool { is_x86_feature_detected!("avx512vbmi") && is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("popcnt") }

/// Whether `bytes` are UTF-8, as [`core::str::from_utf8`] answers. With AVX-512 VBMI in one pass of 64 bytes
/// a step; without it, by the standard library.
pub fn valid(bytes: &[u8]) -> bool {
    #[cfg(target_arch = "x86_64")]
    if wide() { return unsafe { pass::<false>(bytes).0 }; }
    core::str::from_utf8(bytes).is_ok()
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
    if wide() {
        let (ok, n) = unsafe { pass::<true>(bytes) };
        let chars = bytes.len() - n[0] as usize;
        return ok.then_some(Lengths { chars, utf16: chars + n[1] as usize });
    }
    let s = core::str::from_utf8(bytes).ok()?;
    Some(Lengths { chars: s.chars().count(), utf16: s.encode_utf16().count() })
}
