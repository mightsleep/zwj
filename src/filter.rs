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
pub fn real(lead: u8, next: u8) -> Option<bool> {
    TOLD.iter().find(|t| t.0 == lead).map(|&(_, a, b)| (a[0]..=a[1]).contains(&next) || (b[0]..=b[1]).contains(&next))
}

/// Whether a code point of two bytes is of the run that stands apart, the first of the two of [`TOLD`].
pub fn told(lead: u8, next: u8) -> bool {
    TOLD.iter().any(|&(l, [first, last], _)| lead == l && (first..=last).contains(&next))
}

/// Sixteen bytes of a text asked of the filter: where its code points start, a bit a byte, or nothing
/// where one of them may be a code point the rules look at. A CR LF across the first byte is told too. A
/// code point that began before the sixteen was the matter of whoever passed its lead.
///
/// # Safety
///
/// The byte before `p` and the eighteen from it are read.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub(crate) unsafe fn block(p: *const u8) -> Option<u32> {
    use core::arch::aarch64::*;
    // SAFETY: NEON is of every aarch64 this is compiled for; the tables are 448 bytes.
    unsafe {
        let b = |x: u8| vdupq_n_u8(x);
        let two = |at: usize| [vld1q_u8_x4(BYTES.as_ptr().add(at)), vld1q_u8_x4(BYTES.as_ptr().add(at + 64))];
        let (g, v) = (vld1q_u8_x4(BYTES.as_ptr()), two(64));
        let (before, v0, v1, v2) = (vld1q_u8(p.sub(1)), vld1q_u8(p), vld1q_u8(p.add(1)), vld1q_u8(p.add(2)));
        // A lead of two bytes is its own key; of three and four the byte after is added.
        let lead = vcltq_u8(v0, b(0xE0));
        let key = vqtbl4q_u8(g, vandq_u8(v0, b(63)));
        let slot = vandq_u8(vbslq_u8(lead, key, vaddq_u8(key, v1)), b(0x7F));
        // A lookup of 128: an index past a table of 64 is zero of it.
        let of = |t: &[uint8x16x4_t; 2]| vorrq_u8(vqtbl4q_u8(t[0], slot), vqtbl4q_u8(t[1], vsubq_u8(slot, b(64))));
        // A byte is zero where the slot is its lead's: only such a code point can be one the rules look
        // at, and a text of Greek or Russian or Korean has one in a block of twenty. So the intervals are
        // asked where there is one and not before: a lookup in 64 bytes is what a step is made of, three
        // in two cycles on a Neoverse-N2, and these are four of the seven.
        let other = veorq_u8(of(&v), v0);
        if vminvq_u8(other) == 0 {
            let (lo, len) = (two(192), two(320));
            let last = vbslq_u8(lead, v1, v2);
            // And zero where its last byte is in the slot's interval too.
            let stopped = vorrq_u8(vqsubq_u8(vsubq_u8(last, of(&lo)), of(&len)), other);
            if vminvq_u8(stopped) == 0 { return None; }
        }
        let crlf = vandq_u8(vceqq_u8(before, b(13)), vceqq_u8(v0, b(10)));
        let weights = vld1q_u8([1u8, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128].as_ptr());
        let starts = vandq_u8(vbicq_u8(vcgtq_s8(vreinterpretq_s8_u8(v0), vdupq_n_s8(-65)), crlf), weights);
        Some(vaddv_u8(vget_low_u8(starts)) as u32 | (vaddv_u8(vget_high_u8(starts)) as u32) << 8)
    }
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

/// Thirty-two bytes with AVX2, which looks a byte up in sixteen: a table of 64 is four such, and of 128
/// eight. An index is of a row where it is under sixteen once the row's number is taken out of it, and
/// seven bits added to it leave it so; any other goes over the top bit, and is looked up as zero.
///
/// # Safety
///
/// The byte before `p` and the thirty-four from it are read, and the machine has AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn block(p: *const u8) -> Option<u32> {
    use core::arch::x86_64::*;
    unsafe {
        let b = |x: u8| _mm256_set1_epi8(x as i8);
        let at = |d: isize| _mm256_loadu_si256(p.offset(d).cast());
        let row = |r: usize| _mm256_load_si256(ROWS.as_ptr().add(r).cast());
        let (before, v0, v1, v2) = (at(-1), at(0), at(1), at(2));
        // A lead of two bytes is its own key; of three and four the byte after is added.
        let long = _mm256_cmpeq_epi8(_mm256_max_epu8(v0, b(0xE0)), v0);
        let low = _mm256_and_si256(v0, b(63));
        let mut key = _mm256_setzero_si256();
        for r in 0..4 { key = _mm256_or_si256(key, _mm256_shuffle_epi8(row(r), _mm256_adds_epu8(_mm256_xor_si256(low, b(16 * r as u8)), b(0x70)))); }
        let slot = _mm256_and_si256(_mm256_add_epi8(key, _mm256_and_si256(v1, long)), b(0x7F));
        let last = _mm256_blendv_epi8(v1, v2, long);
        let (mut whose, mut lo, mut len) = (_mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256());
        for r in 0..8 {
            let i = _mm256_adds_epu8(_mm256_xor_si256(slot, b(16 * r as u8)), b(0x70));
            whose = _mm256_or_si256(whose, _mm256_shuffle_epi8(row(4 + r), i));
            lo = _mm256_or_si256(lo, _mm256_shuffle_epi8(row(12 + r), i));
            len = _mm256_or_si256(len, _mm256_shuffle_epi8(row(20 + r), i));
        }
        // A byte is zero where a code point may be one the rules look at.
        let stopped = _mm256_or_si256(_mm256_subs_epu8(_mm256_sub_epi8(last, lo), len), _mm256_xor_si256(whose, v0));
        if _mm256_movemask_epi8(_mm256_cmpeq_epi8(stopped, _mm256_setzero_si256())) != 0 {
            // Stopped: and for something, or for a digit that the interval of an Arabic lead reaches over.
            // All ones where the lead is such a one and the byte after it is of neither of its runs: a
            // byte is within a run where taking the run's first away leaves it no more than the run's length.
            let within = |r: [u8; 2]| { let off = _mm256_sub_epi8(v1, b(r[0])); _mm256_cmpeq_epi8(_mm256_min_epu8(off, b(r[1] - r[0])), off) };
            let idle = TOLD.iter().fold(_mm256_setzero_si256(), |m, &(l, x, y)| _mm256_or_si256(m, _mm256_andnot_si256(_mm256_or_si256(within(x), within(y)), _mm256_cmpeq_epi8(v0, b(l)))));
            if _mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_or_si256(stopped, idle), _mm256_setzero_si256())) != 0 { return None; }
        }
        let crlf = _mm256_and_si256(_mm256_cmpeq_epi8(before, b(13)), _mm256_cmpeq_epi8(v0, b(10)));
        Some(_mm256_movemask_epi8(_mm256_andnot_si256(crlf, _mm256_cmpgt_epi8(v0, b(0xBF)))) as u32)
    }
}

/// How many bytes the filter is asked of at a time.
#[cfg(target_arch = "x86_64")]
pub(crate) const STEP: usize = 32;
#[cfg(not(target_arch = "x86_64"))]
pub(crate) const STEP: usize = 16;

/// No filter on a machine that has neither.
#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
pub(crate) unsafe fn block(_: *const u8) -> Option<u32> {
    None
}

/// The bitmap of a short text where the filter lets all of it through, which is most short texts that are
/// not ASCII. Where it stops, the step it stopped at, and then `bounds` are not to be used; nor are the
/// bits past the text. `bounds` come in zero.
#[cfg(target_arch = "aarch64")]
pub fn calm(text: &[u8], bounds: &mut [u64; crate::pieces::FEW / 64]) -> Result<(), usize> {
    assert!(text.len() <= crate::pieces::FEW);
    // A byte before the text and two after it are asked: the text stands among zeros.
    let mut buf = [0u8; 1 + crate::pieces::FEW + 18];
    buf[1..1 + text.len()].copy_from_slice(text);
    for at in (0..text.len()).step_by(16) {
        // SAFETY: the copy has a byte before and eighteen after every sixteen of the text.
        let starts = unsafe { block(buf.as_ptr().add(1 + at)) };
        bounds[at / 64] |= u64::from(starts.ok_or(at)?) << (at % 64);
    }
    Ok(())
}
