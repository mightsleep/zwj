//! The filter of the kernel where there is no kernel. Its four tables are a few hundred bytes that any
//! machine can ask: a code point's key has a slot of 128, the slot an owner and an interval of the next
//! byte, and a text with no code point in its interval has its boundaries at the starts of its code points.
//! `src/kernel.rs` makes the tables and says what they are; the example `tables` writes them down.

/// The lead's offset by its low six bits, whose lead a slot is, and a slot's interval of the next byte, its
/// first and its length less one: 64, 128, 128 and 128 bytes.
pub const BYTES: &[u8; 448] = include_bytes!("filter.bin");

/// The bitmap of a short text where the filter lets all of it through, which is most short texts that are
/// not ASCII: sixteen bytes a step, a lookup of 64 for the key and three of 128 for the slot. False where
/// the filter stops, and then `bounds` are not to be used; nor are the bits past the text. `bounds` come
/// in zero.
#[cfg(target_arch = "aarch64")]
pub fn calm(text: &[u8], bounds: &mut [u64; crate::pieces::FEW / 64]) -> bool {
    use core::arch::aarch64::*;
    assert!(text.len() <= crate::pieces::FEW);
    // A byte before the text and two after it are asked: the text stands among zeros.
    let mut buf = [0u8; 1 + crate::pieces::FEW + 18];
    buf[1..1 + text.len()].copy_from_slice(text);
    // SAFETY: NEON is of every aarch64 this is compiled for. The loads are of the tables, which are 448
    // bytes, and of sixteen bytes from at most three past a multiple of sixteen below the text's length.
    unsafe {
        let b = |x: u8| vdupq_n_u8(x);
        let two = |at: usize| [vld1q_u8_x4(BYTES.as_ptr().add(at)), vld1q_u8_x4(BYTES.as_ptr().add(at + 64))];
        let (g, v, lo, len) = (vld1q_u8_x4(BYTES.as_ptr()), two(64), two(192), two(320));
        let weights = vld1q_u8([1u8, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128].as_ptr());
        for at in (0..text.len()).step_by(16) {
            let p = buf.as_ptr().add(at);
            let (before, v0, v1, v2) = (vld1q_u8(p), vld1q_u8(p.add(1)), vld1q_u8(p.add(2)), vld1q_u8(p.add(3)));
            // A lead of two bytes is its own key; of three and four the byte after is added.
            let lead = vcltq_u8(v0, b(0xE0));
            let key = vqtbl4q_u8(g, vandq_u8(v0, b(63)));
            let slot = vandq_u8(vbslq_u8(lead, key, vaddq_u8(key, v1)), b(0x7F));
            let last = vbslq_u8(lead, v1, v2);
            // A lookup of 128: an index past a table of 64 is zero of it.
            let of = |t: &[uint8x16x4_t; 2]| vorrq_u8(vqtbl4q_u8(t[0], slot), vqtbl4q_u8(t[1], vsubq_u8(slot, b(64))));
            // A byte is zero where a code point may be one the rules look at: the slot is its lead's, and
            // its last byte is in the slot's interval.
            let stopped = vorrq_u8(vqsubq_u8(vsubq_u8(last, of(&lo)), of(&len)), veorq_u8(of(&v), v0));
            if vminvq_u8(stopped) == 0 { return false; }
            let crlf = vandq_u8(vceqq_u8(before, b(13)), vceqq_u8(v0, b(10)));
            let starts = vandq_u8(vbicq_u8(vcgtq_s8(vreinterpretq_s8_u8(v0), vdupq_n_s8(-65)), crlf), weights);
            let bits = vaddv_u8(vget_low_u8(starts)) as u64 | (vaddv_u8(vget_high_u8(starts)) as u64) << 8;
            bounds[at / 64] |= bits << (at % 64);
        }
    }
    true
}
