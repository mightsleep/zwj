//! Where a line may wrap on any machine, with no vectors: five independent walks of the table running side
//! by side in one loop.
//!
//! A single walk of the rules waits on two serial chains: the next state from the state before, and the next
//! code point from the length of the one before. Fifty of the sixty-two kinds of code point leave a state
//! that is their own whatever came before, so the text is cut into five pieces at word boundaries of the
//! bitmap, each starts from the last such kind before its cut, and the five run together with nothing carried
//! between them.
//!
//! Each code point's kind comes from its bytes in one read by Volker Annuss's black magic bitboards, as
//! `clusters` does; its length in bytes comes directly from its lead byte so the next load does not wait on
//! the lookup. Where all five pieces are in ASCII, an aligned loop steps eight bytes at a time through a
//! direct byte table and backs off exponentially when the text is not ASCII.
use std::sync::OnceLock;

use super::{MARK, T, YET, ask_after, kind_at};

/// Number of parallel streams. Five fills the load pipes on Zen 5 and ARM64 without spilling on x86-64.
const N: usize = 5;

/// Shortest text the parallel walk is worth synchronizing for; shorter ones go by `walk`.
pub(super) const WORTH: usize = 640;

const MASK: u64 = 0x3F_3FFF;
const MB: u32 = 16;
const EMPTY: u8 = 0xFF;

const ASK_BIT: u16 = 0x4000;
const BRK_BIT: u16 = 0x8000;
const ST_MASK: u16 = 0x3FC0;
const HI: u64 = 0x8080_8080_8080_8080;

/// UTF-8 byte length directly from the lead byte, with no memory reads.
#[inline(always)]
fn utf8_len(lead: u8) -> usize {
    // High nibble: 0..=7 => 1, 12..=13 => 2, 14 => 3, 15 => 4.
    ((0x4322_0000_1111_1111u64 >> ((lead & 0xF0) >> 2)) & 0xF) as usize
}

/// Precomputed tables for the multi-stream walk, built once on first use.
struct Packed {
    /// Pre-shifted next state (`<< 6`) in bits 0..13, `ASK_BIT` in bit 14, `BRK_BIT` in bit 15.
    trans: Vec<u16>,
    /// Direct ASCII transitions: `ascii_trans[state << 7 | byte]`, next state pre-shifted (`<< 7`).
    ascii_trans: Vec<u16>,
    /// Whether `T.next[s << 6 | k]` is the same for every state `s`.
    is_reset: [bool; 64],
    st_h2: usize,
    st_h3: usize,
    magic: Box<[u64; 256]>,
    table: Box<[u8; 1 << MB]>,
}

static PACKED: OnceLock<Packed> = OnceLock::new();

fn packed() -> &'static Packed {
    PACKED.get_or_init(Packed::build)
}

/// Fill `bits` (of zeros) with a bit at every byte a line may wrap before.
pub(super) fn fill(s: &[u8], bits: &mut [u64]) {
    packed().run(s, bits);
}

impl Packed {
    fn build() -> Self {
        let states = T.next.len() / 64;
        let st_h2 = T.next[T.h2 as usize] as usize;
        let st_h3 = T.next[T.h3 as usize] as usize;
        let mut is_reset = [false; 64];
        for k in 0..62 {
            let target = T.next[k];
            is_reset[k] = (1..states).all(|s| T.next[s << 6 | k] == target);
        }

        let mut trans = vec![0u16; states * 64];
        for s in 0..states {
            for k in 0..64 {
                if k >= 62 {
                    // Mixed 4-byte block sentinel: always resolved in the cold path.
                    trans[s << 6 | k] = ((s as u16) << 6) | ASK_BIT;
                    continue;
                }
                let next = T.next[s << 6 | k] as u16;
                let meta = T.meta[s << 6 | k];
                let mut e = next << 6;
                if meta & 1 != 0 { e |= BRK_BIT; }
                if meta & 2 != 0 { e |= ASK_BIT; }
                // H2 and H3 are merged in the magic table; cells where they differ route through `ASK_BIT`.
                if s == st_h2 && (T.next[st_h2 << 6 | k] != T.next[st_h3 << 6 | k] || T.meta[st_h2 << 6 | k] != T.meta[st_h3 << 6 | k]) {
                    e |= ASK_BIT;
                }
                if e & ASK_BIT != 0 { e &= !BRK_BIT; }
                trans[s << 6 | k] = e;
            }
        }

        let mut ascii_trans = vec![0u16; states * 128];
        for s in 0..states {
            for b in 0..128 {
                let k = T.ascii[b] as usize;
                let e = trans[s << 6 | k];
                let next_s = (e & ST_MASK) >> 6;
                ascii_trans[s << 7 | b] = (next_s << 7) | (e & (ASK_BIT | BRK_BIT));
            }
        }

        let leads = build_leads();
        let (magic, table) = match place(&leads, &MAGIC) {
            Some(table) => (Box::new(MAGIC), table),
            None => {
                let magic = search(&leads);
                if std::env::var_os("ZWJ_MAGIC").is_some() {
                    eprintln!("const MAGIC: [u64; 256] = {magic:#x?};");
                }
                let table = place(&leads, &magic).unwrap();
                (magic, table)
            }
        };

        Self { trans, ascii_trans, is_reset, st_h2, st_h3, magic, table }
    }

    /// Distinguish `st_h2` from `st_h3` by walking back past any marks to the Hangul syllable.
    #[cold]
    fn recover_hangul(&self, s: &[u8], p: usize) -> usize {
        let mut q = p;
        while q > 0 {
            q -= 1;
            while s[q] & 0xC0 == 0x80 { q -= 1; }
            let k = kind_at(s, q).0;
            if T.flags[k as usize] & MARK != 0 { continue; }
            if k == T.h3 { return self.st_h3; }
            break;
        }
        self.st_h2
    }

    /// Cold handler when `ASK_BIT` fires on `(st_shifted, p)`. Returns `(next_st_shifted, break_0_or_1)`.
    #[cold]
    #[inline(never)]
    fn resolve_cold(&self, s: &[u8], st_shifted: usize, p: usize) -> (usize, u64) {
        let mut st = st_shifted >> 6;
        if st == self.st_h2 {
            st = self.recover_hangul(s, p);
        }
        let (k, len) = kind_at(s, p);
        let e = T.trans(st, k as usize);
        let yes = if e & 0x200 != 0 {
            ask_after(s, p + len, e >> 10, k as usize) as u64
        } else {
            ((e >> 8) & 1) as u64
        };
        ((e & 0xFF) << 6, yes)
    }

    #[cold]
    #[inline(never)]
    fn ascii8_cold(&self, s: &[u8], p: usize, mut st6: usize) -> (usize, u8) {
        let mut mask = 0u8;
        for step in 0..8 {
            let (next_st, yes) = self.resolve_cold(s, st6, p + step);
            mask |= (yes as u8) << step;
            st6 = next_st;
        }
        (st6, mask)
    }

    /// Exact pre-shifted starting state at UTF-8 boundary `start` by walking back to the nearest
    /// resetting kind. Returns `None` if no resetting kind is found within 64 code points.
    fn sync_state(&self, s: &[u8], start: usize) -> Option<usize> {
        if start == 0 {
            return Some((T.start as usize) << 6);
        }
        let mut q = start;
        let mut steps = 0;
        let (mut st, mut p) = loop {
            if q == 0 { break (T.start as usize, 0); }
            if steps == 64 { return None; }
            q -= 1;
            while s[q] & 0xC0 == 0x80 { q -= 1; }
            steps += 1;
            let (k, len) = kind_at(s, q);
            if self.is_reset[k as usize] {
                break (T.next[k as usize] as usize, q + len);
            }
        };
        while p < start {
            let (k, len) = kind_at(s, p);
            st = T.next[st << 6 | k as usize] as usize;
            p += len;
        }
        Some(st << 6)
    }

    /// Exact scalar walk over `[p, end)`, returning the updated pre-shifted state.
    fn walk_range(&self, s: &[u8], bits: &mut [u64], mut p: usize, end: usize, st_shifted: usize) -> usize {
        if p >= end {
            return st_shifted;
        }
        let mut st = st_shifted >> 6;
        if st == self.st_h2 {
            st = self.recover_hangul(s, p);
        }
        while p < end {
            let (k, len) = kind_at(s, p);
            let e = T.trans(st, k as usize);
            let yes = if e & 0x200 != 0 {
                ask_after(s, p + len, e >> 10, k as usize) as u64
            } else {
                ((e >> 8) & 1) as u64
            };
            bits[p >> 6] |= yes << (p & 63);
            st = e & 0xFF;
            p += len;
        }
        st << 6
    }

    /// Sticky aligned ASCII burst: aligns each stream to an 8-byte boundary, then steps 8 ASCII bytes
    /// per stream through `ascii_trans` with a single `any_ask` check per 8*N bytes.
    #[inline(never)]
    fn ascii_burst(&self, s: &[u8], bits: &mut [u64], p: &mut [usize; N], safe_end: &[usize; N], st: &mut [usize; N]) -> usize {
        let sp = s.as_ptr();
        let mut quick_hi = 0u64;
        for i in 0..N {
            if p[i] + 16 > safe_end[i] { return 0; }
            // SAFETY: `p[i] + 16 <= safe_end[i] <= s.len() - 8`.
            quick_hi |= u64::from_le_bytes(unsafe { *(sp.add(p[i]) as *const [u8; 8]) });
        }
        if quick_hi & HI != 0 { return 0; }

        // Align every stream to an 8-byte boundary (0..=7 ASCII bytes each) so 8 break bits never
        // straddle a 64-bit word of `bits`.
        for i in 0..N {
            let rem = (8 - (p[i] & 7)) & 7;
            if rem != 0 {
                st[i] = self.walk_range(s, bits, p[i], p[i] + rem, st[i]);
                p[i] += rem;
            }
        }

        let mut min_dist = usize::MAX;
        for i in 0..N {
            if p[i] >= safe_end[i] { return 0; }
            min_dist = min_dist.min(safe_end[i] - p[i]);
        }
        let max_blocks = min_dist >> 3;
        if max_blocks == 0 { return 0; }

        let bp = bits.as_mut_ptr();
        let atrans = self.ascii_trans.as_ptr();
        let mut lp = *p;
        let mut st7 = [0usize; N];
        for i in 0..N { st7[i] = st[i] << 1; }

        let mut done = 0usize;
        while done < max_blocks {
            let mut ws = [0u64; N];
            let mut high = 0u64;
            for i in 0..N {
                // SAFETY: `done < max_blocks` keeps `lp[i] + 8 <= safe_end[i] <= s.len() - 8`.
                let w = u64::from_le_bytes(unsafe { *(sp.add(lp[i]) as *const [u8; 8]) });
                ws[i] = w;
                high |= w;
            }
            if high & HI != 0 { break; }

            let mut out8 = [0u32; N];
            let mut any_ask = 0u16;
            let mut cur_st7 = st7;
            for step in 0..8usize {
                for i in 0..N {
                    let b = ((ws[i] >> (step * 8)) & 0x7F) as usize;
                    // SAFETY: `cur_st7[i]` is `(state << 7)` for `state < states`, `b < 128`.
                    let e = unsafe { *atrans.add(cur_st7[i] | b) };
                    any_ask |= e;
                    out8[i] = (out8[i] >> 1) | ((e & BRK_BIT) as u32);
                    cur_st7[i] = (e & 0x3F80) as usize;
                }
            }
            if any_ask & ASK_BIT == 0 {
                for i in 0..N {
                    let pi = lp[i];
                    let mask = ((out8[i] >> 8) & 0xFF) as u64;
                    // SAFETY: `pi` is 8-byte aligned and `< safe_end[i] <= s.len()`, so `pi >> 6 < bits.len()`
                    // and `(pi & 63) <= 56`.
                    unsafe { *bp.add(pi >> 6) |= mask << (pi & 63); }
                    lp[i] = pi + 8;
                }
                st7 = cur_st7;
            } else {
                for i in 0..N {
                    let pi = lp[i];
                    let (ns, mask) = self.ascii8_cold(s, pi, st7[i] >> 1);
                    unsafe { *bp.add(pi >> 6) |= (mask as u64) << (pi & 63); }
                    st7[i] = ns << 1;
                    lp[i] = pi + 8;
                }
            }
            done += 1;
        }
        *p = lp;
        for i in 0..N { st[i] = st7[i] >> 1; }
        done
    }

    /// Two-pass `any_ask` decoupled black-magic loop for `steps` code points per stream.
    #[inline(never)]
    fn magic_burst(&self, s: &[u8], bits: &mut [u64], p: &mut [usize; N], st: &mut [usize; N], steps: usize) {
        let sp = s.as_ptr();
        let bp = bits.as_mut_ptr();
        let trans = self.trans.as_ptr();
        let magic = self.magic.as_ptr();
        let table = self.table.as_ptr();

        let mut lp = *p;
        let mut lst = *st;
        for _ in 0..steps {
            let mut any_ask = 0u16;
            let mut es = [0u16; N];
            let mut old_p = [0usize; N];
            for i in 0..N {
                let pi = lp[i];
                old_p[i] = pi;
                // SAFETY: caller bounds `steps <= min_i(safe_end[i] - lp[i]) / 4` and each UTF-8
                // code point is at most 4 bytes, so `pi < safe_end[i] <= s.len() - 8`.
                let w = u64::from_le_bytes(unsafe { *(sp.add(pi) as *const [u8; 8]) });
                let lead = w as u8;
                lp[i] = pi + utf8_len(lead);
                // SAFETY: `lead` is `u8` (`< 256`), `table` has `1 << MB` entries, `k < 64`,
                // and `lst[i]` is `state << 6` for `state < states`.
                let m = unsafe { *magic.add(lead as usize) };
                let k = unsafe { *table.add((((w | !MASK).wrapping_mul(m)) >> (64 - MB)) as usize) } as usize;
                let e = unsafe { *trans.add(lst[i] | k) };
                es[i] = e;
                any_ask |= e;
            }
            if any_ask & ASK_BIT == 0 {
                for i in 0..N {
                    let e = es[i];
                    let pi = old_p[i];
                    // SAFETY: `pi < safe_end[i] <= s.len()`, so `pi >> 6 < bits.len()`.
                    unsafe { *bp.add(pi >> 6) |= ((e >> 15) as u64) << (pi & 63); }
                    lst[i] = (e & ST_MASK) as usize;
                }
            } else {
                for i in 0..N {
                    let e = es[i];
                    let pi = old_p[i];
                    if e & ASK_BIT != 0 {
                        let (ns, yes) = self.resolve_cold(s, lst[i], pi);
                        unsafe { *bp.add(pi >> 6) |= yes << (pi & 63); }
                        lst[i] = ns;
                    } else {
                        unsafe { *bp.add(pi >> 6) |= ((e >> 15) as u64) << (pi & 63); }
                        lst[i] = (e & ST_MASK) as usize;
                    }
                }
            }
        }
        *p = lp;
        *st = lst;
    }

    fn run(&self, s: &[u8], bits: &mut [u64]) {
        let n = s.len();
        let stride_words = bits.len() / N;
        if stride_words < 2 || n < WORTH {
            self.walk_range(s, bits, 0, n, (T.start as usize) << 6);
            if let Some(first) = bits.first_mut() { *first |= 1; }
            return;
        }

        let mut p = [0usize; N];
        let mut end = [0usize; N];
        let mut safe_end = [0usize; N];
        let mut st = [0usize; N];

        for i in 0..N {
            let start_byte = i * stride_words * 64;
            let end_byte = if i + 1 == N { n } else { (i + 1) * stride_words * 64 };
            let mut cur = start_byte;
            while cur < end_byte && s[cur] & 0xC0 == 0x80 { cur += 1; }
            let Some(s0) = self.sync_state(s, cur) else {
                self.walk_range(s, bits, 0, n, (T.start as usize) << 6);
                if let Some(first) = bits.first_mut() { *first |= 1; }
                return;
            };
            p[i] = cur;
            end[i] = end_byte;
            safe_end[i] = end_byte.min(n - 8);
            st[i] = s0;
        }

        // Exponential backoff on the ASCII path: stays active in English and keeps quiet in other scripts.
        let mut wait = 4usize;
        loop {
            let done = self.ascii_burst(s, bits, &mut p, &safe_end, &mut st);
            if done >= 2 {
                wait = 4;
            } else if done == 0 {
                wait = (wait * 2).min(4096);
            }

            let mut min_dist = usize::MAX;
            for i in 0..N {
                if p[i] >= safe_end[i] { min_dist = 0; break; }
                min_dist = min_dist.min(safe_end[i] - p[i]);
            }
            let steps = (min_dist >> 2).min(wait);
            if steps == 0 { break; }

            self.magic_burst(s, bits, &mut p, &mut st, steps);
        }

        for i in 0..N {
            self.walk_range(s, bits, p[i], end[i], st[i]);
        }
        if let Some(first) = bits.first_mut() { *first |= 1; }
    }
}

/// Every valid `(first three bytes, kind)` pair per lead byte (with H3 merged into H2 and mixed
/// 4-byte blocks mapped to `YET`).
fn build_leads() -> Vec<Vec<(u64, u8)>> {
    let of = |cp: usize| -> u8 { T.rows[T.row(cp >> 6) + (cp & 63)] };
    (0..256)
        .map(|l| {
            let mut v = Vec::new();
            match l {
                0..0x80 => {
                    let val = T.ascii[l];
                    for c1 in 0..64usize {
                        for c2 in 0..64usize {
                            v.push((l as u64 | (c1 as u64) << 8 | (c2 as u64) << 16 | !MASK, val));
                        }
                    }
                }
                0x80..0xC2 => {}
                0xC2..0xE0 => {
                    for c1 in 0..64usize {
                        let val = of((l & 0x1F) << 6 | c1);
                        for c2 in 0..64usize {
                            v.push((l as u64 | (c1 as u64) << 8 | (c2 as u64) << 16 | !MASK, val));
                        }
                    }
                }
                0xE0..0xF0 => {
                    for c1 in 0..64usize {
                        for c2 in 0..64usize {
                            let cp = (l & 0xF) << 12 | c1 << 6 | c2;
                            if cp < 0x800 || (0xD800..0xE000).contains(&cp) { continue; }
                            v.push((l as u64 | (c1 as u64) << 8 | (c2 as u64) << 16 | !MASK, of(cp)));
                        }
                    }
                }
                0xF0..0xF5 => {
                    for c1 in 0..64usize {
                        for c2 in 0..64usize {
                            let cp = (l & 7) << 18 | c1 << 12 | c2 << 6;
                            if !(0x10000..0x110000).contains(&cp) { continue; }
                            let first = of(cp);
                            let k = if (1..64).all(|c3| of(cp | c3) == first) { first } else { YET };
                            v.push((l as u64 | (c1 as u64) << 8 | (c2 as u64) << 16 | !MASK, k));
                        }
                    }
                }
                _ => {}
            }
            v
        })
        .collect()
}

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
        if v.is_empty() { continue; }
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
        let m = best.unwrap_or_else(|| panic!("no magic for lead {l:#x} in {} slots", 1 << MB));
        for &(t, k) in v { table[(t.wrapping_mul(m) >> (64 - MB)) as usize] = k; }
        magic[l] = m;
    }
    magic
}

/// The numbers of the leads, as `search` found them for `wraps.bin`.
#[rustfmt::skip]
const MAGIC: [u64; 256] = [
    0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000,
    0x0000000000000000, 0x0000000000000001, 0x0100000000000000, 0x0100000000000000, 0x0100000000000000, 0x0100000000000000, 0x0000000000000000, 0x0000000000000000,
    0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000,
    0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000,
    0x0100000000000000, 0x0100000000000000, 0x0100000000000000, 0x0700000000000000, 0x0100000000000000, 0x0100000000000000, 0x0600000000000001, 0x0100000000000000,
    0x0100000000000000, 0x0100000000000000, 0x0500000000000000, 0x0100000000000000, 0x0100000000000000, 0x0100000000000000, 0x0100000000000000, 0x0100000000000000,
    0x0100000000000000, 0x9100000000000000, 0x3d00000000000000, 0x3b00000000000000, 0x0100000000000000, 0x4d00000000000000, 0x2f00000000000000, 0x1700000000000000,
    0x0100000000000000, 0x0d00000000000000, 0x4300000000000000, 0x0100000000000000, 0x0400000000000001, 0x0400000000000001, 0x0400000000000001, 0x9f00000000000000,
    0x0300000000000000, 0x0300000000000000, 0x0700000000000000, 0x0300000000000000, 0x0300000000000000, 0x0300000000000000, 0x0300000000000000, 0x0300000000000000,
    0x0200000000000001, 0x0200000000000001, 0x0200000000000001, 0x0200000000000001, 0x0300000000000000, 0x0200000000000001, 0x0200000000000001, 0x0200000000000001,
    0x0300000000000000, 0x0300000000000000, 0x0300000000000000, 0x0300000000000000, 0x0300000000000000, 0x0300000000000000, 0x2f00000000000000, 0x1700000000000000,
    0x0b00000000000000, 0x0b00000000000000, 0x0b00000000000000, 0x0100000000000000, 0x1f00000000000000, 0x3d00000000000000, 0x0500000000000000, 0x0500000000000000,
    0x0500000000000000, 0x1400000000000001, 0x0d00000000000000, 0x0f00000000000000, 0x0400000000000001, 0x0400000000000001, 0x0500000000000000, 0x0400000000000001,
    0x0700000000000000, 0x0c00000000000001, 0x0700000000000000, 0x0900000000000000, 0x0700000000000000, 0x0700000000000000, 0x0600000000000001, 0x0600000000000001,
    0x0200000000000001, 0x0200000000000001, 0x0200000000000001, 0x0200000000000001, 0x0200000000000001, 0x0200000000000001, 0x0200000000000001, 0x0200000000000001,
    0x0200000000000001, 0x0200000000000001, 0x0200000000000001, 0xa100000000000000, 0x0000000000000001, 0x0100000000000000, 0x0400000000000001, 0x0000000000000000,
    0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000,
    0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000,
    0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000,
    0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000,
    0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000,
    0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000,
    0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000,
    0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000,
    0x0000000000000000, 0x0000000000000000, 0x0202000000000000, 0x0100000000000000, 0x0500000000000000, 0x0500000000000000, 0x0500000000000000, 0x0500000000000000,
    0x0100000000000000, 0x0100000000000000, 0x0100000000000000, 0xdd01000000000000, 0x0000000000000000, 0x0801000000000000, 0x5d01000000000000, 0x0100000000000000,
    0x0100000000000000, 0x0100000000000000, 0x5a01000000000000, 0x0100000000000000, 0x0100000000000000, 0x0100000000000000, 0x3402000000000000, 0xd901000000000000,
    0x0401000000000000, 0x8601000000000001, 0x0100000000000000, 0x6d01000000000000, 0x2201000000000000, 0x4601000000000001, 0x0402000000000000, 0x3401000000000000,
    0x0001000400000000, 0x0001000400000000, 0x0001000400000000, 0x0401000400000000, 0x0401000400000000, 0x0600000000000001, 0x0400000000000001, 0x0600000000000001,
    0x0400000000000001, 0x0400000000000001, 0x0401000400000000, 0x2900000000000000, 0x1100000000000000, 0x6001000400000000, 0x0100000000000000, 0x0001000400000000,
    0x0401000400000000, 0x0200000000000001, 0x0100000000000000, 0x2a01000400000000, 0x0100000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000,
    0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000,
];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wraps::walk;

    #[test]
    fn the_magic_numbers_fit_the_tables() {
        assert!(packed().magic[..] == MAGIC[..], "wraps.bin moved under MAGIC: run with ZWJ_MAGIC=1");
    }

    #[test]
    fn multi_matches_walk_on_edge_cases() {
        let check = |text: &str| {
            let n = text.len().div_ceil(64);
            let (mut want, mut got) = (vec![0u64; n], vec![0u64; n]);
            walk(text.as_bytes(), &mut want);
            fill(text.as_bytes(), &mut got);
            assert_eq!(got, want, "mismatch on len {}", text.len());
        };
        // Long run of spaces (defeats sync_state 64-step cap -> fallback).
        check(&format!("a{}b", " ".repeat(2000)));
        // Hangul H2 (U+AC00) and H3 (U+AC01) followed by Jamo JT (U+11A8) and JV (U+1161)
        // placed across stream boundaries and tails.
        for pad in 0..20 {
            let prefix = "x".repeat(pad);
            let s = format!("{prefix}{}", "\u{AC00}\u{11A8}\u{AC01}\u{11A8}\u{AC00}\u{1161}\u{AC01}\u{1161}\u{AC00}\u{0301}\u{11A8}\u{AC01}\u{0301}\u{11A8}".repeat(40));
            check(&s);
        }
        // Heavy ask_after (quotes, numbers with parens/slashes, aksara) + mixed 4-byte emoji.
        for pad in 0..16 {
            let s = format!("{}{}", "a".repeat(pad), "$(1.5) \"hi\" 'a' 🇨🇿👨‍👩‍👧‍👦👍🏽 ".repeat(60));
            check(&s);
        }
        // Short texts right around WORTH.
        for len in [0, 1, 7, 63, 64, 639, 640, 641, 1024] {
            check(&"a b-c, 1.5 ".repeat(len / 11 + 1)[..len]);
        }
    }
}
