//! The kind of every code point of a chunk, 64 bytes at once, for AVX-512 with VBMI: what the rules of the
//! words and of the wraps both start from, each with a table of its own.
//!
//! A kind is asked by the bytes as they are, and no code point is decoded. Of ASCII it is a table of 128.
//! Past ASCII a kind is a matter of the last byte once the bytes before it are known, a row of 64 kinds; a
//! text keeps to a few rows, a script has two or three, and the four it used last are kept: a code point of
//! one of them is looked up with the rest, by its last byte. A lead of three bytes whose 4096 code points
//! are all of a kind, ideographs or Hangul, needs no row; and where the 64 under a lead and the byte after
//! it are of one kind, the rest of Hangul and the kana, two leads are kept with the kinds under them. What
//! is left is told one by one by whoever asks, and its row kept for the next chunk.
use core::arch::x86_64::*;

/// The kinds of a set of rules, as the kernel reads them.
pub(crate) struct Table {
    /// The kind of an ASCII byte.
    pub ascii: &'static [u8; 128],
    /// By the low four bits of a lead of three bytes: the kind of all its 4096 code points, or `yet`.
    pub whole: &'static [u8; 16],
    /// By those bits and the low six of the byte after: the kind of the 64 under the two, or `yet`.
    pub under: &'static [u8; 1024],
    /// The row of a block of 64 code points, two bytes each, and the rows: a kind a code point.
    pub index: &'static [u8],
    pub rows: &'static [u8],
    /// The kind of a byte that starts no code point, and of a code point not told yet.
    pub none: u8,
    pub yet: u8,
}

impl Table {
    /// Where the row of a block of 64 code points starts in the rows.
    #[inline(always)]
    fn row(&self, block: usize) -> usize {
        (self.index[2 * block] as usize | (self.index[2 * block + 1] as usize) << 8) * 64
    }

    /// The kind of the code point that starts at byte `p` of a text.
    #[inline(always)]
    pub(crate) fn kind_at(&self, b: &[u8], p: usize) -> u8 {
        let x = b[p] as usize;
        let next = |i: usize| b[p + i] as usize & 0x3F;
        let c = match x {
            ..0x80 => return self.ascii[x],
            ..0xE0 => (x & 0x1F) << 6 | next(1),
            ..0xF0 => (x & 0x0F) << 12 | next(1) << 6 | next(2),
            _ => (x & 0x07) << 18 | next(1) << 12 | next(2) << 6 | next(3),
        };
        self.rows[self.row(c >> 6) + (c & 63)]
    }
}

/// A super-row kept: a pair of adjacent 64-codepoint rows (128 code points) looked up in one `vpermi2b`.
/// For two-byte code points `lead` is even (`lead & !1`) and bit 0 of the lead selects `lo` vs `hi`;
/// for three-byte code points `next` is even (`next & !1`) and bit 0 of the second byte selects `lo` vs `hi`.
#[derive(Clone, Copy)]
struct Row {
    lead: u8,
    next: u8,
    two: bool,
    lo: __m512i,
    hi: __m512i,
}

/// The table in registers, and what the text has shown so far: the rows and the leads kept.
pub(crate) struct Kinds {
    t: &'static Table,
    low: __m512i,
    high: __m512i,
    whole: __m512i,
    rows: [Row; 4],
    leads: [(u8, __m512i); 2],
}

/// The kinds of a chunk, and what of it is still to be told.
pub(crate) struct Chunk {
    /// A kind a byte: of a byte that starts no code point `none`, of a code point not told `yet`.
    pub kinds: __m512i,
    /// The code points not told, a bit at the first byte of each: whoever asks tells them one by one, by
    /// [`Table::kind_at`], and gives each to [`Kinds::keep`].
    pub left: u64,
    /// The bytes past ASCII, and of those the ones that start a code point.
    pub high: u64,
    pub lead: u64,
    /// Whether the chunk and the two bytes after it are all of the text. Of one that is not, the bytes that are.
    pub whole: bool,
    pub there: u64,
    /// Where each row and each lead kept was met in the chunk: counted only if one has to go.
    hits: [u64; 4],
    lead_hits: [u64; 2],
    new: u32,
    new_lead: bool,
}

impl Kinds {
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,bmi1,bmi2,popcnt,lzcnt")]
    pub(crate) fn new(t: &'static Table) -> Kinds {
        // SAFETY: the tables are as long as what is read of them: 64 bytes twice, and 16.
        let (low, high, whole) = unsafe { (_mm512_loadu_si512(t.ascii.as_ptr().cast()), _mm512_loadu_si512(t.ascii.as_ptr().add(64).cast()), _mm512_broadcast_i32x4(_mm_loadu_si128(t.whole.as_ptr().cast()))) };
        let none = _mm512_setzero_si512();
        Kinds { t, low, high, whole, rows: [Row { lead: 0xFF, next: 0, two: false, lo: none, hi: none }; 4], leads: [(0xFF, none); 2] }
    }

    /// The kinds of the chunk `i` of a text.
    #[inline(always)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,bmi1,bmi2,popcnt,lzcnt")]
    pub(crate) fn chunk(&self, bytes: &[u8], i: usize) -> Chunk {
        // SAFETY: every load below is of 64 bytes that are there.
        let load = |a: &[u8]| { assert!(a.len() >= 64); unsafe { _mm512_loadu_si512(a.as_ptr().cast()) } };
        let at = |c: u8| _mm512_set1_epi8(c as i8);
        let (none, yet) = (at(self.t.none), at(self.t.yet));
        // The end of the text is read as the rest of it is, but for the bytes that are not there: a read
        // under a mask asks nothing of them.
        let whole = 64 * i + 66 <= bytes.len();
        let there = |d: usize| match bytes.len().saturating_sub(64 * i + d) { 0 => 0, n if n >= 64 => !0u64, n => !0u64 >> (64 - n) };
        // SAFETY: a byte whose bit is not in the mask is not read, and those whose bit is are of the text.
        let part = |d: usize| unsafe { _mm512_maskz_loadu_epi8(there(d), bytes.as_ptr().wrapping_add(64 * i + d).cast()) };
        let (v, v1, v2) = if whole { (load(&bytes[64 * i..]), load(&bytes[64 * i + 1..]), load(&bytes[64 * i + 2..])) } else { core::hint::cold_path(); (part(0), part(1), part(2)) };
        let (mut hits, mut lead_hits, mut left) = ([0u64; 4], [0u64; 2], 0u64);
        let high = _mm512_movepi8_mask(v) as u64;
        let lead = _mm512_cmpge_epu8_mask(v, at(0xC0));
        let mut c = _mm512_permutex2var_epi8(self.low, v, self.high);
        let all = if whole { !0 } else { there(0) };
        // All ASCII, as most chunks of most texts are: the table has said it.
        if high == 0 { return Chunk { kinds: c, left: 0, high, lead: 0, whole, there: all, hits, lead_hits, new: 0, new_lead: false }; }
        c = _mm512_mask_mov_epi8(c, high, none);
        c = _mm512_mask_mov_epi8(c, lead, yet);
        let three = _mm512_cmpeq_epi8_mask(_mm512_and_si512(v, at(0xF0)), at(0xE0));
        c = _mm512_mask_shuffle_epi8(c, three, self.whole, _mm512_and_si512(v, at(0x0F)));
        // The rows are asked only where a code point has no kind yet: not of ASCII, nor of ideographs.
        if self.leads[0].0 != 0xFF && _mm512_mask_cmpeq_epi8_mask(three, c, yet) != 0 {
            for (&(x, under), n) in self.leads.iter().zip(&mut lead_hits) {
                let hit = _mm512_cmpeq_epi8_mask(v, at(x));
                c = _mm512_mask_permutexvar_epi8(c, hit, v1, under);
                *n = hit;
            }
        }
        let mut rem = _mm512_cmpeq_epi8_mask(c, yet);
        if rem != 0 {
            for (r, n) in self.rows.iter().zip(&mut hits) {
                if r.lead == 0xFF { continue; }
                // Continuation bytes (`10xxxxxx`) always have bit 6 clear, so `(prev << 6 & 0x40) | cur`
                // forms a 7-bit index (0..127) across the pair of adjacent 64-entry rows.
                let (hit, idx) = if r.two {
                    let hit = _mm512_cmpeq_epi8_mask(_mm512_and_si512(v, at(0xFE)), at(r.lead));
                    let idx = _mm512_ternarylogic_epi64::<0xEA>(_mm512_slli_epi16::<6>(v), at(0x40), v1);
                    (hit, idx)
                } else {
                    let hit = _mm512_cmpeq_epi8_mask(v, at(r.lead)) & _mm512_cmpeq_epi8_mask(_mm512_and_si512(v1, at(0xFE)), at(r.next));
                    let idx = _mm512_ternarylogic_epi64::<0xEA>(_mm512_slli_epi16::<6>(v1), at(0x40), v2);
                    (hit, idx)
                };
                c = _mm512_mask_mov_epi8(c, hit, _mm512_permutex2var_epi8(r.lo, idx, r.hi));
                *n = hit;
                rem &= !hit;
                if rem == 0 { break; }
            }
            left = rem;
        }
        Chunk { kinds: c, left, high, lead, whole, there: all, hits, lead_hits, new: 0, new_lead: false }
    }

    /// A code point that was told one by one, at byte `p` of the text: its row is kept for the chunks to
    /// come, in the place of the one this chunk used least; two a chunk at the most. Of a whole chunk only.
    #[inline(always)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,bmi1,bmi2,popcnt,lzcnt")]
    pub(crate) fn keep(&mut self, chunk: &mut Chunk, bytes: &[u8], p: usize) {
        // SAFETY: a row is 64 bytes of the table.
        let load = |a: &[u8]| { assert!(a.len() >= 64); unsafe { _mm512_loadu_si512(a.as_ptr().cast()) } };
        let (lead, next) = (bytes[p], bytes[p + 1]);
        // A code point whose 64 are of one kind is its lead's to say, whatever its last byte.
        if lead & 0xF0 == 0xE0 && self.t.under[(lead as usize & 15) << 6 | next as usize & 63] != self.t.yet {
            if !chunk.new_lead && self.leads.iter().all(|l| l.0 != lead) {
                self.leads[(chunk.lead_hits[1].count_ones() < chunk.lead_hits[0].count_ones()) as usize] = (lead, load(&self.t.under[(lead as usize & 15) << 6..]));
                chunk.new_lead = true;
            }
            return;
        }
        if chunk.new == 2 || lead >= 0xF0 { return; }
        let (lead, next, two, block) = if lead < 0xE0 {
            (lead & !1, 0, true, lead as usize & 0x1E)
        } else {
            (lead, next & !1, false, (lead as usize & 0x0F) << 6 | next as usize & 0x3E)
        };
        if self.rows.iter().any(|r| r.lead == lead && (two || r.next == next)) { return; }
        let k = (0..4).min_by_key(|&k| chunk.hits[k].count_ones()).unwrap();
        chunk.hits[k] = !0;
        self.rows[k] = Row {
            lead,
            next,
            two,
            lo: load(&self.t.rows[self.t.row(block)..]),
            hi: load(&self.t.rows[self.t.row(block + 1)..]),
        };
        chunk.new += 1;
    }
}
