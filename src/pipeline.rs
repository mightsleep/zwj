//! The kernel over a whole text: UTF-8 in, a bitmap of cluster starts over
//! the bytes out, in one pass.
use crate::kernel::{Tables, kernel};

/// Bytes the pass reads before the text it is given.
pub const BEFORE: usize = 4;
/// Bytes the pass reads after the text it is given.
pub const AFTER: usize = 128;

/// What the pass works in: the text with room around it, where it is read
/// from a copy, and the bitmap.
#[derive(Debug, Default)]
pub struct Bufs { pub buf: Vec<u8>, pub bounds: Vec<u64> }

impl Bufs {
    /// A new bitmap for a text of `len` bytes: the caller's to keep.
    pub fn fit(&mut self, len: usize) {
        self.bounds = vec![0; len.div_ceil(64)];
    }

    /// `fit`, and the text copied into `buf` with zeros around it.
    pub fn copy(&mut self, text: &str) {
        self.fit(text.len());
        self.buf.clear();
        self.buf.extend_from_slice(&[0u8; BEFORE]);
        self.buf.extend_from_slice(text.as_bytes());
        self.buf.extend_from_slice(&[0u8; AFTER]);
    }

    /// Bytes held.
    pub fn held(&self) -> usize {
        self.buf.capacity()
    }
}

pub fn bufs(text: &str) -> Bufs {
    let mut b = Bufs::default();
    b.copy(text);
    b
}

/// The boundaries of `text`, which is in `b.buf` as [`Bufs::copy`] left it,
/// into `b.bounds`; and how many.
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512bitalg,bmi1,bmi2,popcnt,lzcnt")]
pub unsafe fn direct(k: &Tables, text: &str, b: &mut Bufs) -> usize {
    let buf = core::mem::take(&mut b.buf);
    let n = unsafe { direct_on(k, text, &buf, b) };
    b.buf = buf;
    n
}

/// [`direct`] with the text where the caller has it: `buf` is `BEFORE`
/// bytes, the text, and `AFTER` bytes. The bytes around the text are read
/// and need not be zeros: they may be the text it is a part of, whole
/// characters on both sides. Then the bit of byte 0 is not to be used,
/// and the part is to start at a code point the rules forget at.
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512bitalg,bmi1,bmi2,popcnt,lzcnt")]
pub unsafe fn direct_on(k: &Tables, text: &str, buf: &[u8], b: &mut Bufs) -> usize {
    assert!(buf.len() == BEFORE + text.len() + AFTER);
    let len = text.len();
    let chunks = len.div_ceil(64);
    unsafe { kernel(k, buf, BEFORE, chunks, &mut b.bounds) };
    // The last chunk was read to its end, past the text.
    if len % 64 != 0 { b.bounds[chunks - 1] &= (1u64 << (len % 64)) - 1; }
    b.bounds[..chunks].iter().map(|x| x.count_ones() as usize).sum()
}
