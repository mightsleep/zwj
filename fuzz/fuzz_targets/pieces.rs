//! What is asked of the pieces of a text, against a list of where they start that was made another way. The
//! clusters by `unicode-segmentation`, the lines by a walk of the bytes, the code points by the standard
//! library: each list is asked what the bitmap is asked, at every byte and for every piece, and the two are
//! to say the same. Then the clusters of a part of the text against those of the whole.
//!
//! The first bytes of the input are what to ask: two places, a count of steps, and how many times over
//! the text is to stand, which is how a text gets long enough for the directory. The rest is the text.
#![no_main]

use libfuzzer_sys::fuzz_target;
use std::sync::LazyLock;
use unicode_segmentation::UnicodeSegmentation;
use zwj::{Pieces, Segmenter};

/// The ways the bitmap of clusters is kept, with the pieces and apart from them; and for the clusters of a
/// part, the way without the kernel.
static WAYS: LazyLock<[Segmenter; 3]> = LazyLock::new(|| {
    let (major, minor, patch) = zwj::UNICODE_VERSION;
    assert_eq!(unicode_segmentation::UNICODE_VERSION, (major.into(), minor.into(), patch.into()));
    [Segmenter::new(), Segmenter::new().short_below(0), Segmenter::new().portable().short_below(0)]
});

/// A text is stood over again to no more bytes than this.
const MOST: usize = 640;

/// Where lines start: at the start of a text that has a byte, after an LF, and after a CR no LF follows.
fn lines(text: &str) -> Vec<usize> {
    let b = text.as_bytes();
    (0..b.len()).filter(|&i| i == 0 || b[i - 1] == b'\n' || b[i - 1] == b'\r' && b[i] != b'\n').collect()
}

/// The pieces against the list of their starts. `a` and `b` are places in the text, `n` a count.
fn check(p: &Pieces, starts: &[usize], a: usize, b: usize, n: usize) {
    let (text, len) = (p.text(), p.text().len());
    let piece = |k: usize| &text[starts[k]..starts.get(k + 1).copied().unwrap_or(len)];
    let all: Vec<&str> = (0..starts.len()).map(piece).collect();
    assert_eq!((p.len(), p.is_empty()), (starts.len(), text.is_empty()));
    assert!(p.offsets().eq(starts.iter().copied()));
    assert!(p.iter().eq(all.iter().copied()) && p.into_iter().rev().eq(all.iter().rev().copied()));
    assert!(p.indices().eq(starts.iter().copied().zip(all.iter().copied())));
    assert!(p.indices().rev().eq(starts.iter().copied().zip(all.iter().copied()).rev()));
    assert_eq!(p.iter().len(), starts.len());

    // At every byte and at the end. `k` is how many pieces start before the byte.
    let mut k = 0;
    for at in 0..=len {
        let here = starts.get(k) == Some(&at);
        let floor = if here || at == len { at } else { starts[k - 1] };
        let ceil = if here { at } else { starts.get(k).copied().unwrap_or(len) };
        assert_eq!((p.is_boundary(at), p.floor(at), p.ceil(at)), (here || at == len, floor, ceil), "at {at}");
        let next = (at < len).then(|| starts.get(k + usize::from(here)).copied().unwrap_or(len));
        let prev = (at > 0).then(|| starts[k - 1]);
        assert_eq!((p.next(at), p.prev(at)), (next, prev), "at {at}");
        assert_eq!(p.count_in(0..at), k, "at {at}");
        assert_eq!(p.count_in(at..len), starts.len() - k, "at {at}");
        assert_eq!(p.prefix_bytes(at), &text[..floor], "at {at}");
        if at < len { assert_eq!(p.index(at), k + usize::from(here) - 1, "at {at}"); }
        // A step is that many times the next or the one before, and no more of them than there are.
        let after = k + usize::from(here);
        for steps in [1, 2, n, usize::MAX / 2] {
            let on = if at == len { len } else { starts.get(after + steps - 1).copied().unwrap_or(len) };
            let back = if k >= steps { starts[k - steps] } else { 0 };
            assert_eq!((p.step(at, steps as isize), p.step(at, -(steps as isize))), (on, back), "{steps} from {at}");
        }
        assert_eq!((p.step(at, 0), p.step(at, isize::MIN)), (at, 0));
        k += usize::from(here);
    }

    // For every piece, the one after the last, and one further on.
    for k in 0..starts.len() + 2 {
        let at = starts.get(k).copied().unwrap_or(len);
        assert_eq!(p.offset(k), (k <= starts.len()).then_some(at), "piece {k}");
        assert_eq!(p.get(k), all.get(k).copied(), "piece {k}");
        if k < starts.len() { assert_eq!(&p[k], all[k]); }
        assert_eq!((p.prefix(k), p.split_at(k)), (&text[..at], text.split_at(at)), "piece {k}");
        assert_eq!(p.suffix(k), &text[starts.len().checked_sub(k).map_or(0, |i| starts.get(i).copied().unwrap_or(len))..]);
        assert_eq!(p.iter().nth(k), all.get(k).copied(), "piece {k}");
        // From the end it is a walk, so only the near ones are asked.
        if k < 12 { assert_eq!(p.iter().nth_back(k), starts.len().checked_sub(k + 1).map(|i| all[i]), "piece {k} from the end"); }
    }

    // What the input asks: the starts in a range of bytes, a range of pieces, and the text some pieces at a time.
    let (from, to) = (a.min(b).min(len), a.max(b).min(len));
    assert_eq!(p.count_in(from..to), starts.iter().filter(|at| (from..to).contains(at)).count(), "in {from}..{to}");
    let (i, j) = (a % (starts.len() + 2), b % (starts.len() + 2));
    let at = |k: usize| starts.get(k).copied().unwrap_or(len);
    assert_eq!(p.slice(i..j), &text[at(i).min(at(j))..at(j)], "pieces {i}..{j}");
    let mut it = p.iter();
    assert_eq!((it.nth(i), it.nth_back(j), it.len()), (all.get(i).copied(), all.len().checked_sub(i + 1 + j + 1).map(|k| all[i + 1 + k]), all.len().saturating_sub(i + j + 2)));
    assert!(p.chunks(n).eq(all.chunks(n).map(|c| &text[c[0].as_ptr() as usize - text.as_ptr() as usize..][..c.iter().map(|s| s.len()).sum()])));
}

fuzz_target!(|bytes: &[u8]| {
    let Some((ask, rest)) = bytes.split_first_chunk::<6>() else { return };
    let (a, b) = (usize::from(u16::from_le_bytes([ask[0], ask[1]])), usize::from(u16::from_le_bytes([ask[2], ask[3]])));
    let (n, text) = (1 + usize::from(ask[4]), String::from_utf8_lossy(rest));
    // Past a few hundred bytes the directory answers; much past that nothing new is asked.
    let text = text.repeat((1 + usize::from(ask[5] % 8)).min(MOST / text.len().max(1)).max(1));

    check(&zwj::lines(&text), &lines(&text), a, b, n);
    check(&zwj::chars(&text), &text.char_indices().map(|(i, _)| i).collect::<Vec<_>>(), a, b, n);
    let starts: Vec<usize> = text.grapheme_indices(true).map(|(i, _)| i).collect();
    for way in &WAYS[..2] { check(&way.clusters(&text), &starts, a, b, n); }
    assert_eq!(zwj::clusters(&text).bits(), WAYS[1].clusters(&text).bits());

    // The clusters of a part: those that hold a byte of it, whole, and where the first starts.
    let (from, to) = (a.min(b).min(text.len()), a.max(b).min(text.len()));
    for (from, to) in [(from, to), (from, from), (to, to), (from, text.len()), (0, to)] {
        let floor_of = |at: usize| if at == text.len() { at } else { starts.iter().rev().find(|&&s| s <= at).copied().unwrap_or(0) };
        let (start, end) = (floor_of(from), starts.iter().find(|&&s| s >= to).copied().unwrap_or(text.len()).max(floor_of(from)));
        for way in WAYS.iter() {
            let (at, part) = way.clusters_in(&text, from..to);
            assert_eq!((at, at + part.text().len()), (start, end), "{from}..{to}");
            assert!(part.offsets().map(|i| i + at).eq(starts.iter().copied().filter(|s| (start..end).contains(s))), "{from}..{to}");
        }
    }
});
