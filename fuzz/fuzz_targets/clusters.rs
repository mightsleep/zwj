//! Any bytes, three ways. Whether they are UTF-8 and how long, against the standard library. Then the
//! clusters of the text they are, or of the text they are with U+FFFD for what is wrong, by every way the
//! library has: the short way and each of its routes, the kernel from a copy, the kernel where the text
//! lies, and the way without the kernel. Each against `unicode-segmentation`, which shares no code with any
//! of them. And its code points and units of UTF-16 against the standard library's walk.
#![no_main]

use libfuzzer_sys::fuzz_target;
use std::sync::LazyLock;
use unicode_segmentation::UnicodeSegmentation;
use zwj::Segmenter;
use zwj::utf8::{Lengths, lengths, valid};

/// The ways, by name. On a machine the kernel cannot run on those with it are those without.
static WAYS: LazyLock<[(&str, Segmenter); 8]> = LazyLock::new(|| {
    // The oracle is of the same Unicode, or what it says of a new code point is no witness.
    let (major, minor, patch) = zwj::UNICODE_VERSION;
    assert_eq!(unicode_segmentation::UNICODE_VERSION, (major.into(), minor.into(), patch.into()));
    [
        ("the short way", Segmenter::new()),
        ("the short way without the kernel", Segmenter::new().portable()),
        ("the short way, through the kernel what its filter stops", Segmenter::new().table_below(0)),
        ("the short way, by the table what its filter stops", Segmenter::new().table_below(usize::MAX)),
        ("from a copy", Segmenter::new().copy_below(usize::MAX).short_below(0)),
        ("where it lies", Segmenter::new().copy_below(0).short_below(0)),
        ("without the kernel", Segmenter::new().portable().short_below(0)),
        ("without the kernel, its filter asked", Segmenter::new().portable().filtered().short_below(0)),
    ]
});

fuzz_target!(|bytes: &[u8]| {
    let std = core::str::from_utf8(bytes);
    assert_eq!(valid(bytes), std.is_ok());
    assert_eq!(lengths(bytes), std.ok().map(|s| Lengths { chars: s.chars().count(), utf16: s.encode_utf16().count() }));

    let text = String::from_utf8_lossy(bytes);
    assert!(zwj::chars(&text).iter().eq(text.char_indices().map(|(i, c)| &text[i..i + c.len_utf8()])));
    let (units, mut before) = (zwj::utf16(&text), 0);
    for (i, c) in text.char_indices() {
        assert_eq!((units.at(i), units.byte(before), units.byte(before + c.len_utf16() - 1)), (before, Some(i), Some(i)));
        before += c.len_utf16();
    }
    assert_eq!((units.len(), units.at(text.len())), (before, before));

    let want: Vec<&str> = text.graphemes(true).collect();
    for (name, way) in WAYS.iter() {
        let clusters = way.clusters(&text);
        assert!(clusters.iter().eq(want.iter().copied()), "{name}: {:?} for {:?}", clusters, want);
        assert!(clusters.iter().rev().eq(want.iter().rev().copied()), "{name}, from the end");
        assert_eq!((clusters.len(), way.count(&text)), (want.len(), want.len()), "{name}");
        assert!(clusters.indices().eq(text.grapheme_indices(true)), "{name}");
        // The clusters that start in a range of bytes the text itself gives: its first two bytes.
        let (from, to) = (usize::from(bytes.first().copied().unwrap_or(0)).min(text.len()), usize::from(bytes.get(1).copied().unwrap_or(0)).min(text.len()));
        let (from, to) = (from.min(to), from.max(to));
        assert_eq!(clusters.count_in(from..to), clusters.offsets().filter(|at| (from..to).contains(at)).count(), "{name}, in {from}..{to}");
    }
});
