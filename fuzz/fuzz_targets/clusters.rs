//! Any bytes, three ways. Whether they are UTF-8 and how long, against the standard library. Then the
//! clusters of the text they are, or of the text they are with U+FFFD for what is wrong, by every way the
//! library has: the kernel from a copy, the kernel where the text lies, and the way without the kernel. Each
//! against `unicode-segmentation`, which shares no code with any of them.
#![no_main]

use libfuzzer_sys::fuzz_target;
use std::sync::LazyLock;
use unicode_segmentation::UnicodeSegmentation;
use zwj::Segmenter;
use zwj::utf8::{Lengths, lengths, valid};

/// The ways, by name. On a machine the kernel cannot run on the first two are the third.
static WAYS: LazyLock<[(&str, Segmenter); 3]> = LazyLock::new(|| {
    // The oracle is of the same Unicode, or what it says of a new code point is no witness.
    let (major, minor, patch) = zwj::UNICODE_VERSION;
    assert_eq!(unicode_segmentation::UNICODE_VERSION, (major.into(), minor.into(), patch.into()));
    [
        ("from a copy", Segmenter::new().copy_below(usize::MAX)),
        ("where it lies", Segmenter::new().copy_below(0)),
        ("without the kernel", Segmenter::new().portable()),
    ]
});

fuzz_target!(|bytes: &[u8]| {
    let std = core::str::from_utf8(bytes);
    assert_eq!(valid(bytes), std.is_ok());
    assert_eq!(lengths(bytes), std.ok().map(|s| Lengths { chars: s.chars().count(), utf16: s.encode_utf16().count() }));

    let text = String::from_utf8_lossy(bytes);
    let want: Vec<&str> = text.graphemes(true).collect();
    for (name, way) in WAYS.iter() {
        let clusters = way.clusters(&text);
        assert!(clusters.iter().eq(want.iter().copied()), "{name}: {:?} for {:?}", clusters, want);
        assert!(clusters.iter().rev().eq(want.iter().rev().copied()), "{name}, from the end");
        assert_eq!(clusters.len(), want.len(), "{name}");
    }
});
