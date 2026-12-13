//! How fast the words of a text are found, in gigabytes a second, beside three that find the same words:
//! ICU4X, `unicode-segmentation` and `bstr`. The first megabyte of each file. ICU4X goes twice: by the
//! rules alone, as this crate does, and as it is used, with its models for the scripts that write no
//! spaces. And how the answers compare with ICU4X by the rules: the pieces each finds, those of them that
//! are words, and the words only one of the two has.
//!
//! ```text
//! RUSTFLAGS="-C target-cpu=native" cargo run --release --example words -- corpus/*.txt
//! ```
use std::collections::BTreeSet;
use std::hint::black_box;
use std::time::Instant;

use bstr::ByteSlice;
use icu_segmenter::WordSegmenter;
use unicode_segmentation::UnicodeSegmentation;

fn best(f: &mut dyn FnMut() -> usize) -> (f64, usize) {
    let mut n = 0;
    let t = (0..7).map(|_| { let t = Instant::now(); n = black_box(f()); t.elapsed().as_secs_f64() }).fold(f64::MAX, f64::min);
    (t, n)
}

fn main() {
    let (rules, auto) = (WordSegmenter::new_for_non_complex_scripts(Default::default()), WordSegmenter::new_auto(Default::default()));
    println!("| text | zwj | zwj, the way every machine goes | zwj, words only | ICU4X rules | ICU4X | unicode-segmentation | bstr | pieces: zwj | ICU4X rules | words: zwj | ICU4X rules | only zwj | only ICU4X |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|");
    for f in std::env::args().skip(1) {
        let text = std::fs::read_to_string(&f).unwrap();
        let text = &text[..text.floor_char_boundary(1 << 20)];
        let name = std::path::Path::new(&f).file_stem().unwrap().to_string_lossy().into_owned();
        let ways: [&mut dyn FnMut() -> usize; 7] = [
            &mut || zwj::words(black_box(text)).len(),
            // The same as the first where the machine has no shorter way: every machine but one with AVX-512.
            &mut || zwj::words_portable(black_box(text)).len(),
            // Their bytes, as their count is known without a walk.
            &mut || zwj::words(black_box(text)).tokens().map(|t| t.len()).sum(),
            &mut || rules.segment_str(black_box(text)).count(),
            &mut || auto.segment_str(black_box(text)).count(),
            &mut || black_box(text).split_word_bounds().count(),
            &mut || black_box(text).as_bytes().words_with_breaks().count(),
        ];
        let speed: Vec<String> = ways.into_iter().map(|w| format!("{:.2}", text.len() as f64 / best(w).0 / 1e9)).collect();
        // Where the words start, by each: ICU4X says of a boundary whether a word ends there.
        let own = zwj::words(text);
        let ours: BTreeSet<usize> = own.tokens().map(|t| t.as_ptr() as usize - text.as_ptr() as usize).collect();
        let (mut theirs, mut pieces, mut from) = (BTreeSet::new(), 0, 0);
        for (to, kind) in rules.segment_str(text).iter_with_word_type().skip(1) {
            if kind.is_word_like() { theirs.insert(from); }
            (pieces, from) = (pieces + 1, to);
        }
        println!("| {name} | {} | {} | {pieces} | {} | {} | {} | {} |", speed.join(" | "), own.len(), ours.len(), theirs.len(), ours.difference(&theirs).count(), theirs.difference(&ours).count());
        if std::env::var_os("ZWJ_SHOW").is_some() {
            let piece = |at: usize| own.get(own.index(at)).unwrap_or("");
            for at in ours.symmetric_difference(&theirs).take(12) { println!("  {} at {at}: {:?}", if ours.contains(at) { "zwj" } else { "ICU4X" }, piece(*at)); }
        }
    }
}
