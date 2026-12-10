//! The tables of the README's benchmarks, as Markdown: every way this machine has of finding clusters and
//! every Rust segmenter at hand, on the texts given, and on a few short strings.
//!
//! ```sh
//! RUSTFLAGS="-C target-cpu=native" cargo run --release --example bench -- corpus/*.txt
//! ```
//!
//! A text passed over and over is a text the branch predictor knows by heart, so the first table is of a
//! text nobody has seen: the lines of the file in a new order, 16 MiB of it. The second is the file itself
//! again and again, which is the kinder measurement.
use bstr::ByteSlice;
use std::hint::black_box;
use std::time::Instant;
use unicode_segmentation::UnicodeSegmentation;
use zwj::Segmenter;

/// A text of the file's kind that no predictor has seen: its lines, the long ones cut, in a new order for
/// every copy, to 16 MiB.
fn new_text(text: &str) -> String {
    let mut pieces = Vec::new();
    for line in text.split_inclusive('\n') {
        let mut rest = line;
        while rest.len() > 400 { let (a, b) = rest.split_at(rest.ceil_char_boundary(200)); pieces.push(a); rest = b; }
        pieces.push(rest);
    }
    let (mut out, mut seed) = (String::with_capacity((16 << 20) + text.len()), 0x9E3779B97F4A7C15u64);
    while out.len() < 16 << 20 {
        for i in (1..pieces.len()).rev() { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; pieces.swap(i, seed as usize % (i + 1)); }
        pieces.iter().for_each(|p| out.push_str(p));
    }
    out
}

/// The least seconds of five runs of `reps` calls, a call.
fn best(reps: usize, f: &mut dyn FnMut() -> usize) -> f64 {
    (0..5).map(|_| { let t = Instant::now(); for _ in 0..reps { black_box(f()); } t.elapsed().as_secs_f64() / reps as f64 }).fold(f64::MAX, f64::min)
}

/// The counts of clusters, by every way and every library, each a name and a call.
fn ways<'a>(text: &'a str, own: &'a [(&'static str, Segmenter)], icu: &'a icu_segmenter::GraphemeClusterSegmenterBorrowed<'static>) -> Vec<(&'static str, Box<dyn FnMut() -> usize + 'a>)> {
    let mut v: Vec<(&'static str, Box<dyn FnMut() -> usize + 'a>)> = Vec::new();
    for (name, s) in own { v.push((*name, Box::new(move || s.clusters(black_box(text)).len()))); }
    v.push(("xutf", Box::new(move || xutf::graphemes_str(black_box(text)).count())));
    v.push(("fast-grapheme-segmenter", Box::new(move || fast_grapheme_segmenter::graphemes(black_box(text)).count())));
    v.push(("finl_unicode", Box::new(move || finl_unicode::grapheme_clusters::Graphemes::new(black_box(text)).count())));
    v.push(("bstr", Box::new(move || black_box(text).as_bytes().graphemes().count())));
    v.push(("unicode-segmentation", Box::new(move || black_box(text).graphemes(true).count())));
    v.push(("icu4x", Box::new(move || icu.segment_str(black_box(text)).count() - 1)));
    v
}

fn main() {
    let icu = icu_segmenter::GraphemeClusterSegmenter::new();
    // What this machine does of itself, and what a machine with less would: the table with the kernel's
    // filter asked first, and the table alone.
    let mut own = vec![("zwj", Segmenter::new())];
    if own[0].1.kernel() { own.push(("zwj, filter and table", Segmenter::new().portable().filtered())); }
    own.push(("zwj, table", Segmenter::new().portable()));
    let names = [("en", "English"), ("zh", "Chinese"), ("ru", "Russian"), ("ja", "Japanese"), ("ko", "Korean"), ("th", "Thai"), ("ar", "Arabic"), ("ta", "Tamil"), ("hi", "Hindi"), ("emoji", "emoji test")];
    let mut files: Vec<(usize, String, String)> = std::env::args().skip(1).map(|f| {
        let stem = std::path::Path::new(&f).file_stem().unwrap().to_string_lossy().to_string();
        let at = names.iter().position(|n| n.0 == stem);
        (at.unwrap_or(names.len()), at.map_or(stem, |i| names[i].1.to_string()), std::fs::read_to_string(&f).unwrap())
    }).collect();
    files.sort();
    eprintln!("the kernel runs here: {}", own[0].1.kernel());

    let head = |title: &str, first: &str, cols: &[&str]| {
        println!("\n{title}\n\n| {first} | {} |\n|---|{}", cols.join(" | "), "---|".repeat(cols.len()));
    };
    let cols: Vec<&str> = ways("", &own, &icu).iter().map(|w| w.0).collect();
    for new in [true, false] {
        head(if new { "GB/s, a text not seen before:" } else { "GB/s, the same text again and again:" }, "text", &cols);
        for (_, name, text) in &files {
            let made = if new { new_text(text) } else { text.clone() };
            let reps = if new { 1 } else { (20_000_000 / made.len()).max(1) };
            let want = made.graphemes(true).count();
            for (_, s) in &own { assert_eq!(s.clusters(&made).len(), want, "{name}"); }
            let cells: Vec<String> = ways(&made, &own, &icu).iter_mut().map(|(_, f)| format!("{:.2}", made.len() as f64 / best(reps, f) / 1e9)).collect();
            println!("| {name} | {} |", cells.join(" | "));
        }
    }

    // Short strings, where what a call costs before its first byte is most of it.
    let short = [
        ("ASCII", "hello".to_string()),
        ("ASCII", "the quick brown fox jumps over the lazy dog, and then again.".to_string()),
        ("Czech", "Příliš žluťoučký kůň".to_string()),
        ("Korean", "한국어 텍스트 짧은".to_string()),
        ("Czech", "Příliš žluťoučký kůň úpěl ďábelské ódy. ".repeat(5)),
        ("Hindi", "यह एक छोटा हिंदी वाक्य है जो परीक्षण के लिए है".to_string()),
        ("emoji with ZWJ", "👩🏽\u{200d}🚀 ok 👍🏽".to_string()),
        ("emoji with ZWJ", "👩🏽\u{200d}🚀 ok 👍🏽 fine, and 🇨🇿 too".to_string()),
        ("a flag and a mark in English", "e\u{301}🇨🇿! and a long tail of plain words that goes on for some while yet.".to_string()),
    ];
    let short_cols: Vec<&str> = ["zwj, a count alone"].into_iter().chain(cols.iter().copied()).collect();
    head("ns a call, short strings:", "string", &short_cols);
    for (name, text) in &short {
        let text = text.as_str();
        let mut all = ways(text, &own, &icu);
        all.insert(0, ("zwj, a count alone", Box::new(|| own[0].1.count(black_box(text)))));
        let cells: Vec<String> = all.iter_mut().map(|(_, f)| format!("{:.1}", 1e9 * best(200_000, f))).collect();
        println!("| {name}, {} bytes | {} |", text.len(), cells.join(" | "));
    }
}
