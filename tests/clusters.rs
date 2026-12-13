//! The questions asked of the bitmap, each against the answer worked out
//! from the list of clusters `unicode-segmentation` gives for the same text.

use unicode_segmentation::UnicodeSegmentation;
use zwj::classify::Tables;
use zwj::ucd::{props, table_bytes};
use zwj::{Clusters, Segmenter};

/// The tables the library is built with are those of the UCD files here: the example `tables` writes them.
#[test]
fn the_tables_in_the_source_are_the_tables_of_the_ucd() {
    assert!(zwj::classify::BYTES == table_bytes(&props()), "the files of the UCD have moved under the tables: run the example `tables`");
    #[cfg(target_arch = "x86_64")]
    assert!(zwj::filter::BYTES[..] == zwj::kernel::Tables::from_classes(&Tables::from_bytes(zwj::classify::BYTES)).filter_bytes(), "run the example `tables`");
    let (major, minor, patch) = zwj::UNICODE_VERSION;
    let file = std::fs::read_to_string("ucd/GraphemeBreakProperty.txt").unwrap();
    assert_eq!(file.lines().next(), Some(format!("# GraphemeBreakProperty-{major}.{minor}.{patch}.txt").as_str()));
    // The oracle is of the same Unicode, or what it says of a new code point is no witness.
    assert_eq!(unicode_segmentation::UNICODE_VERSION, (major.into(), minor.into(), patch.into()));
}

/// The segmenter of the tests: with the kernel where it runs, and by the table where it does not, with a
/// line on stderr to say so. Every text that has a middle is passed where it lies: the copy is the old way.
fn segmenter() -> Segmenter {
    let s = Segmenter::with(Tables::from_bytes(&table_bytes(&props()))).copy_below(0).short_below(0);
    if !s.kernel() { eprintln!("by the table: no AVX-512 VBMI, VBMI2, BITALG and BMI2 here"); }
    s
}

fn check(c: &Clusters, text: &str) {
    let want: Vec<(usize, &str)> = text.grapheme_indices(true).collect();
    let starts: Vec<usize> = want.iter().map(|w| w.0).chain([text.len()]).collect();
    assert_eq!((c.len(), c.iter().len()), (want.len(), want.len()));
    assert_eq!(c.is_empty(), text.is_empty());
    assert!(c.offsets().eq(want.iter().map(|w| w.0)));
    assert!(c.iter().eq(want.iter().map(|w| w.1)));
    assert!(c.iter().rev().eq(want.iter().rev().map(|w| w.1)));
    assert!(c.into_iter().count() == want.len() && format!("{c:?}") == format!("{:?}", want.iter().map(|w| w.1).collect::<Vec<_>>()));
    // From both ends by turns, two from the front to one from the back: they meet and neither goes past.
    let (mut it, mut front, mut back) = (c.iter(), Vec::new(), Vec::new());
    loop {
        let before = it.len();
        front.extend(it.next());
        front.extend(it.next());
        back.extend(it.next_back());
        if it.len() == before { break; }
    }
    assert_eq!((it.next(), it.next_back()), (None, None));
    assert!(front.iter().chain(back.iter().rev()).eq(want.iter().map(|w| &w.1)));
    for (k, &(at, s)) in want.iter().enumerate() {
        assert_eq!((c.offset(k), c.get(k)), (Some(at), Some(s)), "cluster {k}");
        assert_eq!(c.prefix(k), &text[..at]);
    }
    assert_eq!((c.offset(want.len()), c.offset(want.len() + 1), c.get(want.len())), (Some(text.len()), None, None));
    // What is said again in other words: the end, the two halves, the pieces by their bytes and by the handful.
    assert!(c.indices().eq(want.iter().copied()) && c.indices().rev().eq(want.iter().rev().copied()) && c.indices().len() == want.len());
    for n in (0..want.len() + 2).take(40).chain([want.len() / 2, usize::MAX]) {
        let at = starts[n.min(want.len())];
        assert_eq!((c.suffix(want.len().saturating_sub(n)), c.split_at(n)), (&text[at..], (&text[..at], &text[at..])), "the pieces from {n}");
        // The n-th from where an iterator is, a few on and many: from the start, and after one from each end.
        assert_eq!((c.iter().nth(n), c.indices().nth(n)), (want.get(n).map(|w| w.1), want.get(n).copied()), "the {n}th");
        let mut it = c.iter();
        (it.next(), it.next_back());
        assert_eq!((it.nth(n), it.next(), it.len()), (want.get(n.saturating_add(1)).filter(|_| n + 2 < want.len()).map(|w| w.1), want.get(n.saturating_add(2)).filter(|_| n + 3 < want.len()).map(|w| w.1), want.len().saturating_sub(n.saturating_add(4))), "the {n}th after one");
        // And the n-th again from there.
        let mut it = c.indices();
        assert_eq!((it.nth(n), it.nth(n)), (want.get(n).copied(), want.get(n.saturating_mul(2).saturating_add(1)).copied()), "the {n}th twice");
        if n < want.len() { assert_eq!(&c[n], want[n].1); }
    }
    for n in [1, 2, 3, 7, 64] {
        assert!(c.chunks(n).eq(want.chunks(n).map(|w| &text[w[0].0..w[w.len() - 1].0 + w[w.len() - 1].1.len()])), "by {n}");
    }
    for bytes in (0..text.len() + 2).step_by(text.len() / 60 + 1) {
        assert_eq!(c.prefix_bytes(bytes), &text[..*starts.iter().rfind(|&&s| s <= bytes).unwrap()], "{bytes} bytes");
    }
    // A cursor moved by so many pieces is one moved by one that many times.
    for at in (0..=text.len()).step_by(text.len() / 30 + 1) {
        for n in [0isize, 1, 2, 3, 9, 100, isize::MAX, -1, -2, -3, -9, -100, isize::MIN] {
            let by_one = (0..n.unsigned_abs().min(200)).fold(at, |at, _| if n > 0 { c.next(at).unwrap_or(at) } else { c.prev(at).unwrap_or(at) });
            let by_one = if n.unsigned_abs() > 200 { if n > 0 { text.len() } else { 0 } } else { by_one };
            if n.unsigned_abs() <= 200 || want.len() <= 100 { assert_eq!(c.step(at, n), by_one, "{n} from {at}"); }
        }
    }
    // How many start in a range of bytes: every range of a short text, and of a long one those from a few places.
    let step = text.len() / 40 + 1;
    for from in (0..=text.len()).step_by(step) {
        for to in (from..=text.len()).step_by(if text.len() < 200 { 1 } else { step }).chain([text.len()]) {
            assert_eq!(c.count_in(from..to), want.iter().filter(|w| (from..to).contains(&w.0)).count(), "count in {from}..{to}");
        }
    }
    assert_eq!((c.prefix(want.len()), c.prefix(usize::MAX)), (text, text));
    // Every byte, a boundary or not, against a search of the list.
    for at in 0..=text.len() {
        let (below, above) = (starts.iter().rposition(|&s| s <= at).unwrap(), starts.iter().position(|&s| s >= at).unwrap());
        assert_eq!(c.is_boundary(at), below == above, "byte {at}");
        assert_eq!((c.floor(at), c.ceil(at)), (starts[below], starts[above]), "around {at}");
        assert_eq!(c.next(at), starts.iter().copied().find(|&s| s > at), "next of {at}");
        assert_eq!(c.prev(at), starts.iter().copied().rfind(|&s| s < at), "prev of {at}");
        if at < text.len() { assert_eq!(c.index(at), below, "index of {at}"); }
    }
    assert!(!c.is_boundary(text.len() + 1));
    for (a, b) in [(0, 0), (1, 3), (2, 2), (3, 1), (want.len(), want.len() + 5), (want.len() + 2, want.len() + 9)] {
        let (a, b) = (a.min(starts.len() - 1), b.min(starts.len() - 1));
        if a <= b { assert_eq!(c.slice(a..b), &text[starts[a]..starts[b]], "{a}..{b}"); }
    }
}

#[test]
fn bitmap_answers_as_the_list_of_clusters() {
    let s = segmenter();
    let parts = ["word ", "e\u{301}", "🇨🇿", "👩🏽\u{200D}🚀", "क\u{94D}ष", "한", "\r\n", "สวัสดี", "\u{301}", "1\u{FE0F}\u{20E3}", "中文", "ё", "🇩"];
    let mut seed = 7u64;
    let mut rnd = move |n: u64| { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed % n };
    // Lengths on both sides of a word of the bitmap and of a kept count.
    for len in [0, 1, 5, 63, 64, 65, 300, 511, 512, 513, 2000, 4096 + 37, 9000] {
        let mut text = String::new();
        while text.len() < len { text.push_str(parts[rnd(parts.len() as u64) as usize]); }
        check(&s.clusters(&text), &text);
    }
    for text in ["", "a", "\u{301}", "🇨🇿🇩", &"x".repeat(1024), &"\u{301}".repeat(700), &"🇨".repeat(300)] { check(&s.clusters(text), text); }
}

/// A neighbour is looked for in the bitmap first, a few words of it, and the directory is asked
/// after that. A cluster longer than those words, with text on both sides and at every place in a
/// word, takes the second way.
#[test]
fn a_cluster_longer_than_the_bitmap_is_searched_is_found() {
    let s = segmenter();
    for marks in [90, 127, 128, 129, 160, 1000] {
        for pad in [0, 1, 31, 62, 63, 64, 65] {
            let text = format!("{}e{}zz{}🇨🇿.", "x".repeat(pad), "\u{301}".repeat(marks), "\u{301}".repeat(marks));
            check(&s.clusters(&text), &text);
        }
    }
}

/// The way of a machine without the kernel: the same texts, and where the kernel runs, its bitmap bit for bit.
#[test]
fn the_rules_as_a_table_answer_as_the_kernel() {
    let slow = Segmenter::with(Tables::from_bytes(&table_bytes(&props()))).portable().short_below(0);
    let fast = Some(segmenter()).filter(|s| s.kernel());
    // And the short way of each, which a text of a few hundred bytes goes where it is not told otherwise:
    // with the kernel, what its filter stops goes by the table or through the kernel by its length, and here
    // every such text goes each of the two as well.
    let short = [Segmenter::new().portable(), Segmenter::new(), Segmenter::new().table_below(0), Segmenter::new().table_below(usize::MAX)];
    // And the way without the kernel with the kernel's filter asked on it, the short way and the long.
    let filtered = [Segmenter::new().portable().filtered(), Segmenter::new().portable().filtered().short_below(0)];
    let parts = ["word ", "e\u{301}", "🇨🇿", "👩🏽\u{200D}🚀", "क\u{94D}ष", "한", "\r\n", "สวัสดี", "\u{301}", "1\u{FE0F}\u{20E3}", "中文", "ё", "🇩", "\u{600}a", "ᄀ각"];
    let mut seed = 11u64;
    let mut rnd = move |n: u64| { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed % n };
    let mut texts: Vec<String> = ["", "a", "\u{301}", "🇨🇿🇩"].map(String::from).to_vec();
    for len in [1, 5, 63, 64, 65, 300, 513, 2000, 9000] {
        let mut text = String::new();
        while text.len() < len { text.push_str(parts[rnd(parts.len() as u64) as usize]); }
        texts.push(text);
    }
    // Runs that the way without the kernel takes eight bytes a step, of every length around a step and
    // around the end of a text, alone and with what ends a run after them.
    for unit in ["a", "я", "한", "中", "aя", "a한中", "ب", "😀", "a😀", "𠀀", "🏽"] {
        for n in 0..40 {
            // After a control a mark starts a cluster; a linker with no consonant before it joins nothing.
            for end in ["", "\n", "\u{301}", "🇨🇿", "\r\n", "क\u{94D}ष", "\r\u{301}", "\t\u{93E}", "\u{85}\u{301}", "\u{2028}\u{94D}", "\u{94D}क", "👩\u{200D}👧🏽"] { texts.push(format!("{}{end}{}", unit.repeat(n), unit.repeat(n % 5))); }
        }
    }
    // Runs of ASCII that it takes 64 bytes a step, of every length around a step, with a control at every
    // place of one and at its end, and what a control changes after it.
    for n in 0..150 {
        for inner in ["", "\n", "\t", "\u{7F}", "\r", "\r\n", "\n\r"] {
            for end in ["", "\u{301}", "\n", "\r\n\u{301}", "\u{94D}क", "é\u{301}", "🇨🇿"] {
                // With more text after it, or the words are not come back to.
                for (after, tail) in [(0, ""), (70, ""), (0, "cccccccccccccccccccccccc")] { texts.push(format!("я{}{inner}{}{end}{tail}", "a".repeat(n), "b".repeat(after))); }
            }
        }
    }
    // Short texts of ASCII alone, which are told by a look a word at a time: a CR at every place of every
    // word, with its LF and without, and a byte that is not ASCII there.
    for n in 0..40 {
        for at in 0..=n {
            for inner in ["\r\n", "\r", "\n", "é", "\u{7F}"] { texts.push(format!("{}{inner}{}", "a".repeat(at), "b".repeat(n - at))); }
        }
    }
    // What the filter lets through after what it stops, at every place of a step of its own: a linker
    // just before the step reaches the consonant the step starts with, and a control at the end of a step
    // let through keeps the mark after it apart.
    for pad in 0..72 {
        for hard in ["क\u{94D}क", "\u{94D}क", "क\u{94D}\u{93C}क", "\u{85}\u{301}", "\u{2028}\u{94D}क", "\r\n\u{301}", "한\u{301}", "😀\u{200D}😀"] {
            for calm in ["ж", "中", "a", "😀"] { texts.push(format!("{}{}{hard}{}", "ж".repeat(24), "x".repeat(pad), calm.repeat(50))); texts.push(format!("{}{}{hard}{}", calm.repeat(20 + pad), "ж".repeat(pad % 7), "ж".repeat(40))); }
        }
    }
    for f in std::fs::read_dir("corpus").unwrap() { texts.push(std::fs::read_to_string(f.unwrap().path()).unwrap()); }
    for text in &texts {
        let c = slow.clusters(text);
        if text.len() < 20_000 { check(&c, text); } else { assert!(c.iter().eq(text.graphemes(true))); }
        assert_eq!(slow.count(text), c.len());
        for s in &short { assert_eq!((s.clusters(text).bits(), s.count(text)), (c.bits(), c.len())); }
        for s in &filtered { assert_eq!((s.clusters(text).bits(), s.count(text)), (c.bits(), c.len())); }
        if let Some(fast) = &fast { assert_eq!((c.bits(), c.len()), (fast.clusters(text).bits(), fast.count(text))); }
        let (from, to) = (text.len() / 3, text.len() / 2);
        let (at, part) = slow.clusters_in(text, text.floor_char_boundary(from)..text.floor_char_boundary(to));
        assert!(part.offsets().map(|o| at + o).all(|o| c.is_boundary(o)));
    }
}

#[test]
fn corpus_answers_as_the_list_of_clusters() {
    let s = segmenter();
    for f in std::fs::read_dir("corpus").into_iter().flatten().map(|e| e.unwrap().path()) {
        let text = std::fs::read_to_string(&f).unwrap();
        let text = &text[..text.floor_char_boundary(40_000)];
        check(&s.clusters(text), text);
    }
}

/// Where lines start, by the definition read a byte at a time.
fn line_starts(text: &str) -> Vec<usize> {
    let b = text.as_bytes();
    (0..b.len()).filter(|&i| i == 0 || b[i - 1] == b'\n' || b[i - 1] == b'\r' && b[i] != b'\n').collect()
}

#[test]
fn lines_start_after_their_ends() {
    let parts = ["", "a", "line", "\n", "\r\n", "\r", "\n\n", "\r\r\n", "é", "a much longer line than a chunk of sixty-four bytes can hold, to carry over one"];
    let mut seed = 5u64;
    let mut rnd = move |n: u64| { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed % n };
    for round in 0..3000 {
        let mut text = "x".repeat(round % 66);
        for _ in 0..rnd(40) { text.push_str(parts[rnd(parts.len() as u64) as usize]); }
        let lines = zwj::lines(&text);
        assert!(lines.offsets().eq(line_starts(&text)), "{text:?}");
        assert_eq!(lines.len(), line_starts(&text).len());
        // With no CR that stands alone they are the lines of the standard library.
        if !text.replace("\r\n", "").contains('\r') {
            assert!(lines.iter().map(|l| l.strip_suffix('\n').map_or(l, |l| l.strip_suffix('\r').unwrap_or(l))).eq(text.lines()), "{text:?}");
        }
        for (k, at) in line_starts(&text).into_iter().enumerate() {
            assert_eq!((lines.offset(k), lines.index(at), lines.floor(at)), (Some(at), k, at));
        }
    }
    for text in ["", "\n", "\r", "\r\n", "a", &"\r".repeat(64), &"\r\n".repeat(64), &format!("{}\r\n", "x".repeat(63)), &format!("{}\r", "x".repeat(127))] {
        assert!(zwj::lines(text).offsets().eq(line_starts(text)), "{text:?}");
    }
}

/// A part of a text has the clusters the whole has, from a pass that starts
/// near the part: every text of the tests above, and runs of what the rules
/// remember through, at ranges of every kind.
#[test]
fn a_part_has_the_clusters_of_the_whole() {
    let s = segmenter();
    let parts = ["word ", "e\u{301}", "🇨🇿", "👩🏽\u{200D}🚀", "क\u{94D}ष", "क\u{94D}\u{200D}\u{93C}ष", "한", "ᄀ", "\r\n", "\r", "สวัสดี", "\u{301}", "\u{200D}", "1\u{FE0F}\u{20E3}", "中文", "🇩", "\u{600}", "❤\u{FE0F}", "🧑\u{200D}"];
    let mut seed = 11u64;
    let mut rnd = move |n: u64| { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; (seed % n) as usize };
    let mut texts: Vec<String> = ["", "a", "\u{301}", "🇨🇿🇩"].map(String::from).to_vec();
    texts.extend([format!("ab{}c", "🇨".repeat(301)), format!("👩{}\u{200D}🚀", "\u{301}".repeat(200)), format!("क{}\u{94D}{}ष", "\u{93C}".repeat(90), "\u{200D}".repeat(90)), "\u{600}".repeat(150) + "a"]);
    for len in [40, 300, 3000, 9000] {
        for _ in 0..12 {
            let mut text = String::new();
            // Mostly a few kinds, so that runs of one kind get long.
            let few: Vec<usize> = (0..3).map(|_| rnd(parts.len() as u64)).collect();
            while text.len() < len { text.push_str(parts[if rnd(4) == 0 { rnd(parts.len() as u64) } else { few[rnd(3)] }]); }
            texts.push(text);
        }
    }
    texts.extend(std::fs::read_dir("corpus").into_iter().flatten().map(|e| std::fs::read_to_string(e.unwrap().path()).unwrap()));
    let mut asked = 0;
    for text in &texts {
        let whole = s.clusters(text);
        let n = text.len();
        let mut ranges: Vec<(usize, usize)> = (0..=n.min(70)).flat_map(|a| [(a, a), (a, (a + 1).min(n)), (a, (a + 67).min(n)), (a, n)]).collect();
        ranges.extend((0..400).map(|_| { let a = rnd(n as u64 + 1); let most = [1, 8, 200, 5000][rnd(4)]; (a, (a + rnd(most)).min(n)) }));
        for (a, b) in ranges {
            let (start, part) = s.clusters_in(text, a..b);
            let end = start + part.text().len();
            assert_eq!((start, end), (whole.floor(a), whole.ceil(b).max(whole.floor(a))), "{a}..{b} of {n} bytes");
            assert!(std::ptr::eq(part.text(), &text[start..end]));
            assert!(part.offsets().map(|i| i + start).eq(whole.offsets().skip_while(|&i| i < start).take_while(|&i| i < end)), "{a}..{b} of {n} bytes");
            asked += 1;
        }
    }
    assert!(asked > 20_000);
}

/// A text is passed where it lies but for its ends: whatever stands at the
/// ends, and wherever the middle is entered and left, the clusters are the
/// ones of `unicode-segmentation`.
#[test]
fn a_text_passed_where_it_lies_has_its_clusters() {
    let s = segmenter();
    let ends = ["", "a", "ab", "abc", "abcd", "abcde", "\r", "\r\n", "\u{301}", "🇨", "🇨🇿", "🇨🇿🇩", "👩", "👩\u{200D}", "👩\u{301}\u{200D}", "\u{200D}", "क\u{94D}", "क\u{94D}\u{200D}", "\u{600}", "ᄀ", "가", "🚀", "é"];
    let middles = ["word ", "🇨", "\u{301}", "🚀\u{200D}", "क\u{94D}", "한", "中", "a\u{301}🇨🇿"];
    let mut n = 0;
    for a in ends { for b in ends { for c in ends { for m in middles {
        // Around a middle of a kind: the ends, doubled so that one stands where the pass enters or leaves.
        for pad in [0, 61, 126] {
            let text = format!("{a}{b}{}{c}{}{b}{c}{a}", m.repeat(400 / m.len()), "x".repeat(pad));
            let c = s.clusters(&text);
            assert!(c.offsets().eq(text.grapheme_indices(true).map(|g| g.0)), "{text:?}");
            n += 1;
        }
    } } } }
    assert!(n > 200_000);
    // From a copy, as short texts are by default.
    let copying = s.copy_below(usize::MAX);
    for text in ["", "a", "e\u{301}🇨🇿!", &"क\u{94D}ष 👩\u{200D}🚀 ".repeat(40)] { check(&copying.clusters(text), text); }
    let s = copying.copy_below(0);
    // Nowhere to enter, nowhere to leave.
    for text in ["\u{301}".repeat(400), "🇨".repeat(200), format!("abcd{}", "\u{200D}".repeat(300)), format!("{}abcd", "🇨".repeat(301))] { check(&s.clusters(&text), &text); }
}

/// One segmenter, many threads: the arrays it keeps are one caller's at a
/// time, and the others work in their own.
#[test]
fn threads_share_a_segmenter() {
    let s = segmenter();
    let texts: Vec<String> = ["word e\u{301} ", "👩🏽\u{200D}🚀🇨🇿", "क\u{94D}ष 한 ", "中文 สวัสดี "].iter().enumerate().map(|(i, p)| p.repeat(900 + 700 * i)).collect();
    std::thread::scope(|scope| {
        for text in &texts {
            let s = &s;
            scope.spawn(move || {
                let want: Vec<usize> = text.grapheme_indices(true).map(|g| g.0).collect();
                for round in 0..300 {
                    let part = &text[..text.floor_char_boundary(text.len().saturating_sub(37 * round))];
                    assert!(s.clusters(part).offsets().eq(want.iter().copied().take_while(|&i| i < part.len())));
                }
            });
        }
    });
}

/// Code points and units of UTF-16, against the standard library's walk.
#[test]
fn code_points_and_units_of_utf16_are_where_the_walk_finds_them() {
    let mut texts: Vec<String> = ["", "a", "é", "한", "😀", "a😀", "😀a", "naïve 🇨🇿"].map(String::from).to_vec();
    // A code point of every length at every place of a chunk and across its end.
    for pad in 0..70 {
        for unit in ["é", "한", "😀", "😀😀é"] { texts.push(format!("{}{unit}{}", "a".repeat(pad), "b".repeat(pad % 3))); }
    }
    for f in std::fs::read_dir("corpus").into_iter().flatten() {
        let text = std::fs::read_to_string(f.unwrap().path()).unwrap();
        texts.push(text[..text.floor_char_boundary(5000)].to_string());
    }
    for text in &texts {
        let want: Vec<(usize, &str)> = text.char_indices().map(|(i, c)| (i, &text[i..i + c.len_utf8()])).collect();
        let chars = zwj::chars(text);
        assert!(chars.len() == want.len() && chars.iter().eq(want.iter().map(|w| w.1)) && chars.offsets().eq(want.iter().map(|w| w.0)));
        for (k, &(at, c)) in want.iter().enumerate() {
            assert_eq!((chars.offset(k), chars.get(k), chars.index(at + c.len() - 1), chars.count_in(0..at)), (Some(at), Some(c), k, k));
        }
        let units = zwj::utf16(text);
        assert_eq!((units.len(), units.at(text.len()), units.byte(units.len()), units.byte(units.len() + 1)), (text.encode_utf16().count(), units.len(), Some(text.len()), None));
        let mut before = 0;
        for (i, c) in text.char_indices() {
            for inside in 0..c.len_utf8() { assert_eq!(units.at(i + inside), before, "units before byte {}", i + inside); }
            for unit in 0..c.len_utf16() { assert_eq!(units.byte(before + unit), Some(i), "byte of unit {}", before + unit); }
            before += c.len_utf16();
        }
        assert!(!format!("{units:?}").is_empty());
    }
}

/// A short text the filter stops late: the table goes from the code point before the stop and not from the
/// start of the text, so what is before the stop is of every class, after every head that the filter lets
/// through, a CR before an LF among them; and the parts of the corpus that are short.
#[test]
fn a_short_text_stopped_late_has_its_clusters() {
    let p = props();
    let s = Segmenter::with(Tables::from_bytes(&table_bytes(&p)));
    let same = |text: &str| assert!(s.clusters(text).offsets().eq(text.grapheme_indices(true).map(|w| w.0)), "{:?}", text.chars().map(|c| format!("{:04X}", c as u32)).collect::<Vec<_>>());
    let one: Vec<char> = zwj::ucd::classes(&p).iter().map(|&class| (0x80..0x110000).filter_map(char::from_u32).find(|&c| p[c as usize] == class).unwrap_or('a')).chain(['a', '\r', '\n', '\u{1F469}', '\u{915}']).collect();
    let heads = ["", "a", "\r", "a\r", "\r\n", "plain words, and more of them than a chunk of sixty-four bytes can hold: ", "Příliš žluťoučký kůň úpěl ďábelské ódy, a pak ještě jednou a potřetí: "];
    for head in heads {
        for &x in &one {
            for &y in &one {
                for &z in &one {
                    same(&format!("{head}{x}{y}{z} and a tail"));
                }
            }
        }
    }
    for f in std::fs::read_dir("corpus").into_iter().flatten().map(|e| e.unwrap().path()) {
        let text = std::fs::read_to_string(&f).unwrap();
        let text = &text[..text.floor_char_boundary(60_000)];
        for (n, at) in (0..text.len()).step_by(37).enumerate() {
            let (from, len) = (text.ceil_char_boundary(at), 20 + 59 * n % 230);
            same(&text[from..text.floor_char_boundary((from + len).min(text.len()))]);
        }
    }
}

/// The two Arabic leads whose intervals reach over the digits and the comma: every two of their code points
/// by turns, a line of each, so that a chunk has many that the filter stops and the kernel asks again by
/// the bytes which of them it stopped for something. The short way, the long, and the way without the kernel.
#[test]
fn arabic_digits_among_marks_are_told_from_them() {
    let (long, short) = (segmenter(), Segmenter::with(Tables::from_bytes(&table_bytes(&props()))));
    let all: Vec<char> = (0x600..0x680).filter_map(char::from_u32).collect();
    let mut text = String::new();
    for &a in &all {
        for &b in &all {
            for _ in 0..6 { text.push(a); text.push(b); }
            text.push_str(" \u{661}\u{662}\u{663}\u{60c} ");
        }
        text.push('\n');
    }
    assert!(long.clusters(&text).offsets().eq(text.grapheme_indices(true).map(|w| w.0)));
    // And by the table with the filter of a machine without the kernel, which tells them by a compare.
    let filtered = Segmenter::with(Tables::from_bytes(&table_bytes(&props()))).portable().filtered().short_below(0);
    assert!(filtered.clusters(&text).offsets().eq(text.grapheme_indices(true).map(|w| w.0)));
    for line in text.lines() {
        for part in line.as_bytes().chunks(240) {
            let part = std::str::from_utf8(part).unwrap_or_else(|e| std::str::from_utf8(&part[..e.valid_up_to()]).unwrap());
            assert!(short.clusters(part).offsets().eq(part.grapheme_indices(true).map(|w| w.0)), "{part:?}");
        }
    }
}
