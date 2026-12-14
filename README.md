# zwj

Where one character ends and the next begins (UAX #29 grapheme
clusters), found at the speed of memory in every script, not only in
ASCII. Named after the code point that makes the question hard.

```rust
let clusters = zwj::clusters("e\u{301}🇨🇿!");
assert_eq!(clusters.len(), 3);
assert_eq!(clusters.get(1), Some("🇨🇿"));
```

**What this is.** An experiment in how fast a text can be cut into
characters, and how far the tricks of JSON parsers and chess programs
go on Unicode. It is not released, it is not fit to be released, and it
is not written the way code is normally written: the comments read like
a lab notebook because the repository is one. I take the answers
seriously, with an oracle, two fuzzers and bugs planted to see them
caught. Nothing else here is a promise.

It runs on any machine and gives the same answers on each. With AVX-512
(VBMI and BITALG) and BMI2 a kernel passes the text 64 bytes a step.
Without them the rules go as a table, eight bytes a step where the text
lets them, and with AVX2 or NEON the kernel's filter is asked first and
takes most of a text that has few marks. Every trick it stands on is
listed near the end, with what each cost.

## The method

What follows is the kernel.

One pass over the bytes. No code point is decoded and no class is
written down. The output is a bitmap over the bytes with a bit at every
cluster start.

**The filter.** Most chunks of 64 bytes hold nothing the rules would
look at: no mark, no joiner, no flag, no jamo. A code point is a key,
its lead byte and for a lead of three or four bytes the byte after. A
perfect hash gives the key one of 128 slots, and a slot says one
interval of the next byte. A chunk with no code point inside its
interval has its boundaries at the starts of its code points, less the
LF of a CR LF. The filter is exact for every script and keeps no state.

**The blocks.** Where the filter fails, the slot names a block of 64
code points, a byte of properties each. The two blocks last seen are
kept in registers, a bit a code point a property, and a chunk asks a
property of all its code points with one bit shuffle. A third block in
one chunk, an emoji, or a property the lean path does not know sends
the chunk to a slower path that knows everything.

**The rules.** They are closed forms over the masks of a chunk:

- A mark takes its own boundary away.
- An Indic conjunct is an addition: a carry started at a linker runs
  through the marks after it and lands on the consonant.
- Regional indicators go by twos, which is the parity of a run.
- A pictograph after a ZWJ is another addition, through the modifiers
  before the joiner.
- A control keeps the boundary of a mark after it. A Prepend takes the
  boundary after it, by a shift over code points.
- Hangul is told by its bytes. A syllable has three phases, and a class
  starts at one and ends at one: L 0 to 0, V 1 to 1, T 2 to 2, LV 0 to
  1, LVT 0 to 2. Two neighbours are one cluster where the right one
  starts at the phase the left one ends at, or the next. All of Hangul
  but five vowels is three bytes, so the neighbour on the left is three
  bytes back. And LV from LVT is a sum of bytes: a syllable is LV where
  its number is a multiple of 28, and 4096 and 64 are both 8 modulo 28.

What a chunk hands to the next is a few bits: an open conjunct, the
parity of the flags, whether it ended in a control, a Prepend or a
jamo.

## Without the kernel

On a machine the kernel cannot run on, the rules are a table: a state
and a class give the next state and whether a cluster starts. A code
point a step, which is what every segmenter does, and it is not what
most of a text needs.

**Soft code points.** Most code points are calm: after one the machine
is in one state whatever came before, and a cluster starts at it. A
mark sticks to what is before it. A consonant starts a cluster unless a
linker reaches it. A run of these needs no machine, only the kind of
each, and the machine is asked which classes that is true of: every
pair of classes in every state, when the tables are made. A class the
answer is wrong after is not soft. A control is such.

**The kind of a code point from its bytes.** One read of a table, by a
trick of chess programs. Eight bytes from the start of a code point are
a word; the bits that do not tell its kind are set, the word is
multiplied by a number that goes with the lead byte, and the top 16
bits of the product are where the kind is. These are the black magic
bitboards of Volker Annuss, with a lead byte for a square and the bytes
after it for the pieces in the way. For the leads of three and four
bytes the numbers are made and not searched for: two bits of the number
bring the bytes after the lead together, and seven at the top move the
lead's own block to its place in the table. The table is 64 KiB for all
of Unicode.

**Eight bytes a step.** The kinds of eight bytes are a word, a byte
each. Where a cluster starts is the kernel's sum in that word: a byte
that lets a linker through is all ones, so a carry started at a linker
runs through the marks after it and into the consonant, across bytes
and from one word to the next. One multiplication gathers a bit from
every byte into the bitmap.

**A word that stops.** A byte that is not soft stops the run. As the
A/B bitboards of Bitfoot take a ray up to its first blocker, the word
is taken up to the first such byte, by `x & -x` and one subtraction,
and the machine goes on from there until the text is calm again.

**ASCII.** Sixteen bytes a step with two tests of a word and one write
to the bitmap; and after sixteen, 64 a step by whatever vectors the
machine has, through hakmem, up to the first byte that is not ASCII.
Every byte of such a run starts a cluster unless it is a CR or follows
one, so one compare a block is all that is asked.

**The kernel's filter.** The filter of the kernel is four small
tables, and a machine without the kernel can ask them too: NEON looks
a byte up in 64 with one instruction, and AVX2 in sixteen, so that a
table is four lookups or eight. Sixteen bytes a step with NEON and
thirty-two with AVX2: where no code point of them is one the rules look
at, a cluster starts at every code point, and the machine and the words
are not asked. A text the filter stops is asked less and less often,
and pays one compare a step. With AVX2 Russian, Korean and Japanese go
three times as fast as by the words, Chinese nearly so, Arabic twice;
Hindi, Tamil and Thai as before. With NEON it is a factor of two on
the first four, one and a half on Arabic, and nothing on the rest: the
numbers are under the benchmarks.

## The oracle

The rules of UAX #29 written as a machine of 13 states are the
reference. Its transition monoid has 23 elements and one group, Z2,
the parity of a run of regional indicators, which is why the rules have
closed forms at all.

- `GraphemeBreakTest.txt` of Unicode 18: 853 of 853, by the machine, by
  a formula on bitmasks of classes, and by the kernel.
- Random strings over the classes, formula against machine.
- Every code point in four places of a chunk, kernel against machine.
- Random texts built to cross chunks in the middle of a scan, and
  every pair of the hard classes at every offset in a chunk (controls,
  Prepend, Hangul, joiners, linkers), kernel against machine.
- Ten texts in ten scripts: the same clusters as `unicode-segmentation`
  on every one.
- The table against the kernel, bit for bit, on the texts and on every
  unit of text next to every hard one; and the numbers of the lookup
  against the tables they were made for.
- A fuzzer: any bytes, the kernel from a copy, the kernel where the
  text lies and the way without it, each against
  `unicode-segmentation`, and the UTF-8 pass against the standard
  library.
- A second fuzzer for what is asked of the pieces: clusters, lines
  and code points, each against a list of starts made another way,
  at every byte and for every piece; and the clusters of a part of a
  text against those of the whole.

```sh
cargo nextest run
cargo fuzz run clusters
cargo fuzz run pieces
```

## Benchmarks

A first cut. One core of a Ryzen AI 5 340 (Zen 5), `target-cpu=native`,
texts of 100 to 670 kB from Wikipedia and an emoji test file. One run
of a notebook whose clock moves: between runs a number moves by a
tenth, and by a quarter when the machine holds itself back. The
columns of a table were taken together. The example `bench` prints
these tables.

Every column counts the clusters of a text. For zwj that is
`clusters(text).len()`, the bitmap made and counted; for the others the
count of their iterator. `zwj` is the kernel. `filter and table` is
what a machine with AVX2 and no AVX-512 does, and `table` what a
machine with neither does, both run here by a segmenter told to go
without the kernel; their runs of ASCII still go by the vectors this
machine has.

A text passed over and over is a text the branch predictor knows by
heart. So first a text nobody has seen: the lines of the file in a new
order, 16 MiB of it. These are the numbers to quote, GB/s:

| text | zwj | zwj, filter and table | zwj, table | xutf | fast-grapheme-segmenter | finl_unicode | bstr | unicode-segmentation | icu4x |
|---|---|---|---|---|---|---|---|---|---|
| English | 22.76 | 17.65 | 16.74 | 12.26 | 6.20 | 0.46 | 0.19 | 1.08 | 0.25 |
| Chinese | 20.84 | 4.77 | 1.80 | 1.25 | 1.38 | 0.55 | 0.11 | 0.45 | 0.27 |
| Russian | 19.59 | 4.09 | 1.44 | 0.60 | 0.87 | 0.48 | 0.08 | 0.29 | 0.29 |
| Japanese | 19.21 | 4.10 | 1.24 | 0.82 | 0.93 | 0.66 | 0.07 | 0.27 | 0.28 |
| Korean | 18.64 | 4.04 | 1.18 | 0.51 | 0.91 | 0.36 | 0.05 | 0.17 | 0.25 |
| Thai | 11.96 | 1.93 | 1.95 | 0.99 | 1.09 | 0.52 | 0.09 | 0.35 | 0.29 |
| Arabic | 10.67 | 2.43 | 1.59 | 0.74 | 0.96 | 0.47 | 0.08 | 0.33 | 0.27 |
| Tamil | 11.05 | 1.66 | 1.68 | 0.69 | 0.78 | 0.54 | 0.08 | 0.27 | 0.32 |
| Hindi | 7.68 | 1.41 | 1.42 | 0.53 | 0.58 | 0.48 | 0.08 | 0.19 | 0.27 |
| emoji test | 3.56 | 2.62 | 2.71 | 4.00 | 2.57 | 0.45 | 0.09 | 0.69 | 0.25 |

The same text again and again, which is the kinder measurement, GB/s:

| text | zwj | zwj, filter and table | zwj, table | xutf | fast-grapheme-segmenter | finl_unicode | bstr | unicode-segmentation | icu4x |
|---|---|---|---|---|---|---|---|---|---|
| English | 25.39 | 25.84 | 25.29 | 29.23 | 9.64 | 0.46 | 0.19 | 0.97 | 0.24 |
| Chinese | 23.29 | 7.02 | 2.33 | 1.45 | 1.36 | 0.54 | 0.12 | 0.45 | 0.26 |
| Russian | 22.78 | 5.11 | 1.62 | 0.63 | 0.98 | 0.47 | 0.08 | 0.28 | 0.28 |
| Japanese | 21.71 | 4.77 | 1.44 | 0.87 | 0.97 | 0.65 | 0.07 | 0.28 | 0.28 |
| Korean | 20.19 | 4.48 | 1.31 | 0.55 | 1.01 | 0.37 | 0.05 | 0.17 | 0.25 |
| Thai | 14.65 | 2.24 | 2.26 | 1.08 | 1.10 | 0.54 | 0.09 | 0.35 | 0.29 |
| Arabic | 15.48 | 3.71 | 1.95 | 0.80 | 1.02 | 0.47 | 0.08 | 0.33 | 0.26 |
| Tamil | 12.32 | 1.88 | 1.89 | 0.74 | 0.88 | 0.57 | 0.09 | 0.28 | 0.31 |
| Hindi | 8.12 | 1.61 | 1.61 | 0.56 | 0.60 | 0.47 | 0.08 | 0.19 | 0.27 |
| emoji test | 4.39 | 3.77 | 3.57 | 5.40 | 3.88 | 0.44 | 0.09 | 0.72 | 0.24 |

Short strings, ns a call. The first column is `count`, which makes no
bitmap:

| string | zwj, a count alone | zwj | zwj, filter and table | zwj, table | xutf | fast-grapheme-segmenter | finl_unicode | bstr | unicode-segmentation | icu4x |
|---|---|---|---|---|---|---|---|---|---|---|
| ASCII, 5 bytes | 3.8 | 8.8 | 8.8 | 8.8 | 3.8 | 10.4 | 12.2 | 23.8 | 10.8 | 25.1 |
| ASCII, 60 bytes | 5.3 | 9.7 | 9.7 | 9.7 | 3.9 | 16.4 | 141.5 | 378.3 | 61.4 | 251.9 |
| Czech, 29 bytes | 12.2 | 12.0 | 41.2 | 42.2 | 52.2 | 26.7 | 46.3 | 415.9 | 122.0 | 99.8 |
| Korean, 26 bytes | 12.3 | 12.0 | 31.1 | 31.3 | 35.9 | 24.6 | 36.5 | 463.7 | 121.3 | 83.8 |
| Czech, 275 bytes | 53.0 | 51.3 | 100.1 | 233.2 | 428.9 | 192.8 | 481.3 | 3756.5 | 1043.6 | 904.8 |
| Hindi, 118 bytes | 61.5 | 59.1 | 119.1 | 102.6 | 136.6 | 70.5 | 116.7 | 1658.0 | 612.9 | 242.7 |
| emoji with ZWJ, 27 bytes | 46.7 | 45.6 | 39.3 | 39.5 | 24.7 | 22.9 | 26.7 | 262.5 | 88.3 | 61.8 |
| emoji with ZWJ, 50 bytes | 64.2 | 63.4 | 74.2 | 68.8 | 41.1 | 39.4 | 65.5 | 517.9 | 131.8 | 164.2 |
| a flag and a mark in English, 76 bytes | 46.2 | 45.8 | 38.0 | 32.4 | 18.9 | 21.4 | 165.6 | 574.0 | 108.0 | 341.2 |

Where it loses. On the emoji test file every chunk goes to the kernel's
slow path, and `xutf` is faster there. On English passed again and
again `xutf` has a shorter path for ASCII; on a new text it has not. A
short string of ASCII costs a few nanoseconds more than there, and
more again where the bitmap is made and not only the count. A short
string with an emoji or a mark pays for what the kernel makes before
its first chunk: under 32 bytes it goes by the table for that, and so
does one with only a few code points of four bytes, an emoji or two in
a line of text; `xutf` and `fast-grapheme-segmenter` are still half the
time on those.

The scripts fall into two groups. Where marks are rare, nearly every
chunk passes the filter, with the kernel or without it. In Thai,
Arabic, Tamil and Hindi a chunk in every few holds a mark: with the
kernel the cost is the branch that tells the two kinds of chunk apart,
and without it the filter stands aside and the words do the work.

### On ARM

There is no kernel here: the filter by NEON, sixteen bytes a step, and
the table. Two machines of GitHub's, which are somebody else's
machines with somebody else's neighbours: a Neoverse-N2 and a virtual
Apple M1, one run each, from the workflow `bench`. `zwj` is the filter
and the table, `table` the table alone. A text not seen before, GB/s:

| text | N2: zwj | table | xutf | M1: zwj | table | xutf |
|---|---|---|---|---|---|---|
| English | 8.91 | 8.70 | 8.13 | 10.22 | 9.74 | 8.62 |
| Chinese | 2.14 | 1.18 | 0.90 | 2.66 | 1.32 | 0.87 |
| Russian | 1.72 | 0.91 | 0.45 | 2.39 | 1.06 | 0.42 |
| Japanese | 1.66 | 0.81 | 0.59 | 2.23 | 0.93 | 0.57 |
| Korean | 1.61 | 0.77 | 0.40 | 2.11 | 0.67 | 0.30 |
| Thai | 1.23 | 1.24 | 0.81 | 1.31 | 1.37 | 0.70 |
| Arabic | 1.46 | 1.01 | 0.54 | 1.62 | 0.92 | 0.43 |
| Tamil | 1.06 | 1.06 | 0.60 | 1.22 | 0.83 | 0.45 |
| Hindi | 0.91 | 0.91 | 0.44 | 0.99 | 0.86 | 0.37 |
| emoji test | 1.61 | 1.65 | 2.41 | 1.57 | 1.57 | 2.52 |

Short strings, ns a call:

| string | N2: zwj | table | xutf | M1: zwj | table | xutf |
|---|---|---|---|---|---|---|
| ASCII, 5 bytes | 10.8 | 10.8 | 6.5 | 8.4 | 8.6 | 6.5 |
| ASCII, 60 bytes | 15.0 | 15.1 | 9.1 | 11.3 | 11.7 | 6.5 |
| Czech, 29 bytes | 43.7 | 81.5 | 88.8 | 26.4 | 74.0 | 86.8 |
| Korean, 26 bytes | 43.7 | 65.0 | 50.4 | 24.8 | 57.4 | 62.2 |
| Czech, 275 bytes | 217.8 | 391.5 | 817.5 | 148.6 | 310.2 | 821.6 |
| Hindi, 118 bytes | 215.2 | 174.1 | 225.6 | 142.5 | 127.9 | 239.3 |
| emoji with ZWJ, 27 bytes | 76.4 | 76.2 | 40.7 | 63.5 | 62.2 | 39.3 |
| emoji with ZWJ, 50 bytes | 132.7 | 123.7 | 69.0 | 115.1 | 112.4 | 67.1 |
| a flag and a mark in English, 76 bytes | 71.6 | 71.5 | 30.2 | 54.8 | 50.1 | 28.6 |

The filter is worth a factor of two where marks are rare, and nothing
where they are not, as with AVX2. English was 5.1 GB/s on both
machines until the run of ASCII was written for NEON; before that it
went through eight words of 64 bits and eight multiplications a block,
which is what a portable vector of 64 bytes comes to on a machine
whose vectors have sixteen.

Where it loses, here too: the emoji test file, by a factor of 1.5 or
1.6 to `xutf`, and a short string with an emoji or a flag by 1.6 to 2.4. A
short string of Hindi is slower with the filter than without it, by a
tenth on the M1 and a quarter on the N2: the filter is asked, stops at
the first step, and its tables were loaded for nothing.

## The API

```rust
let clusters = zwj::clusters("e\u{301}🇨🇿!");
assert_eq!(clusters.len(), 3);
assert_eq!(clusters.get(1), Some("🇨🇿"));
assert_eq!(clusters.prefix(2), "e\u{301}🇨🇿");
assert_eq!(clusters.next(0), Some(3));
assert!(clusters.iter().rev().eq(["!", "🇨🇿", "e\u{301}"]));
assert_eq!(clusters.prefix_bytes(10), "e\u{301}");     // what fits in ten bytes
assert_eq!(clusters.step(0, 2), 11);                  // a cursor two clusters on
assert_eq!(clusters.indices().nth(1), Some((3, "🇨🇿")));

let lines = zwj::lines("one\r\ntwo\nthree");
assert_eq!((lines.len(), lines.get(1)), (3, Some("two\n")));

// Where a cursor is, as an editor says it: the line, and the clusters of the line before it.
let (text, cursor) = ("one\ne\u{301}🇨🇿!", 15);
let (lines, clusters) = (zwj::lines(text), zwj::clusters(text));
assert_eq!((lines.index(cursor), clusters.count_in(lines.floor(cursor)..cursor)), (1, 2));

let chars = zwj::chars("naïve 🇨🇿");
assert_eq!((chars.len(), chars.get(2)), (8, Some("ï")));
let units = zwj::utf16("a🇨🇿b");
assert_eq!((units.at(9), units.byte(5)), (5, Some(9)));

assert!(zwj::utf8::valid("🇨🇿".as_bytes()));
```

`Pieces` is a text cut by a bitmap, with rank and select over it:
counting, the nth piece, the piece at a byte, the boundary before or
after one or many, a prefix or a suffix of so many pieces, the most
pieces that fit in so many bytes, iteration from either end with the
byte each piece starts at. None
of these reads the text again, and the directory is made by the first
of them that needs it: counting and iterating do not. `zwj::clusters` keeps one segmenter for
all its calls; `Segmenter::new` makes one to keep yourself, and its
`clusters_in` gives the clusters of a range of a text without passing
the rest. `zwj::lines` cuts a text into lines the same way and
`zwj::chars` into code points, so the n-th of either is found without a
walk from the start; `zwj::utf16` turns an offset in bytes into one in
units of UTF-16 and back, which is what an editor's protocol asks.
`zwj::utf8` says whether bytes are a text and how long it is in code
points and in units of UTF-16. `zwj::UNICODE_VERSION` is the Unicode
the tables are of.

## Words

```rust
let words = zwj::words("Don't pay 3.50, o\u{308}k?");
assert!(words.iter().eq(["Don't", " ", "pay", " ", "3.50", ",", " ", "o\u{308}k", "?"]));
assert!(words.tokens().eq(["Don't", "pay", "3.50", "o\u{308}k"]));
```

The word boundaries of UAX #29, by its default rules, as a bitmap over
the bytes of the text: the same `Pieces` the clusters are, so what is
asked of clusters is asked of words. The pieces are all of the text,
spaces and signs too. Those that start with a letter or a digit are in a
second bitmap, and `tokens` reads the two.

| | |
|---|---|
| `words(text)` | the pieces; a text of 256 bytes at most asks nothing of the allocator |
| `words.tokens()`, `token_ranges()` | the pieces that are words, as `&str` or as ranges of bytes |
| `words.is_word(at)`, `word_bits()` | whether the piece at a byte is a word, and the bitmap of it |
| `words_in(text, range)` | the words that hold a byte of the range, read from the last place where the rules remember nothing: past a line feed, or at what follows a space |
| `Room` | the two bitmaps kept for the next text, for many texts longer than 256 bytes |

The rules have no dictionary. Chinese, Japanese and Thai come out a
piece an ideograph, a run of Katakana, or a syllable with its marks. A
pictograph is a piece and no word.

### How

The rule looks at the code point before, over whatever is passed over:
marks, format characters, the bytes of a code point after its first.
That is an addition: a bit set after a letter is carried through the run
of what is passed over and lands on the next code point that counts. A
sign between two letters or two digits is the same addition once more.
Regional indicators go by twos in a loop that runs only where there are
any, and what ties a pair by standing right before it, CR LF, a ZWJ and
a pictograph, two spaces, is a shift by a known length.

With AVX-512 and GFNI the classes of 64 bytes are turned on their side
by a matrix and a shuffle, eight bits of a class into eight lanes of 64
bits, and the additions of a step are one instruction over the lanes.
Elsewhere the classes are eight masks a chunk and the additions are done
one by one.

The classes come from the bytes: ASCII by a table, the leads of three
bytes whose every code point is of one class by another, and the rest by
four rows of 64 classes kept from the chunks before, which a text in one
script nearly always has.

### How fast

Zen 5 with AVX-512, a megabyte of each text, GB/s of its UTF-8. `zwj`
makes the two bitmaps and counts the pieces; with its words walked,
every token is read as a range. Lucene is the `StandardTokenizer` of
10.6.1 on OpenJDK 21, over a `String` already in memory, the best round
after twenty to warm; ICU4C is 78.3, its break iterator over UTF-8 in
the root locale; ICU4X is 2.3 by rules alone.

| text | zwj | zwj, its words walked | zwj without AVX-512 | Lucene | ICU4C | ICU4X | unicode-segmentation | bstr |
|---|---|---|---|---|---|---|---|---|
| English | 5.47 | 2.14 | 3.52 | 0.16 | 0.09 | 0.16 | 0.19 | 0.05 |
| Russian | 4.01 | 2.30 | 2.78 | 0.27 | 0.11 | 0.27 | 0.23 | 0.07 |
| Arabic | 3.02 | 1.58 | 2.08 | 0.21 | 0.10 | 0.17 | 0.14 | 0.04 |
| Korean | 4.83 | 2.56 | 2.99 | 0.33 | 0.06 | 0.27 | 0.29 | 0.06 |
| Hindi | 3.94 | 2.32 | 2.83 | 0.32 | 0.13 | 0.28 | 0.21 | 0.06 |
| Tamil | 4.05 | 2.30 | 2.83 | 0.30 | 0.14 | 0.27 | 0.20 | 0.06 |
| Chinese | 4.39 | 1.75 | 2.99 | 0.20 | 0.03 | 0.17 | 0.19 | 0.05 |
| Japanese | 3.40 | 1.51 | 2.52 | 0.20 | 0.02 | 0.18 | 0.17 | 0.05 |
| Thai | 4.29 | 1.73 | 2.99 | 0.28 | 0.06 | 0.22 | 0.16 | 0.05 |
| emoji test | 2.37 | 1.45 | 1.69 | 0.25 | 0.14 | 0.19 | 0.33 | 0.07 |

ICU4C asks a dictionary in Chinese, Japanese and Thai, which is other
work than the rules and is why it is slow there; Lucene and ICU4X by
rules do not.

How many words each finds:

| text | words: zwj | Lucene | ICU4C | ICU4X |
|---|---|---|---|---|
| English | 58900 | 58900 | 58900 | 58899 |
| Russian | 25615 | 25615 | 25615 | 25595 |
| Arabic | 41869 | 41869 | 41869 | 41850 |
| Korean | 9625 | 9625 | 10174 | 9604 |
| Hindi | 18508 | 18508 | 18508 | 12760 |
| Tamil | 42658 | 42658 | 42658 | 32069 |
| Chinese | 24198 | 24197 | 18482 | 12001 |
| Japanese | 45073 | 45073 | 33202 | 17597 |
| Thai | 49122 | 18725 | 26198 | 18724 |
| emoji test | 59253 | 64467 | 59253 | 59221 |

Lucene finds the words `zwj` finds, to the word, in seven of the ten
texts: it has one fewer in Chinese, gives the emoji as tokens, and keeps
a run of Thai whole where the rules make every syllable a piece. ICU4C
agrees to the word in English, Russian, Arabic, Hindi, Tamil and the
emoji test, and goes its own way where it asks a dictionary, Korean
among them. ICU4X by rules has the same pieces in those texts and calls
fewer of them words: twenty or so in most, a third in Hindi and a
quarter in Tamil.

Without AVX-512 the same machine takes 85 cycles a chunk of 64 bytes in
English against 54 with it. On a Neoverse-N2 it is 208 cycles in
English, 317 in Russian, 360 in Japanese; on a virtual Apple M1 about 40
ns a chunk in English, which is 1.6 GB/s.

A short text, ns a call on Zen 5: 23 for eight bytes of English, 27 for
64, 34 for eight bytes of Russian, 79 for 64.

### What did not work

- A table of 256 classes by the first byte with NEON: a chain of four
  lookups, a tenth slower on the M1.
- A short way for chunks where nothing is passed over, with the rule
  done in the vector and two masks out for eight. A fifth faster in
  English and Russian on Zen 5 and a tenth slower in Hindi, Thai and
  Japanese; on a Neoverse-V3 no gain at all. Half the instructions and a
  fifth of the cycles: the kernel waits on its chain, not on its work.
- The state between chunks packed into one word of bits. Right, and 14
  cycles a chunk slower: taking the bits out and putting them back costs
  more than the carries did.

## Where a line may wrap

```rust
let wraps = zwj::wraps("Is it $3.50 (or so)? Well-known.\nYes");
assert!(wraps.iter().eq(["Is ", "it ", "$3.50 ", "(or ", "so)? ", "Well-", "known.\n", "Yes"]));
assert!(wraps.is_mandatory(33));
```

The line breaking of UAX #14, by its default rules, as the same bitmap:
a bit at every byte a line may break before, and the pieces between
them are what a line is filled with, each with the spaces after it.
`is_mandatory` says of a place whether the line has to break there,
which is after a line end and nowhere else. The rules have no
dictionary: Thai, Lao and Khmer break where they have spaces.

### How

The rules look back past spaces and marks, and a few look two code
points ahead. Read from the left they are a machine of 102 states, made
from the rules as they are written and held to them: 62 kinds of code
point, and a table of a state and a kind that says the next state and
whether a line may break, with 30 cells where what follows has to be
asked. Every machine can read a text by that table, a code point a step.

The table has more in it than a table. Of its 62 kinds, 50 leave a
state that is their own whatever came before. So the state before a
code point is a lookup of its neighbour, and 64 code points are settled
at once with nothing carried from one to the next. Three things stand
in the way, and each has its trick.

- The neighbour has to be the byte before. What the rules pass over, a
  mark that holds on to what is before it and a space after a space, is
  taken out with `vpcompressb`, and what is left of every chunk is put
  right after what was left of the chunk before: one row of kinds, a
  byte each, where the one before a thing is the byte before it,
  whichever chunk it came from.
- Nine kinds do not say their state alone: a space, a hyphen, the
  closing brackets, the quotes, the comma and the slash. They ask eight
  bits of the state before them, and the kind before says those too.
  All but one bit, whether a number is on: a digit starts one, a comma
  or a slash carries it on. That is a rook's ray up a file, the first
  piece in the way ends it, and one addition finds it for 64 at once.
- Whether a line breaks is a state and a kind, 102 by 62. As a matrix
  of bits it is the OR of 19 rectangles, a set of states by a set of
  kinds each (17 are the least there can be, found by a SAT solver; 19
  is what a greedy search finds). With the five that mark the cells
  that ask what follows, that is three bytes of bits by state, three by
  kind, and an AND.

A chunk with a kind that is seldom met, a regional indicator, a Hangul
jamo, a ZWJ, a virama, goes by the table from the same state. In 16
megabytes of each of nine Wikipedias that was 0.7 % of the chunks of
Hindi and less elsewhere.

### With AVX2

There is no `vpcompressb` there, and a table of 64 kinds is two lookups
of 32. So nothing is taken out and no state is looked up: the chunk is
turned into boards, words of 64 bits with a bit a byte, as a chess
engine has its pieces. The kinds are told as the words tell their
classes, over the byte lanes of
[hakmem](https://github.com/mightsleep/hakmem). A kind has a number of
six bits, and six boards hold it; a seventh has the bytes that start no
code point.

- The rules are gates over the boards: 255 ANDs, ORs and NOTs of whole
  words, written by a program from the table (ABC minimises them) and
  held to it by a test, every state and every two kinds after it. The
  numbers of the kinds are chosen so that the gates are few.
- What the 102 states remember is eight bits that the links ask, so
  eight more boards. A kind sets them or hands them on, and where they
  are handed on through a run, of spaces or of a number, that is the
  rook's ray again: one addition.
- A byte after the first of a code point takes the kind of the first,
  by the same ray. A mark is one more such byte, of the code point it
  holds on to, and the gates need not know of marks. After a space or a
  line end it holds on to nothing and has the number of a letter.
- A line never breaks after a ZWJ: one board, moved one on.

A break is then told by the kind, the kind before, and the eight bits
before that, with no state anywhere: a chunk asks nothing of the chunk
before but the last bit of each board. A chunk with a regional
indicator, a jamo or a virama goes by the table, which starts from the
state that the kind before and those bits make. Below AVX2 a table of
64 kinds is four lookups of sixteen and the kernel is no faster than
the table, so such a machine goes by the table; so does NEON, where
this has not been timed.

### How fast

Zen 5 (a Ryzen AI 5 340, whose AVX-512 is two halves of 256 bits), a
megabyte of each text, GB/s of its UTF-8, the bitmap made and its bits
counted. `unicode-linebreak` is 0.1.5 and ICU4X 2.3 by rules alone;
both are of an older Unicode and find a few places more or fewer, most
of them after a slash before a digit, where the test file of Unicode 18
breaks as `zwj` does. The column of AVX2 is the same machine held to
that level, and built for it (`-C target-cpu=x86-64-v3`): a build for
Zen 4 or Zen 5 turns the gates of that kernel into registers of 512
bits and halves it, which no machine pays, since one that such a build
runs on goes by the first column.

| text | zwj | zwj with AVX2 | zwj by the table | unicode-linebreak | ICU4X |
|---|---|---|---|---|---|
| English | 6.89 | 1.53 | 0.60 | 0.46 | 0.14 |
| Russian | 4.22 | 1.11 | 0.65 | 0.58 | 0.20 |
| Arabic | 4.29 | 1.14 | 0.64 | 0.55 | 0.18 |
| Hindi | 3.98 | 1.14 | 0.75 | 0.73 | 0.24 |
| Tamil | 3.95 | 1.13 | 0.76 | 0.69 | 0.23 |
| Thai | 4.47 | 1.20 | 0.76 | 0.66 | 0.19 |
| Chinese | 4.70 | 1.25 | 0.72 | 0.62 | 0.17 |
| Japanese | 3.43 | 1.03 | 0.86 | 0.82 | 0.19 |
| Korean | 4.72 | 1.26 | 0.78 | 0.75 | 0.19 |
| Emoji test file | 1.10 | 0.93 | 0.60 | 0.48 | 0.15 |

The emoji test file is flags and joiners, the kinds that go by the
table. The kinds are told by the kernel the words tell their classes
by, each with a table of its own. Japanese is held back there, which is
more than half of its time: it wants more rows than the four that are
kept, and a row is swapped in every fifth chunk.

## Running it

```sh
nix develop                         # the toolchain, cargo-nextest, cargo-fuzz, and on x86-64 a cross linker and qemu
./fetch-ucd.sh                      # UCD files into ucd/, not kept in the tree
./fetch-corpus.sh                   # the texts into corpus/, not kept in the tree either
cargo run --release --example tables      # the tables in src/*.bin, which the library is built with
RUSTFLAGS="-C target-cpu=native" cargo run --release --example pipeline -- corpus/*.txt
LIBS=1 RUSTFLAGS="-C target-cpu=native" cargo run --release --example pipeline -- corpus/*.txt
RUSTFLAGS="-C target-cpu=native" cargo run --release --example bench -- corpus/*.txt    # the tables above
RUSTFLAGS="-C target-cpu=native" cargo run --release --example wraps -- corpus/*.txt    # the wraps beside two crates
cargo fuzz run clusters           # any bytes, every way the library has against unicode-segmentation
cargo fuzz run pieces             # every question of the pieces, lines and clusters of a part
cargo nextest run --target aarch64-unknown-linux-gnu   # the tests of the other architecture, under qemu
```

The texts are the article on India from nine Wikipedias, as wikitext,
and the emoji test file of Unicode; any UTF-8 text will do. The tests
need `ucd/` and `corpus/`. The workflow `ci` runs them on an x86-64
runner, on Neoverse and on Apple silicon, and `bench`, started by hand,
prints the tables of the benchmarks on the same three.

## The tricks, and what they cost

Most of these took an evening to find and a night to find out why they
did not help. What stayed is here, widest vectors first, with what was
tried next to it and thrown away. Cycles are of the Zen 5 above, a
chunk of 64 bytes.

### Measuring

**The predictor learns the corpus.** A benchmark that passes the same
half megabyte again and again measures how well a branch predictor
remembers half a megabyte. On a text it had not seen, the pass of that
week was half as fast: English 40 GB/s learned and 22 new, Chinese 20
and 6.7, emoji 8.7 and 4.4. Instructions and cache misses were the
same. The difference was mispredicted branches at 45 to 60 cycles
each, because the branch hangs at the end of a long chain of vector
work and everything begun behind it is thrown away. Every number
written down before that night went with it, and every table above has
a column for a text nobody has seen.

**Instructions, then cycles.** The cycles of a notebook float by a
tenth between two runs and by a quarter when it feels warm. The
instructions do not. Two variants are compared by instructions a byte
first.

**The profiler points at the victim.** A short call cost 27 ns and
`perf` blamed the first instruction that read the text. Store
forwarding, I said, and passed the first block by value: 26.8 ns. The
call was 511 instructions of making things a text of 22 bytes never
uses, and the first load was only where the waiting showed.

**A test is believed after it has caught a planted bug.** Every new
check here was run against a few bugs put in for it. Twice no planted
bug could be caught, and both times the condition under test could not
happen and was deleted. Once six tests passed under qemu in half a
second each, having returned at their first line.

### With AVX-512

**The win is in the chunks skipped.** I tried to do without classes:
outside what always starts a cluster and what always sticks there are
77 code points and the jamo. It can be done, and a chunk that needs
the rules then costs what three passes cost. A filter that says
"nothing here" for most chunks is where the speed is. Of the bytes of
Japanese 98.8 % are in chunks it lets through, of Chinese 99.5.

**No low rank.** Before the filter that is here I wanted a cheaper
one: cover the code points the rules look at by rectangles, a set of
blocks times a set of last bytes, and test with a few ands. All of
Unicode needs between 48 and 111 rectangles, the living scripts 19 to
30. So the filter is exact instead: a perfect hash and one interval a
slot.

**A table asked by a byte.** `vpermb` looks 64 bytes up in a table of
64, `vpermi2b` in one of 128. The hash, the filter, the rows of
pictographs and the pairs of UTF-8 are that one instruction.

**A perfect hash by displacement.** A code point's key is its lead and
the byte after. Every lead has an offset, and the slot is the next
byte plus the offset, modulo 128. The offsets are fitted greedily, the
leads with most keys first. A second table says whose a slot is, so a
key that was never placed is told by one xor.

**An interval by one subtraction.** `x - lo`, then less `len` with
saturation, is zero exactly where `x` is in the interval, and the
interval may go around the end of the byte. One test for a zero byte
says whether any code point of the chunk is in its.

**A bit of a row for every byte.** The properties of a block of 64
code points are a word of 64 bits a property, and `vpshufbitqmb` gives
every byte of the chunk the bit its low six bits name. A text takes
one or two blocks a chunk, so the two last seen are kept in registers.
A third in one chunk goes the slow way.

**Emoji cost mispredicts.** A periodic text made of the emoji file ran
at 40 cycles a chunk and 150 instructions. The file itself took 90
cycles at 176 instructions, with 0.7 mispredicts a chunk. Three closed
forms for emoji were built that week, all three correct, and the gain
was nothing. What helped was to decide early: an emoji comes into a
text by a lead of four bytes or by E2 80 8D, and both are in the raw
bytes before any table is asked. An "emoji mode" that took every path
for sixteen chunks after an emoji had fewer mispredicts and 299
instructions a chunk, and is not here.

**The branch that was a coin.** After an ASCII control a mark does not
stick. That exception sat behind `if the chunk has a mark`, which in
Thai and Tamil is true every other chunk. Without the branch, the
compare paid always: Thai 37.3 to 27.4 cycles a chunk, Tamil 37.2 to
28.4, English 23.7 to 25.0.

**An addition that passes a run.** Add a one at the start of a run of
ones: the carry runs through and lands on the bit after. An Indic
conjunct is a linker, marks and a consonant, so `linker + pass` lands
on the consonant, and the carry out of the word is what the next chunk
is handed. JSON parsers find the end of a string this way. Whether to
ask at all is the block's matter: asked by block, Hindi went from 45.1
to 36.6 cycles. Then Korean got slower, because the Korean corpus has
85 Indic letters in it and the block stayed remembered. A block
not used for eight chunks is let go. A counter of how warm a block is
cost twenty instructions everywhere and is not here.

**The parity of a run**, as the backslashes of a JSON string are told
apart, those that escape from those escaped: one subtraction against a
word of alternating bits. Regional indicators go by twos.

**A change of coordinates.** `pext` by the mask of starts turns a bit
a byte into a bit a code point, and `pdep` turns it back. In between,
"the code point after" is a shift by one.

**Hangul as arithmetic.** A syllable is three phases and a class is a
first phase and a last. Whether a syllable is LV or LVT is its number
modulo 28, and 4096 and 64 are both 8 modulo 28, so the residue is a
sum of two lookups of its bytes. No table of Hangul anywhere.

**Three bytes at once.** A ZWJ is E2 80 8D: three xors and one ternary
logic.

**One compare is cheaper than it looks.** Folding the control test
into the compare of CR LF saved a compare into a mask and cost eight
vector operations: a cycle slower everywhere.

**An answer straight from the filter**, for a block where everything
the filter stops is a mark: Thai 15 % faster, four other scripts 2 to
5 % slower, and the exact version came to more instructions than the
kernel it avoided. Not here.

**A filter that learns to keep quiet.** After a chunk it stops it is
not asked for a while, and twice as long after every stop that comes
soon.

**The filter alone, for a short text.** With loads under a mask it
reads the text where it lies and makes nothing: 27 ns to 10 for a line
of Czech.

**UTF-8 by masks.** The continuations must be where the leads want
them: three masks of leads shifted by one, two and three. Whether a
lead and the byte after are a pair UTF-8 has is one lookup, one sum
and its top bit. The same masks count code points and units of UTF-16.

### With AVX2 and with NEON

**A table of 64 from tables of sixteen.** `vpshufb` looks a byte up in
sixteen and gives zero where the index has its top bit. Xor the index
with a row's number and add 0x70 with saturation: an index of that row
keeps its low four bits and no top bit, any other goes over the top.
Every row is asked with all the indices and the answers are ored. Four
rows for the key, eight for each of three tables, and Russian still
goes three times as fast as by the words.

**NEON has it in one instruction.** `tbl` over four registers is a
table of 64, and an index past the table gives zero, so a table of 128
is two lookups ored. Written on an x86 notebook and tuned under qemu
by counting instructions, as there was nothing to time it on; the
first run on a Neoverse agreed with the counts in direction and
overshot them in size.

**A vector of 64 bytes on a machine that has sixteen.** The run of
ASCII went by hakmem's portable lanes, which on aarch64 are eight
words in general registers and a multiplication each to make the
bitmask. It is the right code for a machine with nothing, and on x86
the bitmask is one instruction. NEON has no bitmask to give, so it is
not asked for one: the four vectors of a block are ored and asked once
whether any byte is other. English 5.1 to 8.9 GB/s on a Neoverse-N2.

**More steps a call is not faster.** A run of eight steps in one call
took the ASCII between two accents away from the path that does ASCII
64 bytes at a time: English 46 % slower.

**The filter cost Hindi 5 % without being called.** The profile had no
filter in it. The cost was its conditions standing in the hot loop.
Folded into one compare, "are we past the byte it is next asked at",
nothing.

### In a word of 64 bits

**Only whole words help.** Without vectors the cost is the branch on a
code point's length. A cheaper step does nothing about it: walking
code points from their bytes, with no decode and no machine, gained
nothing. Taking eight bytes at once where all eight are calm took
English from 0.48 GB/s to 3.55.

**Black magic bitboards.** The kind of a code point in one read. Eight
bytes from its start are a word; the bits that do not tell the kind
are set, the word is multiplied by a number that goes with the lead,
and the top sixteen bits of the product index a table of 64 KiB. These
are Volker Annuss's bitboards with a lead for a square. For leads of
three bytes a random search fails, E1 and EA scatter over the table,
so the number is made: two bits bring the continuation bytes together
and seven at the top move the lead's block to its place. Ten to twelve
percent everywhere over two reads. The search takes 1.4 s, so the
numbers are written in the source and only checked, as engines do.

**The kernel's addition, inside a word.** A byte that lets a linker
through is all ones, so the carry runs through whole bytes and from
one word to the next. For one commit CR and Control were soft and a
mark stuck after them. Now the machine is asked about every pair of
soft classes in every state, and a class the formula is wrong after is
not soft.

**Tests of all bytes at once.** No byte with the top bit, none under
0x20, none 0x7F: a subtraction and an and each. Mycroft's, by way of
every chess program.

**A bit from every byte by a multiplication**, as the squares of a
file are brought together.

**The first blocker.** `x & -x` is the first byte that stops a run and
one less is every bit below it, as Bitfoot's A/B bitboards take a ray.

**Read the text, not a copy of it.** Sixteen bytes copied to the stack
and then read as a word across the two stores: 60 % more cycles. The
load waits for both stores and takes neither.

**Branches write the bitmap faster.** Two versions with no branch were
3 to 20 % slower than the one with two.

**Two blocks remembered, as the kernel does**, hit 69 % of the bytes
of Hindi and were slower: the compare of two slots in a word costs
what sixteen reads cost.

**A count that cost more than the work.** Counting the leads of four
bytes with a loop over the bytes took 70 ns on a text the kernel
passes in 60. The filter counts them now, as it stops.

### The rules and the answer

**A machine of 13 states** is the reference and, as a table, the slow
path. Its transition monoid has 23 elements and one group, Z2, the
parity of the flags, which is why the rules have closed forms.

**Classes that forget.** After some classes the machine is in one
state whatever came before. They are worked out from the machine and
not written down, and everything that skips text stands on them: the
runs of calm code points, the state after a run, and the clusters of a
part of a text, found by walking back to such a code point.

**A bitmap, and a directory made late.** Counting and iterating never
need rank or select. The boundary next to a byte is looked for in a
few words of the bitmap first. A short text keeps its bitmap with the
pieces and asks nothing of the allocator.

## What is missing

A release: the crate depends on a [hakmem](https://github.com/mightsleep/hakmem)
that is not out yet. Streaming with the state carried between calls. A
kernel for NEON and for AVX2: other machines go by the table, with
the kernel's filter asked first. The
kernel written on hakmem rather than on raw intrinsics, and hakmem's
lanes of 64 bytes by NEON, so that the run of ASCII need not be
written here by hand. Sentence
breaks are the same kind of machine as the words and are not planned
yet. Of the wraps: the kernel of AVX2 timed on NEON, where a table of
64 kinds is one instruction and the table still goes a code point a
step; the program that writes its gates, which is not in the
repository; and a text shorter than three chunks, which goes by the
table. Of the words: a count that makes no bitmaps, the tokens
from the last to the first, a bit for the pictographs, and the end of a
text without AVX-512, which is still read a byte at a time.
