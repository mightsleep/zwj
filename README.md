# zwj

Where one character ends and the next begins (UAX #29 grapheme
clusters), found at the speed of memory in every script, not only in
ASCII. Named after the code point that makes the question hard.

This is a prototype, not a library yet. It needs AVX-512 (VBMI and
BITALG) and BMI2, and reads its tables from a file at run time. What it
has is the method, an oracle, numbers, and the first of an API.

## The method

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

```sh
cargo nextest run
```

## Numbers

GB/s on one core of a Ryzen AI 5 340 (Zen 5), `target-cpu=native`,
texts of 100 to 670 kB from Wikipedia and an emoji test file.

A text passed over and over is a text the branch predictor knows by
heart. The first column is zwj on a text it has not seen: the lines of
the corpus in a new order, 16 MiB of it. That is the number to quote.
The other columns are the same text again and again, which is the kinder
measurement.

| text | zwj, new text | zwj | xutf 1.6 | fast-grapheme-segmenter | icu4x | unicode-segmentation |
|---|---|---|---|---|---|---|
| English | 24.6 | 27.5 | 29.1 | 9.5 | 0.24 | 1.19 |
| Chinese | 22.6 | 25.7 | 1.49 | 1.37 | 0.26 | 0.48 |
| Russian | 21.4 | 24.6 | 0.65 | 0.95 | 0.28 | 0.30 |
| Japanese | 20.8 | 23.7 | 0.90 | 0.92 | 0.28 | 0.29 |
| Korean | 20.3 | 23.3 | 0.56 | 1.00 | 0.25 | 0.17 |
| Thai | 12.6 | 15.5 | 1.10 | 1.02 | 0.28 | 0.36 |
| Arabic | 11.2 | 16.4 | 0.83 | 0.98 | 0.27 | 0.35 |
| Tamil | 10.5 | 12.7 | 0.74 | 0.70 | 0.32 | 0.28 |
| Hindi | 8.0 | 8.4 | 0.56 | 0.59 | 0.27 | 0.19 |
| emoji test | 3.6 | 4.5 | 5.4 | 3.8 | 0.25 | 0.76 |

It loses twice. On English `xutf` has a path for ASCII that is a little
shorter. On the emoji test file, where every chunk goes to the slow
path, `xutf` is faster as well.

The scripts fall into two groups. Where marks are rare, nearly every
chunk passes the filter. In Thai, Arabic, Tamil and Hindi a chunk in
every few holds a mark, and the cost is the branch that tells the two
kinds of chunk apart, not the work in either.

## The API

```rust
let segmenter = zwj::Segmenter::load().expect("AVX-512");
let clusters = segmenter.clusters("e\u{301}🇨🇿!");
assert_eq!(clusters.count(), 3);
assert_eq!(clusters.get(1), Some("🇨🇿"));
assert_eq!(clusters.truncate(2), "e\u{301}🇨🇿");
```

`Pieces` is a text cut by a bitmap, with rank and select over it:
counting, the nth piece, the piece at a byte, the boundary before or
after one, truncation, iteration. `clusters_in` gives the clusters of a
range of a text without passing the rest. `zwj::lines` cuts a text into
lines the same way.

## Running it

```sh
./fetch-ucd.sh                      # UCD files into ucd/, not kept in the tree
cargo run --release --bin zwj -- tables   # ucd/tables.bin, which the segmenter reads
cargo run --release --bin zwj             # the machine, minimised, in the monoid analyser's format
RUSTFLAGS="-C target-cpu=native" cargo run --release --bin pipeline -- corpus/*.txt
LIBS=1 RUSTFLAGS="-C target-cpu=native" cargo run --release --bin pipeline -- corpus/*.txt
```

`corpus/` is not in the tree either: any UTF-8 text will do. The tests
need `ucd/`, and read `corpus/` if it is there.

## What is missing

What makes a prototype a crate: tables built at compile time, a path
for machines without AVX-512, streaming with the state carried between
calls, and the kernel written on
[hakmem](https://github.com/mightsleep/hakmem) rather than on raw
intrinsics. Word, sentence and line breaks are the same kind of machine
and are not planned yet.
