# zwj

Where one character ends and the next begins (UAX #29 grapheme
clusters), found at the speed of memory in every script, not only in
ASCII. Named after the code point that makes the question hard.

This is a prototype, not a library yet. It needs AVX-512 (VBMI, VBMI2,
BITALG) and BMI2, reads its tables from files at run time, and has no
API. What it has is the method, an oracle, and numbers.

## The method

Three passes over the text, none of which decodes UTF-8:

1. **Classes.** Every code point gets one of 19 classes (the product
   of Grapheme_Cluster_Break, Extended_Pictographic and
   Indic_Conjunct_Break that the rules can tell apart), read at its
   last byte and compressed into code point order.
2. **Breaks.** The rules of UAX #29 are a machine of 13 states whose
   transition monoid has 23 elements and one group, Z2, the parity of
   a run of regional indicators. So the breaks of 64 code points are a
   formula on bitmasks: a table of pairs, an odd-run trick for the
   flags, and carried scans for emoji sequences and Indic conjuncts.
3. **Bytes.** The breaks go back onto the first bytes of their code
   points with PDEP.

The output is a bitmap over the bytes with a bit at every cluster
start.

## The oracle

- `GraphemeBreakTest.txt` of Unicode 18: 853 of 853, by the rules
  written as a machine, by the formula, and by the passes.
- 300 000 random strings over the 19 classes, formula against machine.
- Every code point through the classifier, against a scalar lookup.
- 20 000 random texts through the passes, against the machine.
- Ten texts in ten scripts: the same clusters as `unicode-segmentation`
  on every one.

```sh
cargo nextest run
```

One test is ignored: the variant that fuses the three passes into one
is wrong where a run of regional indicators crosses a chunk holding an
odd number of code points. It is also the slower variant, and not the
one in the table below.

## Numbers

GB/s on one core of a Ryzen AI 5 340 (Zen 5), `target-cpu=native`,
texts of 100 to 670 kB from Wikipedia and an emoji test file.

| text | zwj | xutf 1.6 | fast-grapheme-segmenter | unicode-segmentation |
|---|---|---|---|---|
| Arabic | 8.1 | 0.80 | 0.97 | 0.11 |
| Chinese | 8.8 | 1.47 | 1.37 | 0.12 |
| Hindi | 9.1 | 0.59 | 0.58 | 0.11 |
| Japanese | 6.9 | 0.88 | 0.92 | 0.14 |
| Korean | 7.5 | 0.56 | 1.00 | 0.12 |
| Russian | 8.1 | 0.63 | 0.96 | 0.13 |
| Tamil | 9.4 | 0.77 | 0.70 | 0.12 |
| Thai | 10.3 | 1.09 | 0.99 | 0.12 |
| English | 24.6 | 29.8 | 9.6 | 0.09 |
| emoji test | 4.1 | 5.7 | 3.8 | 0.10 |

It loses where the text is ASCII or nearly so: `xutf` has a path for
that and this does not, beyond a loop over runs with no carriage
return.

## Running it

```sh
./fetch-ucd.sh                      # UCD files into ucd/, not kept in the tree
cargo run --release --bin zwj -- tables   # ucd/tables.bin, for the two binaries below
cargo run --release --bin zwj             # the machine, minimised, in the monoid analyser's format
RUSTFLAGS="-C target-cpu=native" cargo run --release --bin pipeline -- corpus/*.txt
LIBS=1 RUSTFLAGS="-C target-cpu=native" cargo run --release --bin pipeline -- corpus/*.txt
```

`corpus/` is not in the tree either: any UTF-8 text will do. The tests
need `ucd/`, and read `corpus/` if it is there.

## What is missing

Everything that makes a prototype a crate: tables built at compile
time, an API (`breaks` into a bitmap, counting, the nth cluster, an
iterator), a path for machines without AVX-512, streaming with the
state carried between calls, and the kernels written on
[hakmem](https://github.com/mightsleep/hakmem) rather than on raw
intrinsics. Word, sentence and line breaks are the same kind of machine
and are not planned yet.
