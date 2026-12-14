#!/usr/bin/env bash
# Downloads the UCD files `zwj` reads into ucd/. Unicode license, so they
# stay out of the tree; the version is the argument, "latest" by default.
set -euo pipefail
ver=${1:-latest}
dir=$(dirname "$0")/ucd
mkdir -p "$dir"
for f in auxiliary/GraphemeBreakProperty.txt auxiliary/GraphemeBreakTest.txt \
  auxiliary/WordBreakProperty.txt auxiliary/WordBreakTest.txt \
  LineBreak.txt auxiliary/LineBreakTest.txt extracted/DerivedGeneralCategory.txt \
  emoji/emoji-data.txt DerivedCoreProperties.txt EastAsianWidth.txt; do
  out=$dir/$(basename "$f")
  curl -sSL -m 60 -o "$out" "https://www.unicode.org/Public/$ver/ucd/$f"
  echo "$out $(head -1 "$out" | tr -d '\r')"
done
