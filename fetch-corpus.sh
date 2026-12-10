#!/usr/bin/env bash
# Downloads the texts the benchmarks and some tests read into corpus/: the
# article on India from nine Wikipedias, as its wikitext, and the emoji
# test file of Unicode. CC BY-SA and the Unicode license, so they stay out
# of the tree. The articles are today's, so a number taken on them is of
# today's text: any UTF-8 text will do. The directory is the argument.
set -euo pipefail
dir=${1:-$(dirname "$0")/corpus}
mkdir -p "$dir"
get() { curl -sSfL -m 120 -A "zwj-corpus-fetch/0 (curl)" "$@"; }
while read -r lang title; do
  get --get --data-urlencode "title=$title" --data action=raw -o "$dir/$lang.txt" "https://$lang.wikipedia.org/w/index.php"
  echo "$dir/$lang.txt $(wc -c < "$dir/$lang.txt") bytes"
done <<'TITLES'
en India
zh 印度
ru Индия
ja インド
ko 인도
th ประเทศอินเดีย
ar الهند
ta இந்தியா
hi भारत
TITLES
get -o "$dir/emoji.txt" "https://www.unicode.org/Public/emoji/latest/emoji-test.txt"
echo "$dir/emoji.txt $(wc -c < "$dir/emoji.txt") bytes"
