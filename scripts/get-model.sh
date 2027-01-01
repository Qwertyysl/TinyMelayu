#!/usr/bin/env bash
# Fetches the newest Tiny-TTS weights and turns them into the model file the engine reads.
#
#   scripts/get-model.sh            take the newest revision; does nothing if the model already comes from it
#   scripts/get-model.sh --check    only say whether there is a newer one (exit status 10), and list the publisher's newest speech models
#
# Settings, all optional:
#   MODEL=models/nusatts.ntts   the file to make
#   PRECISION=q3                q3 (20 MB), q4 (25 MB) or q8 (42 MB, faster and closer to the original)
#   STYLES=few                  few, all or none
#   REVISION=<commit>           this revision and not the newest
#   NUSATTS_BIN=<path>          the nusatts program
#   ON_CHANGE=<command>         run after the model was replaced, such as a restart of the service
#
# The old model stays in place unless the new one was downloaded whole, converted and speaks. It is then kept as <MODEL>.previous.
# Needs curl, jq and about 600 MB of free disk. Only this script uses the network; the engine never does.
set -euo pipefail

REPO=Scicom-intl/Tiny-TTS
API=https://huggingface.co/api/models
DIR=xl/pytorch
MODEL=${MODEL:-models/nusatts.ntts}
PRECISION=${PRECISION:-q3}
say() { echo "get-model: $*" >&2; }
die() { say "$*"; exit 1; }
fetch() { curl --fail --silent --show-error --location --retry 4 --connect-timeout 20 "$@"; }

for t in curl jq sha256sum sha1sum; do command -v "$t" >/dev/null || die "$t is not installed"; done
bin=${NUSATTS_BIN:-target/release/nusatts}
[ -x "$bin" ] || bin=$(command -v nusatts) || die "no nusatts program: run cargo build --release, or set NUSATTS_BIN"

about=$(fetch "$API/$REPO/revision/${REVISION:-main}")
new=$(jq -er .sha <<<"$about")
[[ $new =~ ^[0-9a-f]{40}$ ]] || die "unexpected revision name: $new"
have='' precision=''
if [ -e "$MODEL" ] && info=$("$bin" info --model "$MODEL" 2>/dev/null); then
  have=$(jq -r '.source.revision // ""' <<<"$info")
  precision=$(jq -r '.precision | [.text, .decoder, .vocoder] | unique | join("+")' <<<"$info")
fi
say "newest: $new ($(jq -r .lastModified <<<"$about")); here: ${have:-none}"

if [ "${1:-}" = --check ]; then
  say "newest speech models of the same publisher (another model needs its own converter):"
  fetch "$API?author=${REPO%/*}&search=tts&sort=lastModified&direction=-1&limit=5" | jq -r '.[] | "  \(.lastModified[:10])  \(.id)"' >&2
  [ "$have" = "$new" ] || exit 10
  exit 0
fi
[ -z "${1:-}" ] || die "unknown option $1"
if [ "$have" = "$new" ] && [ "$precision" = "$PRECISION" ]; then say "already the newest"; exit 0; fi

license=$(jq -r '.cardData.license // "none"' <<<"$about")
[ "$license" = apache-2.0 ] || die "the licence is now '$license' and not apache-2.0: read it before you use this revision"

mkdir -p "$(dirname "$MODEL")"
work=$(mktemp -d "$(dirname "$MODEL")/.get-model.XXXXXX")
trap 'rm -rf "$work"' EXIT
files=$(fetch "$API/$REPO/tree/$new/$DIR")
for f in am.pt voc.pt meta.json styles.json; do
  entry=$(jq -ec --arg p "$DIR/$f" '.[] | select(.path == $p)' <<<"$files") || die "$DIR/$f is gone from the repository: its layout changed"
  say "downloading $f ($(jq .size <<<"$entry") bytes)"
  fetch -o "$work/$f" "https://huggingface.co/$REPO/resolve/$new/$DIR/$f"
  # large files are named by their SHA-256, small ones by git's SHA-1 of a header and the content
  if want=$(jq -er '.lfs.oid // empty' <<<"$entry"); then
    got=$(sha256sum "$work/$f" | cut -d' ' -f1)
  else
    want=$(jq -er .oid <<<"$entry")
    got=$({ printf 'blob %d\0' "$(stat -c %s "$work/$f")"; cat "$work/$f"; } | sha1sum | cut -d' ' -f1)
  fi
  [ "$got" = "$want" ] || die "$f is damaged: its checksum is $got and not $want"
done

say "converting ($PRECISION; 3 and 4 bits take about a minute)"
"$bin" convert --input "$work" --output "$work/new.ntts" --precision "$PRECISION" --styles "${STYLES:-few}" --revision "$new" \
  || die "this version of nusatts cannot read the new revision; the old model stays"

# does it speak? both voices, both languages, a believable length
for v in malay_female malay_male; do
  for l in ms en-my; do
    "$bin" say --model "$work/new.ntts" --voice $v --language $l --output "$work/t.wav" "Selamat pagi, meeting kita bermula pukul sembilan." 2>/dev/null \
      || die "the new model does not speak as $v in $l; the old model stays"
    n=$(stat -c %s "$work/t.wav") # 48,000 bytes a second
    [ "$n" -gt 72000 ] && [ "$n" -lt 384000 ] || die "the new model speaks a 3-second sentence in $((n / 48000)) s as $v in $l; the old model stays"
  done
done

[ ! -e "$MODEL" ] || cp -f "$MODEL" "$MODEL.previous"
mv -f "$work/new.ntts" "$MODEL"
say "$MODEL now comes from revision $new"
if [ -n "${ON_CHANGE:-}" ]; then bash -c "$ON_CHANGE"; fi
