#!/usr/bin/env bash
# Run only a copy of the wrapper, with a stub verifier and synthetic fixture files.
set -euo pipefail
cd "$(dirname "$0")"
fixture=$(mktemp -d "$PWD/.verify-test.XXXXXXXX")
trap 'rm -rf "$fixture"' EXIT
cp verify.sh "$fixture/"
cd "$fixture"
mkdir bin proofs elf
echo previous > proofs/prev-for-20260926.txt
: > proofs/demo.bin
: > elf/demo.elf
cat > bin/uname <<'STUB'
#!/usr/bin/env bash
case "$1" in
  -s) echo Darwin ;;
  -m) echo arm64 ;;
esac
STUB
cat > bin/shasum <<'STUB'
#!/usr/bin/env bash
exit "$HASH_STATUS"
STUB
cat > bin/partner-verify-macos-arm64 <<'STUB'
#!/usr/bin/env bash
set -eu
echo called >> calls
n=$(wc -l < calls)
if [ "$n" -eq "$INJECT" ]; then
  printf '%s\n' "$OUTPUT"
  exit "$STATUS"
fi
case "$1" in
  proofs/answer-20260924.bin) [ "$PARTNER_EPOCH" = 20260924 ] && decision=SHOW || decision='NOT SHOWN' ;;
  proofs/answer-20260925.bin) decision='NO UPDATE' ;;
  proofs/answer-20260926.bin) [ "$PARTNER_PRODUCT" = hero ] && decision=SHOW || decision='NOT SHOWN' ;;
  *) decision='NOT SHOWN' ;;
esac
echo "==> $decision: example"
[ "$decision" != 'NOT SHOWN' ]
STUB
chmod +x bin/*
export PATH="$fixture/bin:$PATH"

check() {
  local scenario=$1 mode=$2 expected=$3 count=$4 actual=0
  export INJECT=$5 STATUS=$6 OUTPUT=$7 HASH_STATUS=$8
  : > calls
  bash ./verify.sh "$mode" > log 2>&1 || actual=$?
  if [ "$actual" -ne "$expected" ] || [ "$(wc -l < calls)" -ne "$count" ]; then
    echo "FAIL $scenario (exit $actual, calls $(wc -l < calls))" >&2
    exit 1
  fi
  echo "PASS $scenario"
}

check full '' 0 8 0 0 '' 0
check quick quick 0 1 0 0 '' 0
check bare-decision quick 0 1 1 0 '==> SHOW' 0
check launch-error quick 1 1 1 126 '' 0
check missing-decision quick 1 1 1 0 'no decision' 0
check wrong-day-two '' 1 2 2 0 '==> SHOW: unexpected' 0
check wrong-status '' 1 3 3 1 '==> SHOW: unexpected' 0
check negative-launch-error '' 1 4 4 126 '==> NOT SHOWN: unexpected' 0
check negative-accepted '' 1 5 5 0 '==> SHOW: unexpected' 0
check negative-missing '' 1 6 6 1 'no decision' 0
check negative-status '' 1 7 7 0 '==> NOT SHOWN: unexpected' 0
check ambiguous '' 1 8 8 1 $'==> SHOW: first\n==> NOT SHOWN: second' 0
check hash-error '' 1 0 0 0 '' 1
