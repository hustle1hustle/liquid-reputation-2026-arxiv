#!/usr/bin/env bash
# SYNTHETIC package: verify the shipped Jolt proofs with the shipped verifier.
# No build, no network. First run derives the transparent Dory URS (seconds) and
# caches it; later runs reuse it.
#   ./verify.sh            honest answers for 3 days + 5 attacks that must be refused
#   ./verify.sh quick      only today's answer (day 3)
set -euo pipefail
trap 'echo "Demo command failed." >&2' ERR
cd "$(dirname "$0")"
case "$(uname -s)-$(uname -m)" in
  Darwin-arm64) BIN=./bin/partner-verify-macos-arm64 ;;
  *) echo "no prebuilt verifier for $(uname -s)-$(uname -m) yet (Linux path pending); see TRANSCRIPT.txt"; exit 2 ;;
esac
export JOLT_GUEST_DIR="$PWD/elf" UCP_DIR="$PWD/proofs" UNANCHORED=1
export PARTNER_STORE=synthetic-store.example PARTNER_PRODUCT=hero
D1=20260924; D2=20260925; D3=20260926
P1="$(cat proofs/prev-for-$D3.txt)"   # what a partner displayed after day 1
echo "== SYNTHETIC data. proof files (sha256) =="
shasum -a 256 proofs/*.bin
echo "== guest programs (sha256) =="
shasum -a 256 elf/*.elf
run() {
  local expected=$1 title=$2 expected_status=0 status=0 output decision
  shift 2
  if [ "$expected" = "NOT SHOWN" ]; then expected_status=1; fi
  printf '\n### %s\n' "$title"
  output=$("$@" 2>&1) || status=$?
  printf '%s\nexit=%s\n' "$output" "$status"
  # Retain every decision line so a missing or repeated decision also fails.
  decision=$(printf '%s\n' "$output" | sed -n '/^==>/{s/:.*//;p;}')
  if [ "$status" -ne "$expected_status" ] || [ "$decision" != "==> $expected" ]; then
    printf 'Failed %s. Expected exit %s and one %s decision.\n' "$title" "$expected_status" "$expected" >&2
    exit 1
  fi
}
if [ "${1:-}" = "quick" ]; then
  run SHOW "day 3 answer" env PARTNER_EPOCH=$D3 PARTNER_PREV="$P1" $BIN proofs/answer-$D3.bin; exit
fi
run SHOW "day 1: first answer"                         env PARTNER_EPOCH=$D1 $BIN proofs/answer-$D1.bin
run "NO UPDATE" "day 2: one new review, below k for a change" env PARTNER_EPOCH=$D2 PARTNER_PREV="$P1" $BIN proofs/answer-$D2.bin
run SHOW "day 3: five more reviews"                    env PARTNER_EPOCH=$D3 PARTNER_PREV="$P1" $BIN proofs/answer-$D3.bin
export PARTNER_EPOCH=$D3 PARTNER_PREV="$P1"
run "NOT SHOWN" "ATTACK answer edited after the proof (must be refused)"          $BIN proofs/attack-answer-edited.bin
run "NOT SHOWN" "ATTACK negative review dropped, forger claims ok (must be refused)" $BIN proofs/attack-review-dropped.bin
run "NOT SHOWN" "ATTACK shown on another product page (must be refused)"          env PARTNER_PRODUCT=other-0 $BIN proofs/answer-$D3.bin
run "NOT SHOWN" "ATTACK day 1 answer served as today's (must be refused)"         $BIN proofs/answer-$D1.bin
run "NOT SHOWN" "ATTACK store deleted a negative review overnight (must be refused)" env DAY_BUNDLE=proofs/attack-day-deleted.bin $BIN proofs/attack-day-deleted-answer.bin
