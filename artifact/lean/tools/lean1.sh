#!/bin/zsh
# lean1.sh <file.lean> [cap_mb=6000] [timeout_s=600]
# Elaborate ONE Lean file, single-threaded, under a hard RSS cap and a timeout.
# macOS ignores `ulimit -v`, so a watchdog polls the process tree RSS and kills it at the cap.
# Elaborate one file: tools/lean1.sh Paper/Basic.lean
# Exit 137 = killed for memory, 124 = timeout. The project build is `lake build` from artifact/lean.
# This script elaborates one file on one thread. It does not call anything outside the repository.
# LEAN1_OUT=1: also write the module's .olean/.ilean into .lake/build/lib/lean (so the next file, elaborated on its
# own, imports this one); still one file, one thread, same cap and timeout.
set -u
F=$1; CAP=${2:-6000}; TO=${3:-600}
export PATH=$HOME/.elan/bin:$PATH LEAN_NUM_THREADS=1
cd "${0:A:h}/.."
OUT=()
if [[ "${LEAN1_OUT:-0}" == 1 ]]; then
  M=${F%.lean}; mkdir -p ".lake/build/lib/lean/${M:h}"
  OUT=(-o ".lake/build/lib/lean/$M.olean" -i ".lake/build/lib/lean/$M.ilean")
fi
lake env lean $OUT "$F" &
P=$!
start=$SECONDS
while kill -0 $P 2>/dev/null; do
  rss=$(ps -axo ppid=,pid=,rss= | awk -v p=$P '$1==p||$2==p {s+=$3} END {print int(s/1024)}')
  if (( rss > CAP )); then
    echo "lean1: $F over ${CAP} MB (rss ${rss} MB), killed" >&2
    pkill -9 -P $P 2>/dev/null; kill -9 $P 2>/dev/null; wait $P 2>/dev/null; exit 137
  fi
  if (( SECONDS - start > TO )); then
    echo "lean1: $F over ${TO}s, killed" >&2
    pkill -9 -P $P 2>/dev/null; kill -9 $P 2>/dev/null; wait $P 2>/dev/null; exit 124
  fi
  sleep 1
done
wait $P
