#!/bin/sh
set -eu
cd "$(dirname "$0")"
export JOBS="${JOBS:-4}"
case "${1:-check}" in
  full)
    node screen.js
    node batch.js
    node shadow.js
    node single.js
    node follow.js
    node repeat.js
    ;;
  check) ;;
  *) printf '%s\n' 'Usage: sh run.sh [check|full]' >&2; exit 2;;
esac
python3 -W error analyze.py
python3 -W error more.py
python3 -W error confirm.py
node verify.js
node examples.js
node build.js
