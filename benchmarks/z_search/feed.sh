#!/bin/bash
# Purpose: submit queued z candidates one by one as slots free up.
# Run:     feed.sh queue.txt      (lines: <id> <evaluate.py arguments>)
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
while IFS= read -r line; do
  [ -z "$line" ] && continue
  prefix=""
  case "$line" in CLONE=*) prefix=${line%% *}; line=${line#* } ;; esac
  until eval "$prefix $HERE/submit.sh $line"; do sleep 60; done
done < "$1"
