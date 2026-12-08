#!/bin/bash
# Purpose: submit queued z candidates one by one as slots free up.
# Run:     feed.sh queue.txt      (lines: <id> <evaluate.py arguments>)
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
while IFS= read -r line; do
  [ -z "$line" ] && continue
  until eval "$HERE/submit.sh $line"; do sleep 60; done
done < "$1"
