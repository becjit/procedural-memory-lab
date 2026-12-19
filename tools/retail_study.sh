#!/bin/sh
# Explicit public download. Reuse complete local files on subsequent runs.
set -eu
cd "$(dirname "$0")/.."
umask 077
source_dir=artifacts/qwen-retail
mkdir -p "$source_dir"
base=$(python3.11 - <<'PY'
from experiment.profile.retail_study import plan
p = plan()
print("https://huggingface.co/datasets/" + p["dataset"] + "/resolve/" + p["revision"])
PY
)
tmp=$(mktemp -d "$source_dir/.fetch-XXXXXX")
trap 'rm -f "$tmp"/trial_?.jsonl; rmdir "$tmp"' EXIT
for i in 1 2 3; do
    name=trial_${i}.jsonl
    if [ ! -e "$source_dir/$name" ]; then
        echo "Fetching $name from $base"
        curl -fsSL --proto '=https' --retry 2 --connect-timeout 10 --max-time 180 \
            "$base/$name" -o "$tmp/$name"
        ln "$tmp/$name" "$source_dir/$name"
    fi
done
./pm-lab subflows-retail "$source_dir"
