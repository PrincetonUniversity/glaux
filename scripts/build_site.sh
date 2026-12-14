#!/usr/bin/env bash
# Assemble the results viewer into _site/ (git-ignored): site/index.html plus
# results/*.csv and results/index.json, the list of CSV names the page loads.
# GitHub Pages deploys _site/ (.github/workflows/pages.yml).  To preview:
#
#     scripts/build_site.sh && python3 -m http.server -d _site 8000
#
# Usage: build_site.sh [OUTPUT_DIR]     (default: <repo>/_site)
set -euo pipefail

repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
out=${1:-$repo/_site}

rm -rf "$out"
mkdir -p "$out/results"
cp "$repo/site/index.html" "$out/index.html"

names=()
for f in "$repo"/results/*.csv; do
    [ -e "$f" ] || continue
    cp "$f" "$out/results/"
    names+=("$(basename "$f")")
done

json="["
sep=""
for n in "${names[@]+"${names[@]}"}"; do
    json+="$sep\"$n\""
    sep=","
done
json+="]"
printf '%s\n' "$json" > "$out/results/index.json"

echo "wrote $out (${#names[@]} CSV files)"
