#!/bin/bash
S="<SCRATCH>"; K="$S/kvenv/Scripts/kaggle.exe"
cd "<REPO>/tmp"
for d in "$@"; do d="kaggle_accounts/$d"; n=$(basename "$d" | tr " " "_"); [ "$(wc -c < "$d/access_token.txt")" -lt 20 ] && continue
  export KAGGLE_API_TOKEN="$(tr -d '\r\n ' < "$d/access_token.txt")"
  for ref in $("$K" kernels list --mine --page-size 100 2>/dev/null | awk '{print $1}' | grep -E "/(ppo|trpo|dqn|a2c)-cleaner-"); do
    name=${ref#*/}; v=1
    while :; do
      out="kaggle_downloads/$n/$name/v$v"; mkdir -p "$out"
      timeout 900 "$K" kernels output "$ref/$v" -p "$out" -q > "$out/_dl.log" 2>&1; rc=$?
      if [ $rc -ne 0 ]; then rm -rf "$out"; echo "$n $name versions=$((v-1)) (stop rc=$rc)"; break; fi
      seeds=$(ls "$out"/joy_benchmark/*/*/*/*/ 2>/dev/null | grep seed | tr '\n' ',')
      echo "$n $name v$v seeds=${seeds:-NONE} files=$(find "$out" -type f | wc -l)"
      v=$((v+1)); [ $v -gt 40 ] && break
    done
  done
done
echo DONE
