#!/bin/bash
# Run from any directory on macOS. Only the four text reports are read.
set -eo pipefail
cd "$(dirname "$0")"
shopt -s nullglob

case "$*" in
    --once) once=1 ;;
    ""|--watch) once=0 ;;
    --open) once=0; /usr/bin/open "$PWD/dashboard.html" || echo 'Open dashboard.html in your browser.' ;;
    *) echo "Usage: bash dashboard.sh [--open | --once | --watch]" >&2; exit 2 ;;
esac
if [[ ! -x /usr/bin/jq ]]; then
    echo "This dashboard requires /usr/bin/jq." >&2
    exit 1
fi

tmp=""
trap 'if [[ -n "$tmp" ]]; then rm -f "$tmp"; fi' EXIT
trap 'exit 0' INT TERM HUP

reports=(config.json sessions.jsonl learning_curve.csv results.json)
signature() {
    local d file
    local files=()
    for d in 50m-runs/*; do
        [[ -d "$d" && ! -L "$d" ]] || continue
        for file in "${reports[@]}"; do
            [[ -f "$d/$file" && ! -L "$d/$file" ]] && files+=("$d/$file")
        done
    done
    # Inode changes detect atomic replacements within a single second.
    if (( ${#files[@]} )); then
        /usr/bin/stat -f '%N|%i|%z|%Fm' "${files[@]}"
    fi
}

read_runs() {
    local d file modified
    local paths
    for d in 50m-runs/*; do
        [[ -d "$d" && ! -L "$d" ]] || continue
        paths=()
        for file in "${reports[@]}"; do
            if [[ -f "$d/$file" && ! -L "$d/$file" && -r "$d/$file" ]]; then
                paths+=("$d/$file")
            else
                paths+=(/dev/null)
            fi
        done
        [[ "${paths[*]}" != "/dev/null /dev/null /dev/null /dev/null" ]] || continue
        modified=null
        if [[ "${paths[2]}" != /dev/null ]]; then
            modified=$(/usr/bin/stat -f '%m' "${paths[2]}") || return 1
        fi
        /usr/bin/jq -cn --arg name "${d##*/}" --argjson updated "$modified" \
            --rawfile cfg "${paths[0]}" --rawfile sessions "${paths[1]}" \
            --rawfile csv "${paths[2]}" --rawfile result "${paths[3]}" '
            def object: fromjson? | select(type == "object" and length > 0);
            # The trainer emits a numeric CSV, with empty fields between milestones.
            def rows:
                gsub("\r"; "") | split("\n") | map(select(length > 0)) |
                if length < 2 then [] else
                    (.[0] | split(",")) as $keys |
                    [.[1:][] | split(",") | select(length == ($keys | length)) |
                     . as $values |
                     reduce range($keys | length) as $i ({};
                        .[$keys[$i]] = ($values[$i] | (tonumber? | select(isfinite and (isnan | not))) // null)) |
                     select(.words != null and .step != null)]
                end;
            {name: $name, updated: $updated,
             config: (($cfg | object) // {}),
             session: ([$sessions | split("\n")[] | object | del(.executable)] | last // {}),
             rows: ($csv | rows), results: (($result | object) // null)}
        ' || return 1
    done
}

print_status() {
    /usr/bin/jq -r '
        def pct: if type == "number" then "\(. * 100000 | round / 1000)%" else "—" end;
        def loss: if type == "number" then "\(. * 1000000 | round / 1000000)" else "—" end;
        if (.runs | length) == 0 then "Waiting for a run in 50m-runs/."
        else .runs[] | .rows[-1] as $r |
            "\(.name)  " +
            (if $r then "\($r.words)/\(.config.words // "?") words" +
                (if .config.words > 0 then " (\($r.words / .config.words | pct))" else "" end) +
                "  |  step \($r.step)  |  validation loss \($r.val_loss | loss)  |  S10 slots \($r.val_slots | pct)  words \($r.val_words | pct)" +
                (if $r.s25_words != null then "  |  S25 words \($r.s25_words | pct)  valid \($r.s25_valid_words | pct)" else "" end)
             else "Waiting for the first evaluation." end) +
            (if .results then "  |  complete, fresh S25 \(.results.fresh_S25.word_accuracy | pct)  original greedy \(.results.original_S25.free_running_accuracy | pct)" else "" end)
        end'
}

last_change=$SECONDS
previous=""
first=1
if (( ! once )); then echo "Watching 50m-runs/ every 8 seconds. Ctrl+C here stops only the dashboard."; fi
while :; do
    if current=$(signature) && { (( first )) || [[ "$current" != "$previous" || ! -f dashboard-data.js ]]; }; then
        if data=$(read_runs | /usr/bin/jq -acs '{generated: (now | floor), runs: .}'); then
            tmp=$(/usr/bin/mktemp ./.dashboard-data.XXXXXX)
            printf 'window.trainingData = %s;\n' "$data" > "$tmp"
            /bin/mv -f "$tmp" ./dashboard-data.js
            tmp=""
            printf '%s  ' "$(date '+%H:%M:%S')"
            printf '%s\n' "$data" | print_status
            if (( once )) || printf '%s\n' "$data" | /usr/bin/jq -e \
                '(.runs | length) > 0 and all(.runs[]; .results != null)' >/dev/null; then
                exit 0
            fi
            previous=$current
            first=0
            last_change=$SECONDS
        else
            echo "Could not read a report. Keeping the previous dashboard snapshot." >&2
        fi
    fi
    if (( once )); then exit 1; fi
    if (( SECONDS - last_change >= 1800 )); then
        echo "No report changes for 30 minutes. Stopping the dashboard watcher."
        exit 0
    fi
    sleep 8
done
