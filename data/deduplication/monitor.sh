#!/usr/bin/env bash
set -u

root="${1:-data/pretraining/fineweb/dedup}"
reports="$root/reports"
work="$root/intermediate/near"
printf 'utc\tsum_rss_kib\tmax_rss_kib\tdata_free_bytes\tcheckpoint_free_bytes\n' > "$reports/resource-samples.tsv"
while test ! -e "$reports/full-exit.txt"; do
    parent=$(sed -n 's/.*"pid": \([0-9][0-9]*\).*/\1/p' "$reports/status.json")
    if test -n "$parent"; then
        read -r sum peak < <(ps -eo pid=,ppid=,rss= | awk -v p="$parent" '$1==p || $2==p {sum+=$3; if($3>max)max=$3} END {print sum+0,max+0}')
        data_free=$(df -B1 --output=avail "$root" | tail -1 | tr -d ' ')
        work_free=$(df -B1 --output=avail "$work" | tail -1 | tr -d ' ')
        printf '%s\t%s\t%s\t%s\t%s\n' "$(date -u +%FT%TZ)" "$sum" "$peak" "$data_free" "$work_free" >> "$reports/resource-samples.tsv"
    fi
    sleep 10
done
if test "$(cat "$reports/full-exit.txt")" = 0; then
    .venv/bin/python -m data.deduplication.verify && .venv/bin/python -m data.deduplication.reporting
fi
