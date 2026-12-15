#!/usr/bin/env bash
# summarize /proc/<pid>/smaps: Rss/Anonymous/Swap per backing file (anon mappings grouped), plus smaps_rollup
# usage: smaps_summary.sh <pid>
awk '
/^[0-9a-f]+-[0-9a-f]+ / { name = ($6 == "" ? "[anon]" : $6); if (name ~ /^\[stack/) name="[stack]"; next }
$1 == "Rss:"       { rss[name] += $2 }
$1 == "Anonymous:" { anon[name] += $2 }
$1 == "Swap:"      { swap[name] += $2 }
$1 == "Size:"      { size[name] += $2; cnt[name]++ }
END { for (n in rss) printf "%8.1f %8.1f %8.1f %5d  %s\n", rss[n]/1024, anon[n]/1024, size[n]/1024, cnt[n], n }
' "/proc/$1/smaps" | sort -rn | head -${TOP:-12} | awk 'BEGIN{print "  rss_mb anon_mb size_mb nmaps path"}{print}'
awk '$1 ~ /^(Rss|Anonymous|Pss_Anon|Pss_File|Swap):/ {printf "%s %.1f MB  ", $1, $2/1024} END{print ""}' "/proc/$1/smaps_rollup"
