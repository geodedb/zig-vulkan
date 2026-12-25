#!/bin/bash
# Temporary: names the first failing test by its number.
part=$1
if [ "$part" = listen ]; then
    zig build test --summary all && echo "DIAG 0.0" && exit 0
    grep -q . /dev/null; echo "DIAG 95.0"; exit 1
fi
zig build test --summary none > first.log 2>&1
mapfile -t bins < <(find .zig-cache/o -name test -type f -perm -u+x | xargs -r ls -S)
[ "${#bins[@]}" -ge "$part" ] || { cat first.log; echo "DIAG 90.0"; exit 1; }
"${bins[$((part - 1))]}" --cache-dir=./.zig-cache > run.log 2>&1
rc=$?
cat run.log
[ "$rc" = 0 ] && echo "DIAG 0.0" && exit 0
awk 'match($0, /[0-9]+\/[0-9]+ /) { n = substr($0, RSTART, RLENGTH); sub(/\/.*/, "", n); last = n }
     /FAIL/ && !f { f = last } END { if (!f) f = last; printf "DIAG %.1f\n", f / 10 }' run.log
exit 1
