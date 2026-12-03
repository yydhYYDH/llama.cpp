#!/bin/sh
# Check that every open row of docs/moe-migration-checklist.md has a live owner.
#
# The failure this guards against is the Lead forgetting to hand out work, or
# believing a row is in progress when nothing is running on it. It reads only
# local facts: the checklist, the git worktrees, and their last commit time.
#
# Exit 0: every open row has a live owner, nothing to dispatch.
# Exit 2: something needs the Lead to act. The printed lines say what.
#
# Usage: scripts/moe-dispatch-check.sh [idle-minutes]
set -u

root=$(cd "$(dirname "$0")/.." && pwd)
list="$root/docs/moe-migration-checklist.md"
idle_limit=${1:-20}
now=$(date +%s)
needs_action=0

[ -f "$list" ] || { echo "missing $list" >&2; exit 1; }

# Rows carry a machine readable tag: <!-- owner: NAME | worktree: DIR | commit: SHA -->
# A row with no tag and no [x] is undispatched.
rows=$(grep -n '^- \[' "$list" | sed 's/^[0-9]*://')

open_no_owner=0
idle_owner=0
done_rows=0
open_rows=0

printf '%-9s %-10s %-28s %s\n' STATUS OWNER WORKTREE NOTE
printf '%s\n' '-------------------------------------------------------------------------------'

old_ifs=$IFS
IFS='
'
for row in $rows; do
    IFS=$old_ifs
    mark=$(printf '%s' "$row" | sed -n 's/^- \[\(.\)\].*/\1/p')
    title=$(printf '%s' "$row" | sed -n 's/^- \[.\] \*\*\([^*]*\)\*\*.*/\1/p')
    [ -n "$title" ] || continue
    tag=$(printf '%s' "$row" | sed -n 's/.*<!-- *\(.*\) *-->.*/\1/p')
    owner=$(printf '%s' "$tag" | sed -n 's/.*owner: *\([a-z0-9_-]*\).*/\1/p')
    wt=$(printf '%s' "$tag" | sed -n 's/.*worktree: *\([^ |]*\).*/\1/p')
    commit=$(printf '%s' "$tag" | sed -n 's/.*commit: *\([0-9a-f]*\).*/\1/p')

    case "$mark" in
    x)
        done_rows=$((done_rows + 1))
        if [ -z "$commit" ]; then
            printf '%-9s %-10s %-28s %s\n' "NO-EVID" "${owner:--}" "${wt:--}" "$title: marked done without a commit"
            needs_action=1
        else
            printf '%-9s %-10s %-28s %s\n' "done" "$owner" "$commit" "$title"
        fi
        continue
        ;;
    esac

    if [ "$mark" = "!" ]; then
        open_rows=$((open_rows + 1))
        printf '%-9s %-10s %-28s %s\n' "blocked" "-" "-" "$title: waiting on evidence, no owner on purpose"
        continue
    fi

    open_rows=$((open_rows + 1))
    if [ -z "$owner" ]; then
        printf '%-9s %-10s %-28s %s\n' "UNDISPATCH" "-" "-" "$title: nobody owns this row"
        open_no_owner=$((open_no_owner + 1))
        needs_action=1
        continue
    fi
    if [ -z "$wt" ] || [ ! -d "$wt" ]; then
        printf '%-9s %-10s %-28s %s\n' "NO-WORKTREE" "$owner" "${wt:--}" "$title: owner has no worktree"
        needs_action=1
        idle_owner=$((idle_owner + 1))
        continue
    fi
    # a freshly created worktree inherits main's last commit time, so measure from
    # whichever is later: the last commit, or the worktree itself being created
    last=$(git -C "$wt" log -1 --format=%ct 2>/dev/null || echo 0)
    born=$(stat -c %Y "$wt/.git" 2>/dev/null || stat -f %m "$wt/.git" 2>/dev/null || echo 0)
    [ "$born" -gt "$last" ] && last=$born
    dirty=$(git -C "$wt" status --porcelain 2>/dev/null | wc -l | tr -d ' ')
    age=$(( (now - last) / 60 ))
    if [ "$age" -gt "$idle_limit" ] && [ "$dirty" -eq 0 ]; then
        printf '%-9s %-10s %-28s %s\n' "IDLE" "$owner" "${age}min" "$title: no commit for ${age}min and no changes, re-dispatch or take over"
        idle_owner=$((idle_owner + 1))
        needs_action=1
    else
        printf '%-9s %-10s %-28s %s\n' "live" "$owner" "${age}min/${dirty}d" "$title"
    fi
    IFS='
'
done
IFS=$old_ifs

printf '\n%s\n' '-------------------------------------------------------------------------------'
printf 'rows: %s done, %s open   owners: %s undispatched, %s idle\n' \
    "$done_rows" "$open_rows" "$open_no_owner" "$idle_owner"

if [ "$needs_action" -eq 1 ]; then
    printf '\nACTION REQUIRED: dispatch or re-dispatch the rows marked above.\n'
    exit 2
fi
printf '\nNo action needed.\n'
exit 0
