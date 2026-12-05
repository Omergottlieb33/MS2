#!/usr/bin/env bash
# Set the folder where the site keeps the segments saved from the Analysis page.
#
#   bash scripts/set_region_dir.sh DIR [PORT]
#
# The segments go to DIR/region_and_segment/<DDMMYY>/, and the page loads them from there.
# The setting is saved in ~/.ms2_site.env as MS2_REGION_ROOT, so every later start_site.sh uses
# it. With PORT, the site on that port is restarted to use it now; otherwise restart it yourself.
#
# Segment files copied from another server name their result (csv) and tracks by that server's
# paths, so the page wouldn't match them to a recording. Each one whose result isn't found here
# is matched to a result the site lists (the folders in ~/ms2_analysis_folders.txt and the
# workspace) by the end of its path: <recording>/<gene_expression...>/<file>.csv, and the stage
# folder above when that isn't enough. Its paths are then rewritten; the original is kept in
# DIR/region_and_segment_before_path_fix/. Copy the results over before running this.

set -euo pipefail
. "$(dirname "$0")/_site_common.sh"

[ $# -ge 1 ] || die "usage: bash scripts/set_region_dir.sh DIR [PORT]"
DIR=$(realpath -m "$1")
PORT=${2:-}
[ -z "$PORT" ] || check_port "$PORT"
ENV_FILE=$HOME/.ms2_site.env

mkdir -p "$DIR/region_and_segment" || die "can't make $DIR/region_and_segment"
[ -w "$DIR/region_and_segment" ] || die "$DIR/region_and_segment isn't writable by you"
n=$(find "$DIR/region_and_segment" -name '*.json' | wc -l)
say "segments folder: $DIR/region_and_segment ($n saved files in it)"

# replace the setting in ~/.ms2_site.env, keeping its other lines
touch "$ENV_FILE"
grep -v '^MS2_REGION_ROOT=' "$ENV_FILE" >"$ENV_FILE.tmp" || true
echo "MS2_REGION_ROOT=$DIR" >>"$ENV_FILE.tmp"
mv "$ENV_FILE.tmp" "$ENV_FILE"
say "saved in $ENV_FILE"

# ---------------------------------------------------------------- paths inside the segment files
if [ "$n" -gt 0 ]; then
    PY=${MS2_PYTHON:-python3}
    say "checking the paths in the $n segment files"
    "$PY" - "$DIR" "${MS2_ANALYSIS_FOLDERS:-$HOME/ms2_analysis_folders.txt}" \
            "${MS2_WORKSPACE:-$HOME/ms2_web}" <<'EOF'
import glob, json, os, shutil, sys

region_root, list_file, workspace = sys.argv[1:4]
seg_dir = os.path.join(region_root, 'region_and_segment')
backup_dir = os.path.join(region_root, 'region_and_segment_before_path_fix')

# the results the site lists, as the page finds them (ms2/app/analysis.py find_matrices)
roots = []
if os.path.isfile(list_file):
    with open(list_file) as f:
        roots = [line.split('#')[0].strip() for line in f]
roots = [os.path.realpath(r) for r in roots + [workspace] if r and os.path.isdir(r)]
SKIP = ('masks', 'masks_split', 'preprocess', 'tracklets')
results = []
for root in roots:
    for dirpath, dirnames, filenames in os.walk(root):
        if dirpath[len(root):].count(os.sep) >= 6:
            dirnames[:] = []
        dirnames[:] = [d for d in dirnames if not d.startswith(('.', '_')) and d not in SKIP]
        if os.path.basename(dirpath).startswith('gene_expression'):
            dirnames[:] = []
            results += [os.path.join(dirpath, n) for n in filenames
                        if n.startswith('gene_expression_results') and n.endswith('.csv')]
print(f'    {len(results)} results under {", ".join(roots) or "(no folders)"}')

def tail(path, k):
    return tuple(path.rstrip('/').split('/')[-k:])

def match(old):
    """The result here with the same end of path: 3 parts, or 4 (the stage folder) if needed."""
    for k in (3, 4):
        found = [r for r in results if tail(r, k) == tail(old, k)]
        if len(found) <= 1:
            return found
    return found

ok = fixed = 0
problems = []
for path in sorted(glob.glob(os.path.join(seg_dir, '*', '*.json'))):
    name = os.path.relpath(path, seg_dir)
    try:
        with open(path) as f:
            d = json.load(f)
    except (OSError, ValueError) as e:
        problems.append(f'{name}: not readable ({e})')
        continue
    old = d.get('csv') or ''
    if os.path.exists(old):
        ok += 1
        continue
    found = match(old)
    if len(found) != 1:
        problems.append(f'{name}: {"no result" if not found else f"{len(found)} results"} here '
                        f'match {old}' + ''.join(f'\n        {r}' for r in found))
        continue
    new = found[0]
    # the old and new paths share their end; what differs is the start, the same for the tracks
    k = 0
    while k < min(len(old), len(new)) and old[-1 - k] == new[-1 - k]:
        k += 1
    old_start, new_start = old[:len(old) - k], new[:len(new) - k]
    d['csv'] = new
    tracks = d.get('tracklets')
    if tracks and tracks.startswith(old_start):
        d['tracklets'] = new_start + tracks[len(old_start):]
        if not os.path.exists(d['tracklets']):
            print(f'    note: {name}: its tracks are not at {d["tracklets"]} (the result still matches)')
    keep = os.path.join(backup_dir, name)
    if not os.path.exists(keep):
        os.makedirs(os.path.dirname(keep), exist_ok=True)
        shutil.copy2(path, keep)
    with open(path, 'w') as f:
        json.dump(d, f, indent=2)
    fixed += 1
    print(f'    fixed {name}: {old_start} -> {new_start}')

print(f'    {ok} already right, {fixed} fixed, {len(problems)} not matched')
for p in problems:
    print(f'    NOT MATCHED {p}')
if fixed:
    print(f'    originals kept in {backup_dir}')
EOF
fi

if [ -n "$PORT" ]; then
    bash "$(dirname "$0")/stop_site.sh" "$PORT"
    bash "$(dirname "$0")/start_site.sh" "$PORT"
else
    say "restart the site to use it: bash scripts/stop_site.sh PORT && bash scripts/start_site.sh PORT"
fi
