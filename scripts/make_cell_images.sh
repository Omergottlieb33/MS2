#!/usr/bin/env bash
# Make the cell-channel images the Analysis page draws on, for the results that lack one.
#
#   bash scripts/make_cell_images.sh DATA_DIR [--dry-run] [RESULTS_FOLDER ...]
#
# A result is grey on the page ("no cell-channel image was found to draw on") when its
# recording has no preprocess/SUM_C2-*.tif and its ROI files point to an image that isn't on
# this server (e.g. a path on the old server). For each such recording this finds its CZI under
# DATA_DIR by name (<recording>.czi; the one in the same stage folder if several match) and
# writes <recording>/preprocess/SUM_C2-<recording>.tif from it: the cell channel summed over Z,
# what the pipeline makes. Only that image is made, a minute or two per recording.
#
# RESULTS_FOLDER: the folders to check (default: those in ~/ms2_analysis_folders.txt, and the
# workspace). --dry-run lists what would be made, without making it.
# Afterwards press Refresh on the Analysis page; no restart is needed.

set -euo pipefail
. "$(dirname "$0")/_site_common.sh"

[ $# -ge 1 ] || die "usage: bash scripts/make_cell_images.sh DATA_DIR [--dry-run] [RESULTS_FOLDER ...]"
DATA_DIR=$1; shift
[ -d "$DATA_DIR" ] || die "$DATA_DIR is not a folder"
DRY=0
if [ "${1:-}" = --dry-run ]; then DRY=1; shift; fi

FOLDERS=("$@")
if [ ${#FOLDERS[@]} = 0 ]; then
    LIST=${MS2_ANALYSIS_FOLDERS:-$HOME/ms2_analysis_folders.txt}
    if [ -f "$LIST" ]; then
        while read -r line; do
            line=${line%%#*}; line=$(echo "$line" | xargs)
            [ -n "$line" ] && FOLDERS+=("$line")
        done <"$LIST"
    fi
    FOLDERS+=("${MS2_WORKSPACE:-$HOME/ms2_web}")
fi

PY=${MS2_PYTHON:-python}
REPO=$(cd "$(dirname "$0")/.." && pwd)
cd "$REPO"
"$PY" -c 'import ms2.app.analysis' 2>/dev/null ||
    die "$PY has no ms2 package: activate the env, or set MS2_PYTHON in ~/.ms2_site.env"

say "CZIs from $DATA_DIR; results from: ${FOLDERS[*]}"
"$PY" - "$DATA_DIR" "$DRY" "${FOLDERS[@]}" <<'EOF'
import os, sys, time
from ms2.app.analysis import find_matrices, resolve

data_dir, dry, roots = sys.argv[1], sys.argv[2] == '1', sys.argv[3:]

czis = {}
for dirpath, _, filenames in os.walk(data_dir):
    for n in filenames:
        if n.lower().endswith('.czi'):
            czis.setdefault(os.path.splitext(n)[0], []).append(os.path.join(dirpath, n))
print(f'    {sum(map(len, czis.values()))} CZI files found')

seen, todo, problems, no_tracks = set(), [], [], 0
for root in roots:
    if not os.path.isdir(root):
        print(f'    skipped {root}: not a folder')
        continue
    for csv in find_matrices(os.path.realpath(root)):
        try:
            rec = resolve(csv)
        except Exception as e:
            problems.append(f'{csv}: not readable ({e})')
            continue
        if rec['projection']:
            continue                    # the page has its image
        if not rec['masks_dir']:
            no_tracks += 1              # grey for another reason: no tracks or masks
            continue
        # where the page looks: preprocess/ of the recording its masks belong to
        rec_dir = os.path.dirname(os.path.dirname(os.path.abspath(rec['masks_dir'])))
        if rec_dir in seen:
            continue
        seen.add(rec_dir)
        name = os.path.basename(rec_dir)
        found = czis.get(name) or czis.get(rec['name']) or []
        if len(found) > 1:
            stage = os.path.basename(os.path.dirname(rec_dir))
            found = [c for c in found if os.path.basename(os.path.dirname(c)) == stage] or found
        if len(found) != 1:
            problems.append(f'{rec_dir}: ' + (f'no {name}.czi under {data_dir}' if not found else
                            'several CZIs match:' + ''.join(f'\n        {c}' for c in found)))
        elif not os.access(rec_dir, os.W_OK):
            problems.append(f'{rec_dir}: not writable by you')
        else:
            todo.append((found[0], os.path.join(rec_dir, 'preprocess')))

print(f'    {len(todo)} recordings need an image')
made = 0
for i, (czi, out) in enumerate(todo, 1):
    print(f'    [{i}/{len(todo)}] {czi}\n        -> {out}', flush=True)
    if dry:
        continue
    start = time.time()
    try:
        from ms2.preprocess import make_projection
        path = make_projection(czi, out)
    except Exception as e:
        problems.append(f'{czi}: failed ({e})')
        continue
    made += 1
    print(f'        made {os.path.basename(path)} in {time.time() - start:.0f} s', flush=True)

if no_tracks:
    print(f'    {no_tracks} results lack tracks or masks too: an image alone won\'t show them')
for p in problems:
    print(f'    PROBLEM {p}')
if dry:
    print('    dry run: nothing made. Run again without --dry-run to make them.')
else:
    print(f'    made {made} of {len(todo)}' + ('. Press Refresh on the Analysis page.' if made else ''))
EOF
