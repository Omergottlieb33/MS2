#!/usr/bin/env bash
# Make the images the Analysis page reads from a recording, for the results that lack them:
#   - the cell-channel image it draws on (SUM_C2-<rec>.tif, the cell channel summed over Z).
#     Without it the result is grey: "no cell-channel image was found to draw on"
#   - the background-subtracted MS2 stack (C1-<rec>_bg_removed.tif), which its MS2 spots are
#     read from
#
#   bash scripts/make_cell_images.sh DATA_DIR [--dry-run] [RESULTS_FOLDER ...]
#
# They are missing when the recording has no preprocess/ copy and its ROI files point to images
# that aren't on this server (e.g. paths on the old server). The page's own lookup decides what is
# missing. For each such recording this finds its CZI under DATA_DIR by name (<recording>.czi; the
# one in the same stage folder if several match), reads it once and writes the missing files into
# <recording>/preprocess/, as the pipeline does. The image takes a minute or two; the MS2
# background subtraction several minutes more.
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
        if rec['projection'] and rec['ms2']:
            continue                    # the page has both
        if not rec['masks_dir']:
            no_tracks += 1              # grey for another reason: no tracks or masks
            continue
        # where the page looks: the image in preprocess/ of the recording its masks belong to,
        # the MS2 stack in preprocess/ of the result's recording (ms2/app/analysis.py)
        masks_rec = os.path.dirname(os.path.dirname(os.path.abspath(rec['masks_dir'])))
        proj_dir = None if rec['projection'] else os.path.join(masks_rec, 'preprocess')
        ms2_dir = None if rec['ms2'] else os.path.join(rec['rec_dir'], 'preprocess')
        if (proj_dir, ms2_dir) in seen:
            continue
        seen.add((proj_dir, ms2_dir))
        name = os.path.basename(masks_rec)
        found = czis.get(name) or czis.get(rec['name']) or []
        if len(found) > 1:
            stage = os.path.basename(os.path.dirname(masks_rec))
            found = [c for c in found if os.path.basename(os.path.dirname(c)) == stage] or found
        unwritable = [os.path.dirname(d) for d in (proj_dir, ms2_dir)
                      if d and not os.access(os.path.dirname(d), os.W_OK)]
        if len(found) != 1:
            problems.append(f'{masks_rec}: ' + (f'no {name}.czi under {data_dir}' if not found else
                            'several CZIs match:' + ''.join(f'\n        {c}' for c in found)))
        elif unwritable:
            problems.append(f'{unwritable[0]}: not writable by you')
        else:
            todo.append((found[0], proj_dir, ms2_dir))

n_img = sum(1 for _, p, _ in todo if p)
n_ms2 = sum(1 for _, _, m in todo if m)
print(f'    {len(todo)} recordings need files: {n_img} the cell-channel image, {n_ms2} the MS2 stack')
made = 0
for i, (czi, proj_dir, ms2_dir) in enumerate(todo, 1):
    print(f'    [{i}/{len(todo)}] {czi}', flush=True)
    if proj_dir:
        print(f'        image     -> {proj_dir}')
    if ms2_dir:
        print(f'        MS2 stack -> {ms2_dir}')
    if dry:
        continue
    start = time.time()
    try:
        from ms2.preprocess import (BG_RADIUS, CELL_CHANNEL, MS2_CHANNEL, load_czi,
                                    projection_path, subtract_background_stack, write_imagej,
                                    write_projection)
        stem = os.path.splitext(os.path.basename(czi))[0]
        data = load_czi(czi)
        if proj_dir:
            os.makedirs(proj_dir, exist_ok=True)
            write_projection(projection_path(proj_dir, stem), data[:, CELL_CHANNEL])
            print(f'        made SUM_C2-{stem}.tif ({time.time() - start:.0f} s)', flush=True)
        if ms2_dir:
            os.makedirs(ms2_dir, exist_ok=True)
            write_imagej(os.path.join(ms2_dir, f'C1-{stem}_bg_removed.tif'),
                         subtract_background_stack(data[:, MS2_CHANNEL], BG_RADIUS, None))
            print(f'        made C1-{stem}_bg_removed.tif ({time.time() - start:.0f} s)', flush=True)
    except Exception as e:
        problems.append(f'{czi}: failed ({e})')
        continue
    made += 1

if no_tracks:
    print(f'    {no_tracks} results lack tracks or masks too: images alone won\'t show them')
for p in problems:
    print(f'    PROBLEM {p}')
if dry:
    print('    dry run: nothing made. Run again without --dry-run to make them.')
else:
    print(f'    done {made} of {len(todo)}' + ('. Press Refresh on the Analysis page.' if made else ''))
EOF
