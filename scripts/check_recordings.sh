#!/usr/bin/env bash
# Show what the Analysis page finds for some recordings, to see why one is grey or has no MS2.
#
#   bash scripts/check_recordings.sh DATA_DIR NAME [NAME ...]
#
# NAME is part of a result's path, e.g. New-05-V2-ST11-13. For each matching result it prints
# the folders the page found (tracks, masks, ROI), the cell-channel image and the MS2 stack it
# found (None = not found), what the ROI file points to, and the files in each preprocess/ the
# page searches. Then the files under DATA_DIR whose names match. Nothing is changed.

set -euo pipefail
. "$(dirname "$0")/_site_common.sh"

[ $# -ge 2 ] || die "usage: bash scripts/check_recordings.sh DATA_DIR NAME [NAME ...]"
DATA_DIR=$1; shift
[ -d "$DATA_DIR" ] || die "$DATA_DIR is not a folder"

FOLDERS=()
LIST=${MS2_ANALYSIS_FOLDERS:-$HOME/ms2_analysis_folders.txt}
if [ -f "$LIST" ]; then
    while read -r line; do
        line=${line%%#*}; line=$(echo "$line" | xargs)
        [ -n "$line" ] && FOLDERS+=("$line")
    done <"$LIST"
fi
FOLDERS+=("${MS2_WORKSPACE:-$HOME/ms2_web}")

PY=${MS2_PYTHON:-python}
cd "$(dirname "$0")/.."
"$PY" -c 'import ms2.app.analysis' 2>/dev/null ||
    die "$PY has no ms2 package: activate the env, or set MS2_PYTHON in ~/.ms2_site.env"

"$PY" - "$DATA_DIR" "${#FOLDERS[@]}" "${FOLDERS[@]}" "$@" <<'EOF'
import glob, json, os, sys
from ms2.app.analysis import find_matrices, resolve

data_dir, n = sys.argv[1], int(sys.argv[2])
roots, names = sys.argv[3:3 + n], sys.argv[3 + n:]

def listing(folder):
    if not os.path.isdir(folder):
        return 'no such folder\n'
    files = sorted(os.listdir(folder))
    return '\n' + ''.join(f'        {f}\n' for f in files) if files else '(empty)\n'

found_any = set()
for root in roots:
    if not os.path.isdir(root):
        continue
    for csv in find_matrices(os.path.realpath(root)):
        hit = [n for n in names if n in csv]
        if not hit:
            continue
        found_any.update(hit)
        print(f'\n=== {csv}')
        try:
            rec = resolve(csv)
        except Exception as e:
            print(f'    not readable: {e}')
            continue
        for k in ('rec_dir', 'tracklets', 'masks_dir', 'roi', 'projection', 'ms2'):
            print(f'    {k:11} {rec.get(k)}')
        if rec.get('roi'):
            try:
                with open(rec['roi']) as f:
                    print(f'    ROI points to image: {json.load(f).get("projection")}')
            except (OSError, ValueError) as e:
                print(f'    ROI not readable: {e}')
        # where the page looks: preprocess/ of the result's and the masks' recording, and the
        # folder of the image it found
        folders = [os.path.join(rec['rec_dir'], 'preprocess')]
        if rec.get('masks_dir'):
            masks_rec = os.path.dirname(os.path.dirname(os.path.abspath(rec['masks_dir'])))
            folders.append(os.path.join(masks_rec, 'preprocess'))
        if rec.get('projection'):
            folders.append(os.path.dirname(os.path.abspath(rec['projection'])))
        for folder in dict.fromkeys(folders):
            print(f'    files in {folder}: {listing(folder)}', end='')
for n in names:
    if n not in found_any:
        print(f'\n=== {n}: no result with this name in {", ".join(roots)}')

print('\n--- in the data folder')
for n in names:
    base = n.split('-ST')[0]
    hits = sorted(p for p in glob.glob(os.path.join(glob.escape(data_dir), '**', f'*{base}*'),
                                       recursive=True) if os.path.isfile(p))
    print(f'    matching {base}:' + ''.join(f'\n        {p}' for p in hits[:30]) if hits else
          f'    matching {base}: nothing')
EOF
