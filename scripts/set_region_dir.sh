#!/usr/bin/env bash
# Set the folder where the site keeps the segments saved from the Analysis page.
#
#   bash scripts/set_region_dir.sh DIR [PORT]
#
# The segments go to DIR/region_and_segment/<DDMMYY>/, and the page loads them from there.
# The setting is saved in ~/.ms2_site.env as MS2_REGION_ROOT, so every later start_site.sh uses
# it. With PORT, the site on that port is restarted to use it now; otherwise restart it yourself.
# Segment files copied from another server name their recordings by that server's paths.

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

if [ -n "$PORT" ]; then
    bash "$(dirname "$0")/stop_site.sh" "$PORT"
    bash "$(dirname "$0")/start_site.sh" "$PORT"
else
    say "restart the site to use it: bash scripts/stop_site.sh PORT && bash scripts/start_site.sh PORT"
fi
