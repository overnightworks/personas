#!/usr/bin/env bash
# Print the release notes' figure, room and portrait lines: scripts/figure_release_notes.sh <version>
#
# One line per src/characters/*.vrm and per src/characters/*.room.glb in name order, ready for the runner's TOML: the
# address the file has in the release v<version> and the sha256 of the file as checked out. A figure's line carries its
# clips, src/characters/<name>.<gesture>.vrma, as `gestures`. One line per src/characters/*.portrait.png follows, ready
# for the video service's look file. The release workflow publishes those very files.
set -euo pipefail
shopt -s nullglob

RELEASE_URL='https://github.com/overnightworks/personas/releases/download'

if [[ "$#" -ne 1 || -z "$1" ]]; then
    echo "usage: $0 <version>: the release's version is missing" >&2
    exit 2
fi
version="$1"

cd "$(dirname "${BASH_SOURCE[0]}")/.."
figures=(src/characters/*.vrm)
rooms=(src/characters/*.room.glb)
portraits=(src/characters/*.portrait.png)
# A directory without a figure is a failure, not an empty loop.
if [[ "${#figures[@]}" -eq 0 ]]; then
    echo "no figure file under src/characters" >&2
    exit 1
fi

# The TOML table that names the released file $1.
reference() {
    local file="$1" digest
    digest="$(sha256sum "${file}")" || return
    echo "{ url = \"${RELEASE_URL}/v${version}/$(basename "${file}")\", sha256 = \"${digest%% *}\""
}

echo "## Agent figures"
echo
echo "Each line is an agent's \`figure\` for the runner's configuration: paste it, without the name and its colon, into that agent's \`[[agents]]\` entry:"
echo
for figure in "${figures[@]}"; do
    name="$(basename "${figure}" .vrm)"
    gestures=()
    for clip in "src/characters/${name}".*.vrma; do
        gesture="$(basename "${clip}" .vrma)"
        gestures+=("${gesture#"${name}".} = $(reference "${clip}") }")
    done
    line="$(reference "${figure}")"
    if [[ "${#gestures[@]}" -gt 0 ]]; then
        joined="$(printf ', %s' "${gestures[@]}")"
        line+=", gestures = { ${joined:2} }"
    fi
    echo "${name}: figure = ${line} }"
done

# A character may have no room; the lines are then none.
if [[ "${#rooms[@]}" -gt 0 ]]; then
    echo
    echo "## Agent rooms"
    echo
    echo "Each line is an agent's \`room\` for the runner's configuration, beside its \`figure\`: paste it, without the name and its colon, into that agent's \`[[agents]]\` entry:"
    echo
    for room in "${rooms[@]}"; do
        name="$(basename "${room}" .room.glb)"
        line="$(reference "${room}")"
        echo "${name}: room = ${line} }"
    done
fi

# A character may have no portrait; the lines are then none.
if [[ "${#portraits[@]}" -gt 0 ]]; then
    echo
    echo "## Agent portraits"
    echo
    echo "Each line is a look for the video service's look file, under the name an agent's \`video_look\` gives: paste it, renamed if that name differs, above the file's first table:"
    echo
    for portrait in "${portraits[@]}"; do
        name="$(basename "${portrait}" .portrait.png)"
        line="$(reference "${portrait}")"
        echo "${name} = ${line} }"
    done
fi
