#!/usr/bin/env bash
# Check the figures, clips and rooms under src/characters: scripts/check_figures.sh
#
# The generator's output must equal the tracked .vrm, .vrma and .room.glb files, none more and none fewer; a portrait,
# <name>.portrait.png, is not generated. Then, after
# the tarball's sha512 has matched the integrity its release notes print, the clips must be every figure times every
# gesture of figure's release's vocabulary, and `figure check` from that release runs on each figure,
# `figure check --as clip` on each clip and `figure check --as room` on each room. Needs uv, node (24 or newer, as the
# release asks), curl, openssl and tar. Bump the version and the integrity together, to the release the apps' figure
# tile runs.
set -euo pipefail
# A directory without a figure, a clip or a room is a failure, not an empty loop.
shopt -s failglob

VERSION='0.11.2'
INTEGRITY='sha512-7ubcRRiroZS35bRuh1rlIHqDJN5jWEp96v0U+kSH9sA0Tft6w9RacMm50kGyb9E9szcn/s4ZG3C8+GROHpQ5WQ=='
TARBALL_URL="https://github.com/overnightworks/figure/releases/download/v${VERSION}/overnightworks-figure-${VERSION}.tgz"

cd "$(git rev-parse --show-toplevel)"
work="$(mktemp --directory)"
trap 'rm -rf "${work}"' EXIT

uv run --no-project --python 3.14 scripts/write_figures.py "${work}/generated"
if ! diff --recursive --brief --exclude='*.md' --exclude='*.portrait.png' "${work}/generated" src/characters; then
    echo "src/characters/*.vrm, *.vrma and *.room.glb differ from the generator's output: run scripts/write_figures.py src/characters" >&2
    exit 1
fi

untracked="$(git ls-files --others src/characters)"
if [[ -n "${untracked}" ]]; then
    echo "untracked files under src/characters: ${untracked}" >&2
    exit 1
fi

curl --proto '=https' --proto-redir '=https' --fail --silent --show-error --location \
    --output "${work}/figure.tgz" "${TARBALL_URL}"
actual="sha512-$(openssl dgst -sha512 -binary "${work}/figure.tgz" | base64 --wrap=0)"
if [[ "${actual}" != "${INTEGRITY}" ]]; then
    echo "figure ${VERSION}: the tarball's integrity is ${actual}, not the pinned one" >&2
    exit 1
fi

mkdir "${work}/release"
tar --extract --gzip --file "${work}/figure.tgz" --directory "${work}/release"

gestures="$(node -p 'require(process.argv[1]).gestures.join("\n")' "${work}/release/package/dist/figure-vocabulary.json")"
expected="$(for figure in src/characters/*.vrm; do
    for gesture in ${gestures}; do
        echo "${figure%.vrm}.${gesture}.vrma"
    done
done | sort)"
if ! diff <(echo "${expected}") <(printf '%s\n' src/characters/*.vrma | sort); then
    echo "src/characters/*.vrma are not every figure times every gesture of figure ${VERSION} (< expected, > found)" >&2
    exit 1
fi

for figure in src/characters/*.vrm; do
    node "${work}/release/package/dist/bin.js" check "${figure}"
done
for clip in src/characters/*.vrma; do
    node "${work}/release/package/dist/bin.js" check --as clip "${clip}"
done
for room in src/characters/*.room.glb; do
    node "${work}/release/package/dist/bin.js" check --as room "${room}"
done
