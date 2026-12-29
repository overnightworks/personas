import hashlib
import shutil
import subprocess
import tomllib
from pathlib import Path
from typing import Any

import pytest
from agents.member import FigureRef

from figures.figure_gesture import Gesture
from tests.support.scripts import run_from
from write_figures import WARDROBES

SCRIPT = Path(__file__).parents[2] / "scripts" / "figure_release_notes.sh"
VERSION = "2026.11.12.1"


def digest(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def noted(notes: str, key: str) -> dict[str, dict[str, Any]]:
    """The `key` table of every agent's line, each line read as the runner's TOML."""
    lines = (line.split(": ", 1) for line in notes.splitlines() if f": {key} = " in line)
    return {name: tomllib.loads(line)[key] for name, line in lines}


def tree_with(root: Path, figures: dict[str, bytes]) -> Path:
    (root / "scripts").mkdir()
    shutil.copy2(SCRIPT, root / "scripts" / SCRIPT.name)
    characters = root / "src" / "characters"
    characters.mkdir(parents=True)
    for name, content in figures.items():
        (characters / name).write_bytes(content)
    return root


def released(name: str, content: bytes) -> dict[str, str]:
    """The reference the runner's configuration takes for one released file."""
    url = f"https://github.com/overnightworks/personas/releases/download/v{VERSION}/{name}"
    return {"url": url, "sha256": digest(content)}


def test_the_notes_hold_one_line_per_figure_in_name_order_with_its_address_digest_and_clips(tmp_path):
    files = {
        "zeta.vrm": b"the bytes of zeta",
        "alpha.vrm": b"the bytes of alpha",
        "alpha.wave.vrma": b"the wave of alpha",
        "alpha.md": b"not a figure",
    }
    tree = tree_with(tmp_path, files)

    result = run_from(tree, SCRIPT, VERSION)

    assert result.returncode == 0
    figures = noted(result.stdout, "figure")
    assert list(figures) == ["alpha", "zeta"]
    assert figures == {
        "alpha": released("alpha.vrm", files["alpha.vrm"])
        | {"gestures": {"wave": released("alpha.wave.vrma", files["alpha.wave.vrma"])}},
        "zeta": released("zeta.vrm", files["zeta.vrm"]),
    }


def test_the_notes_hold_one_line_per_room_in_name_order_with_its_address_and_digest(tmp_path):
    rooms = {"zeta.room.glb": b"the room of zeta", "alpha.room.glb": b"the room of alpha"}
    tree = tree_with(tmp_path, {"alpha.vrm": b"the bytes of alpha"} | rooms)

    result = run_from(tree, SCRIPT, VERSION)

    assert result.returncode == 0
    lines = noted(result.stdout, "room")
    assert list(lines) == ["alpha", "zeta"]
    assert lines == {name: released(f"{name}.room.glb", rooms[f"{name}.room.glb"]) for name in ("alpha", "zeta")}


def test_the_notes_hold_one_line_per_portrait_ready_for_the_video_services_look_file(tmp_path):
    portraits = {"zeta.portrait.png": b"the face of zeta", "alpha.portrait.png": b"the face of alpha"}
    tree = tree_with(tmp_path, {"alpha.vrm": b"the bytes of alpha"} | portraits)

    result = run_from(tree, SCRIPT, VERSION)

    assert result.returncode == 0
    looks = tomllib.loads("\n".join(line for line in result.stdout.splitlines() if ".portrait.png" in line))
    assert list(looks) == ["alpha", "zeta"]
    assert looks == {name: released(f"{name}.portrait.png", portraits[f"{name}.portrait.png"]) for name in looks}


@pytest.mark.parametrize("absent", ["room", "portrait"])
def test_a_tree_without_a_room_or_portrait_file_has_no_section_for_it(tmp_path, absent):
    tree = tree_with(tmp_path, {"alpha.vrm": b"the bytes of alpha"})

    result = run_from(tree, SCRIPT, VERSION)

    assert result.returncode == 0
    assert absent not in result.stdout


def test_the_notes_open_with_a_heading(tmp_path):
    tree = tree_with(tmp_path, {"alpha.vrm": b"the bytes of alpha"})

    result = run_from(tree, SCRIPT, VERSION)

    assert result.stdout.startswith("#")


def test_each_shipped_figure_line_is_one_the_runner_takes_and_carries_its_clips():
    characters = SCRIPT.parents[1] / "src/characters"

    result = subprocess.run([str(SCRIPT), VERSION], capture_output=True, text=True, check=False)

    figures = {name: FigureRef.model_validate(table) for name, table in noted(result.stdout, "figure").items()}
    assert sorted(figures) == sorted(wardrobe.name.lower() for wardrobe in WARDROBES)
    for name, figure in figures.items():
        assert figure.sha256 == digest((characters / f"{name}.vrm").read_bytes())
        assert {gesture.value: clip.sha256 for gesture, clip in figure.gestures.items()} == {
            gesture.value: digest((characters / f"{name}.{gesture}.vrma").read_bytes()) for gesture in Gesture
        }


def test_the_shipped_portrait_line_carries_the_digest_of_its_file():
    portrait = SCRIPT.parents[1] / "src/characters/mozart.portrait.png"

    result = subprocess.run([str(SCRIPT), VERSION], capture_output=True, text=True, check=False)

    [line] = [line for line in result.stdout.splitlines() if line.startswith("mozart = ")]
    assert tomllib.loads(line) == {"mozart": released(portrait.name, portrait.read_bytes())}


def test_a_missing_version_is_refused_and_named(tmp_path):
    tree = tree_with(tmp_path, {"alpha.vrm": b"the bytes of alpha"})

    result = run_from(tree, SCRIPT)

    assert result.returncode != 0
    assert "version" in result.stderr
    assert not result.stdout


@pytest.mark.parametrize("figures", [{}, {"alpha.md": b"a character, not a figure"}])
def test_a_tree_without_a_figure_file_is_refused_and_named(tmp_path, figures):
    tree = tree_with(tmp_path, figures)

    result = run_from(tree, SCRIPT, VERSION)

    assert result.returncode != 0
    assert "figure" in result.stderr
    assert not result.stdout


@pytest.mark.parametrize(
    "unreadable",
    ["beta.vrm", "alpha.wave.vrma", "alpha.room.glb", "alpha.portrait.png"],
    ids=["a figure", "a clip", "a room", "a portrait"],
)
def test_a_released_file_that_cannot_be_read_fails_the_notes(tmp_path, unreadable):
    tree = tree_with(tmp_path, {"alpha.vrm": b"the bytes of alpha"})
    (tree / "src/characters" / unreadable).symlink_to(tree / "missing")

    result = run_from(tree, SCRIPT, VERSION)

    assert result.returncode != 0
