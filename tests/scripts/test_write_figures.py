import hashlib
from typing import TYPE_CHECKING

from figures.figure_gesture import Gesture
from write_figures import ROOMS, WARDROBES, main

if TYPE_CHECKING:
    from pathlib import Path


def digests(directory: Path) -> dict[str, str]:
    return {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(directory.iterdir())}


def test_the_writer_writes_each_personas_figure_and_clips_and_each_room(tmp_path):
    main([str(tmp_path / "characters")])

    personas = [wardrobe.name.lower() for wardrobe in WARDROBES]
    expected = [f"{name}.vrm" for name in personas]
    expected += [f"{name}.{gesture}.vrma" for name in personas for gesture in Gesture]
    expected += [f"{room.name.lower()}.room.glb" for room in ROOMS]
    assert sorted(path.name for path in (tmp_path / "characters").iterdir()) == sorted(expected)


def test_two_runs_write_the_same_bytes(tmp_path):
    main([str(tmp_path / "first")])
    main([str(tmp_path / "second")])

    assert digests(tmp_path / "first") == digests(tmp_path / "second")


def test_a_run_over_written_files_leaves_the_same_bytes(tmp_path):
    main([str(tmp_path)])
    first = digests(tmp_path)
    main([str(tmp_path)])

    assert digests(tmp_path) == first
