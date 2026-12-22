import math

import pytest

from figures.figure_gesture import ClipBone, Frame, Gesture, Turn, build_clip
from figures.persona_gestures import GESTURES
from tests.support.glb import read_glb
from write_figures import WARDROBES

QUARTER = math.pi / 2
HALF_ROOT = math.sqrt(0.5)
SIDES = {"leftHand": ("leftUpperArm", 1), "rightHand": ("rightUpperArm", -1)}


@pytest.mark.parametrize(
    ("turn", "quaternion"),
    [
        pytest.param(Turn(QUARTER, 0, 0), (HALF_ROOT, 0, 0, HALF_ROOT), id="pitch-is-about-x"),
        pytest.param(Turn(0, QUARTER, 0), (0, HALF_ROOT, 0, HALF_ROOT), id="yaw-is-about-y"),
        pytest.param(Turn(0, 0, QUARTER), (0, 0, HALF_ROOT, HALF_ROOT), id="roll-is-about-z"),
        pytest.param(Turn(QUARTER, QUARTER, QUARTER), (HALF_ROOT, 0, HALF_ROOT, 0), id="pitch-then-yaw-then-roll"),
    ],
)
def test_a_turn_is_the_rotation_figure_gives_it(turn, quaternion):
    assert turn.quaternion() == pytest.approx(quaternion)


def test_a_bone_keyed_on_only_some_frames_is_refused():
    still = Turn(0, 0, 0)
    uneven = (Frame(0, {ClipBone.RIGHT_HAND: still}), Frame(1, {ClipBone.RIGHT_HAND: still, ClipBone.CHEST: still}))

    with pytest.raises(KeyError):
        build_clip(uneven)


@pytest.mark.parametrize("gesture", Gesture)
@pytest.mark.parametrize("persona", [wardrobe.name for wardrobe in WARDROBES])
def test_the_waving_hand_is_raised_above_its_shoulder_on_its_own_side(persona, gesture):
    clip = read_glb(build_clip(GESTURES[persona][gesture]))
    frames = clip.frames()
    waving = [hand for hand in SIDES if hand in frames[0]]

    assert waving
    for turns in frames[1:-1]:
        positions = clip.bone_positions(turns)
        for hand in waving:
            upper_arm, side = SIDES[hand]
            assert positions[hand][1] > positions[upper_arm][1]
            assert positions[hand][0] * side > 0
