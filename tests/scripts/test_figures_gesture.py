import math

import pytest

from figures.figure_gesture import ClipBone, Frame, Gesture, Turn, build_clip
from figures.figure_skeleton import EYE_DEPTH, EYE_HEIGHT
from figures.persona_gestures import GESTURES
from tests.support.glb import read_glb
from write_figures import WARDROBES

QUARTER = math.pi / 2
HALF_ROOT = math.sqrt(0.5)
SIDES = {"leftHand": ("leftUpperArm", 1), "rightHand": ("rightUpperArm", -1)}
PERSONAS = [wardrobe.name for wardrobe in WARDROBES]
# figure plays the forearm and the hand of a clip behind the arm by these seconds, linear between the keys.
LAG_SECONDS = {"LowerArm": 0.05, "Hand": 0.1}
SAMPLE_SECONDS = 0.025

# figure's shoulders picture, the one a figure draws when the host names none: a level camera that sees this far to
# either side of the eyes' middle, on a canvas four wide and five high.
HALF_WIDTH = 0.31
CAMERA_DISTANCE = HALF_WIDTH / (0.8 * math.tan(math.radians(11)))
PICTURE_MIDDLE = EYE_HEIGHT - 0.075
# The head as figure turns it while its agent thinks: up, away and tipped toward the right hand.
THINKING = {"neck": Turn(-0.04, -0.08, 0.064).quaternion(), "head": Turn(-0.2, -0.25, 0.096).quaternion()}


def seen(point):
    """A point as the picture shows it, in metres on the plane of the eyes."""
    x, y, z = point
    scale = CAMERA_DISTANCE / (CAMERA_DISTANCE + EYE_DEPTH - z)
    return x * scale, PICTURE_MIDDLE + (y - PICTURE_MIDDLE) * scale


def raised_keys(persona, gesture):
    """The keys between the rise and the fall, and the side of the arm that makes the gesture."""
    frames = read_glb(build_clip(GESTURES[persona][gesture])).frames()
    side = "left" if "leftHand" in frames[0] else "right"
    return frames[1:-1], side


def lag(bone):
    return next((seconds for part, seconds in LAG_SECONDS.items() if bone.endswith(part)), 0.0)


def between(first, second, share):
    """The rotation `share` of the way from one quaternion to another, along the shorter arc."""
    dot = sum(a * b for a, b in zip(first, second, strict=True))
    if dot < 0:
        second, dot = [-b for b in second], -dot
    angle = math.acos(min(dot, 1.0))
    if angle < 1e-6:
        return first
    weights = (math.sin((1 - share) * angle) / math.sin(angle), math.sin(share * angle) / math.sin(angle))
    return [weights[0] * a + weights[1] * b for a, b in zip(first, second, strict=True)]


def played_poses(persona, gesture):
    """The poses figure shows while the arm is raised, sampled between the keys with each bone behind by its lag, and
    the side of the arm that makes the gesture. The raised time starts when the first bone reaches the first raised
    key and ends when the last one leaves the last."""
    clip = GESTURES[persona][gesture]
    keys = read_glb(build_clip(clip)).frames()
    times = [frame.seconds for frame in clip]

    def at(bone, seconds):
        after = next(index for index, time in enumerate(times) if time >= seconds)
        share = (seconds - times[after - 1]) / (times[after] - times[after - 1])
        return between(keys[after - 1][bone], keys[after][bone], share)

    longest = max(LAG_SECONDS.values())
    start, end = times[1] - longest, times[-2] + longest
    poses = [
        {bone: at(bone, start + step * SAMPLE_SECONDS - lag(bone)) for bone in keys[0]}
        for step in range(round((end - start) / SAMPLE_SECONDS) + 1)
    ]
    return poses, "left" if "leftHand" in keys[0] else "right"


def covers(triangle, point):
    (ax, ay), (bx, by), (cx, cy) = triangle
    x, y = point
    turns = (
        (bx - ax) * (y - ay) - (by - ay) * (x - ax),
        (cx - bx) * (y - by) - (cy - by) * (x - bx),
        (ax - cx) * (y - cy) - (ay - cy) * (x - cx),
    )
    return min(turns) >= 0 or max(turns) <= 0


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
@pytest.mark.parametrize("persona", PERSONAS)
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


@pytest.mark.parametrize("gesture", Gesture)
@pytest.mark.parametrize("persona", PERSONAS)
def test_the_picture_shows_no_gap_between_a_raised_hand_and_its_arm(persona, gesture, built_figure):
    figure = read_glb(built_figure(persona))
    keys, side = raised_keys(persona, gesture)
    outward = 1 if side == "left" else -1
    arm = {f"{side}LowerArm", f"{side}Hand"}

    for turns in keys:
        triangles = [tuple(map(seen, corners)) for bones, corners in figure.posed_triangles(turns) if set(bones) <= arm]
        # Lines across the wrist, each from inside the sleeve to inside the palm.
        for across in (-0.018, -0.009, 0.0, 0.009, 0.018):
            start = seen(figure.bone_point(f"{side}LowerArm", (outward * 0.19, 0.0, across), turns))
            end = seen(figure.bone_point(f"{side}Hand", (outward * 0.02, 0.0, across), turns))
            for step in range(41):
                point = tuple(a + (b - a) * step / 40 for a, b in zip(start, end, strict=True))
                assert any(covers(triangle, point) for triangle in triangles), (across, step)


@pytest.mark.parametrize("head", [pytest.param({}, id="at-rest"), pytest.param(THINKING, id="while-thinking")])
@pytest.mark.parametrize("persona", PERSONAS)
def test_the_waving_hand_stays_in_the_picture_and_beside_the_head(persona, head, built_figure):
    figure = read_glb(built_figure(persona))
    poses, side = played_poses(persona, Gesture.WAVE)
    outward = 1 if side == "left" else -1

    for step, turns in enumerate(poses):
        hand, skull = {}, {}
        for bones, corners in figure.posed_triangles(turns | head, carried_by={f"{side}Hand", "head"}):
            for bone, corner in zip(bones, corners, strict=True):
                if bone not in (f"{side}Hand", "head"):
                    continue
                x, y = seen(corner)
                band = round(y * 100)
                if bone == "head":
                    skull[band] = max(skull.get(band, outward * x), outward * x)
                else:
                    assert abs(x) < HALF_WIDTH, step
                    hand[band] = min(hand.get(band, outward * x), outward * x)
        assert all(hand[band] > skull[band] for band in hand.keys() & skull.keys()), step
