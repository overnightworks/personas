import math
from itertools import pairwise

import pytest

from figures.figure_gesture import ClipBone, Frame, Gesture, Turn, build_clip
from figures.figure_skeleton import EYE_DEPTH, EYE_HEIGHT
from figures.persona_gestures import GESTURES
from tests.support.glb import read_glb
from write_figures import WARDROBES

QUARTER = math.pi / 2
HALF_ROOT = math.sqrt(0.5)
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


# figure's neutral wave of the right arm: the pose its rise starts from and its fall ends at, the raised one and the two
# turning points of its swing, the upper arm, the forearm and the hand each.
NEUTRAL_WAVE = tuple(
    dict(zip(("rightUpperArm", "rightLowerArm", "rightHand"), (turn.quaternion() for turn in turns), strict=True))
    for turns in (
        (Turn(-1.3, 0.01, 1.6), Turn(0.05, 2.51, 0), Turn(1.6, 0, -0.5)),
        (Turn(-1.3, 0.01, 1.38), Turn(0.05, 2.51, 0), Turn(0, 0, 0)),
        (Turn(-1.3, -0.07, 1.38), Turn(-0.21, 2.51, 0), Turn(0, 0, 0.2)),
        (Turn(-1.3, -0.02, 1.38), Turn(-0.05, 2.51, 0), Turn(0, 0, -0.2)),
    )
)
# A slant for the line that leaves a solid, so it runs along no edge of the straight tubes.
SLANT = (0.0123, 0.0071)


def seen(point):
    """A point as the picture shows it, in metres on the plane of the eyes."""
    x, y, z = point
    scale = CAMERA_DISTANCE / (CAMERA_DISTANCE + EYE_DEPTH - z)
    return x * scale, PICTURE_MIDDLE + (y - PICTURE_MIDDLE) * scale


def waving_arm(pose):
    """The side of the arm whose hand a clip's key turns, and the sign of x on that side."""
    return ("left", 1) if "leftHand" in pose else ("right", -1)


def raised_keys(persona, gesture):
    """The keys between the rise and the fall."""
    return read_glb(build_clip(GESTURES[persona][gesture])).frames()[1:-1]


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
    """The poses figure shows while the arm is raised, sampled between the keys with each bone behind by its lag. The
    raised time starts the longest lag, 0.1 s, before the second key and ends when the last bone leaves the last raised
    one."""
    clip = GESTURES[persona][gesture]
    keys = read_glb(build_clip(clip)).frames()
    times = [frame.seconds for frame in clip]

    def at(bone, seconds):
        after = next(index for index, time in enumerate(times) if time >= seconds)
        share = (seconds - times[after - 1]) / (times[after] - times[after - 1])
        return between(keys[after - 1][bone], keys[after][bone], share)

    longest = max(LAG_SECONDS.values())
    start, end = times[1] - longest, times[-2] + longest
    return [
        {bone: at(bone, start + step * SAMPLE_SECONDS - lag(bone)) for bone in keys[0]}
        for step in range(round((end - start) / SAMPLE_SECONDS) + 1)
    ]


def slanted(point):
    x, y, z = point
    return x - SLANT[0] * z, y - SLANT[1] * z, z


def crossing(triangle, point):
    """How the line from the point towards the viewer crosses the triangle: 1 out of its solid, -1 into it, 0 not."""
    (ax, ay, az), (bx, by, bz), (cx, cy, cz) = triangle
    x, y, z = point
    opposite_c = (bx - ax) * (y - ay) - (by - ay) * (x - ax)
    opposite_a = (cx - bx) * (y - by) - (cy - by) * (x - bx)
    opposite_b = (ax - cx) * (y - cy) - (ay - cy) * (x - cx)
    area = opposite_a + opposite_b + opposite_c
    if area == 0 or min(opposite_a * area, opposite_b * area, opposite_c * area) < 0:
        return 0
    if (opposite_a * az + opposite_b * bz + opposite_c * cz) / area <= z:
        return 0
    return 1 if area > 0 else -1


def beside(triangles, places):
    """The triangles, slanted, that a line from one of the places can cross."""
    lows, highs = [min(axis) for axis in zip(*places, strict=True)], [max(axis) for axis in zip(*places, strict=True)]
    return [
        corners
        for corners in (tuple(map(slanted, triangle)) for _, triangle in triangles)
        if all(max(c[axis] for c in corners) >= lows[axis] for axis in (0, 1, 2))
        and all(min(c[axis] for c in corners) <= highs[axis] for axis in (0, 1))
    ]


def wrist_places(figure, side, outward, turns):
    """Places along lines from inside the forearm or its sleeve, through the wrist, to inside the palm."""
    bones = figure.bone_positions()
    reach = abs(bones[f"{side}Hand"][0] - bones[f"{side}LowerArm"][0])
    for up, ahead in ((0.0, 0.0), (0.008, 0.0), (-0.008, 0.0), (0.0, 0.012), (0.0, -0.012)):
        corners = [
            figure.bone_point(f"{side}{bone}", (outward * along, up, ahead), turns)
            for bone, along in (("LowerArm", 0.19), ("LowerArm", reach), ("Hand", 0.0), ("Hand", 0.02))
        ]
        for first, second in pairwise(corners):
            for step in range(9):
                yield tuple(a + (b - a) * step / 8 for a, b in zip(first, second, strict=True))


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
    side, outward = waving_arm(frames[0])

    for turns in frames[1:-1]:
        positions = clip.bone_positions(turns)
        assert positions[f"{side}Hand"][1] > positions[f"{side}UpperArm"][1]
        assert positions[f"{side}Hand"][0] * outward > 0


@pytest.mark.parametrize(
    "poses",
    [
        pytest.param(lambda persona: [{}], id="at-rest"),
        *(
            pytest.param(lambda persona, gesture=gesture: raised_keys(persona, gesture), id=f"in-his-own-{gesture}")
            for gesture in Gesture
        ),
        pytest.param(lambda persona: NEUTRAL_WAVE, id="in-the-neutral-wave"),
    ],
)
@pytest.mark.parametrize("persona", PERSONAS)
def test_no_gap_opens_between_a_hand_and_its_arm(persona, poses, built_figure):
    figure = read_glb(built_figure(persona))

    for step, turns in enumerate(poses(persona)):
        # The bind pose turns neither wrist, as rest does, so both arms are looked at; a wave moves one.
        for side, outward in [waving_arm(turns)] if turns else [("left", 1), ("right", -1)]:
            arm = {f"{side}LowerArm", f"{side}Hand"}
            places = [slanted(place) for place in wrist_places(figure, side, outward, turns)]
            triangles = beside(figure.posed_triangles(turns, carried_by=arm), places)
            for place in places:
                assert sum(crossing(triangle, place) for triangle in triangles) > 0, (step, side, place)


@pytest.mark.parametrize("head", [pytest.param({}, id="at-rest"), pytest.param(THINKING, id="while-thinking")])
@pytest.mark.parametrize("persona", PERSONAS)
def test_the_waving_hand_stays_in_the_picture_and_beside_the_head(persona, head, built_figure):
    figure = read_glb(built_figure(persona))
    poses = played_poses(persona, Gesture.WAVE)
    side, outward = waving_arm(poses[0])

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
