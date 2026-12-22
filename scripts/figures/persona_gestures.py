"""Each persona's own way of making figure's common gestures, designed by hand: the arm that waves and its keys.

The keys are linear between each other; figure adds the lag of the forearm and the hand and fades in and out.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

from figures.figure_gesture import ClipBone, Frame, Gesture, Turn

if TYPE_CHECKING:
    from collections.abc import Mapping

    from figures.figure_gesture import Clip

LEFT_ARM = (ClipBone.LEFT_UPPER_ARM, ClipBone.LEFT_LOWER_ARM, ClipBone.LEFT_HAND)
RIGHT_ARM = (ClipBone.RIGHT_UPPER_ARM, ClipBone.RIGHT_LOWER_ARM, ClipBone.RIGHT_HAND)


class Key(NamedTuple):
    """The waving arm at one time, from the shoulder outward, and the chest where the gesture moves it too."""

    seconds: float
    upper_arm: Turn
    lower_arm: Turn
    hand: Turn
    chest: Turn | None = None


def _wave(arm: tuple[ClipBone, ClipBone, ClipBone], *keys: Key) -> Clip:
    return tuple(
        Frame(
            key.seconds,
            dict(zip(arm, (key.upper_arm, key.lower_arm, key.hand), strict=True))
            | ({} if key.chest is None else {ClipBone.CHEST: key.chest}),
        )
        for key in keys
    )


# Every persona with a figure, by his wardrobe's name.
GESTURES: Mapping[str, Mapping[Gesture, Clip]] = {
    # Quick and playful: a conductor's little loops and a closing flick.
    "Mozart": {
        Gesture.WAVE: _wave(
            RIGHT_ARM,
            Key(0, Turn(-0.31, -0.07, 1.49), Turn(1.81, 0.81, -1.89), Turn(0.74, 0.05, -0.4), chest=Turn(0, 0, 0)),
            Key(0.45, Turn(-1.1, -0.12, 1.6), Turn(2.11, 0.63, -2.36), Turn(0.77, 0.02, 0.2), chest=Turn(0, 0, 0.04)),
            Key(0.62, Turn(-1.1, -0.15, 1.6), Turn(2.11, 0.63, -2.36), Turn(0.75, 0.14, 0.2), chest=Turn(0, 0, 0.05)),
            Key(0.79, Turn(-1.1, -0.24, 1.6), Turn(2.14, 0.64, -2.38), Turn(0.73, 0.07, 0.21), chest=Turn(0, 0, 0.04)),
            Key(0.96, Turn(-1.1, -0.26, 1.6), Turn(2.18, 0.62, -2.45), Turn(0.72, 0.12, 0.27), chest=Turn(0, 0, 0.02)),
            Key(1.13, Turn(-1.11, 0.07, 1.6), Turn(2.07, 0.6, -2.35), Turn(0.79, 0.2, 0.21), chest=Turn(0, 0, 0.04)),
            Key(1.3, Turn(-1.1, -0.15, 1.6), Turn(2.11, 0.63, -2.36), Turn(0.75, 0.14, 0.2), chest=Turn(0, 0, 0.05)),
            Key(1.47, Turn(-1.1, -0.24, 1.6), Turn(2.14, 0.64, -2.38), Turn(0.73, 0.07, 0.21), chest=Turn(0, 0, 0.04)),
            Key(1.64, Turn(-1.1, -0.26, 1.6), Turn(2.18, 0.62, -2.45), Turn(0.72, 0.12, 0.27), chest=Turn(0, 0, 0.02)),
            Key(1.85, Turn(-1.1, -0.1, 1.6), Turn(2.1, 0.62, -2.36), Turn(0.8, -0.19, 0.2), chest=Turn(0, 0, 0.06)),
            Key(2.05, Turn(-1.1, -0.12, 1.6), Turn(2.11, 0.63, -2.36), Turn(0.77, 0.02, 0.2), chest=Turn(0, 0, 0.03)),
            Key(2.5, Turn(-0.31, -0.07, 1.49), Turn(1.81, 0.81, -1.89), Turn(0.74, 0.05, -0.4), chest=Turn(0, 0, 0)),
        ),
    },
    # Left-handed and unhurried: one wide arc with the open palm.
    "Leonardo": {
        Gesture.WAVE: _wave(
            LEFT_ARM,
            Key(0, Turn(-0.24, -0.08, -1.42), Turn(-1.65, -0.65, -1.71), Turn(-0.91, 0.22, -0.06)),
            Key(0.65, Turn(-0.95, -0.08, -1.59), Turn(2.05, -0.57, 2.34), Turn(0.84, -0.15, -0.09)),
            Key(1.1, Turn(-0.94, 0.09, -1.59), Turn(2.14, -0.59, 2.43), Turn(0.77, -0.13, -0.1)),
            Key(1.6, Turn(-0.94, 0.26, -1.59), Turn(2.18, -0.68, 2.41), Turn(0.69, -0.01, -0.1)),
            Key(2.1, Turn(-0.94, 0.14, -1.59), Turn(2.08, -0.71, 2.28), Turn(0.72, 0.08, -0.04)),
            Key(2.55, Turn(-0.94, 0.14, -1.59), Turn(2.08, -0.7, 2.28), Turn(0.73, 0.04, -0.04)),
            Key(3, Turn(-0.94, 0.11, -1.59), Turn(2.16, -0.65, 2.4), Turn(0.73, 0.16, -0.09)),
            Key(3.5, Turn(-0.24, -0.08, -1.42), Turn(-1.65, -0.65, -1.71), Turn(-0.91, 0.22, -0.06)),
        ),
    },
    # Exuberant: the hand high up, swinging from the forearm as if hailing someone from far off.
    "Humboldt": {
        Gesture.WAVE: _wave(
            RIGHT_ARM,
            Key(0, Turn(-0.61, -0.1, 1.26), Turn(2, 0.87, -2.11), Turn(0.62, 0, -0.23), chest=Turn(0, 0, 0)),
            Key(
                0.5, Turn(-1.59, -0.1, 1.62), Turn(1.06, 0.62, -0.87), Turn(0.84, 0.05, -0.54), chest=Turn(-0.03, 0, 0)
            ),
            Key(
                0.82,
                Turn(-1.58, -0.23, 1.62),
                Turn(1.08, 0.62, -0.88),
                Turn(0.77, -0.06, -0.54),
                chest=Turn(-0.03, 0, 0.02),
            ),
            Key(
                1.14,
                Turn(-1.59, 0.02, 1.62),
                Turn(1.08, 0.62, -0.87),
                Turn(0.9, 0.13, -0.54),
                chest=Turn(-0.03, 0, -0.02),
            ),
            Key(
                1.46,
                Turn(-1.58, -0.23, 1.62),
                Turn(1.08, 0.62, -0.88),
                Turn(0.77, -0.06, -0.54),
                chest=Turn(-0.03, 0, 0.02),
            ),
            Key(
                1.78,
                Turn(-1.59, 0.02, 1.62),
                Turn(1.08, 0.62, -0.87),
                Turn(0.9, 0.13, -0.54),
                chest=Turn(-0.03, 0, -0.02),
            ),
            Key(
                2.1,
                Turn(-1.58, -0.23, 1.62),
                Turn(1.08, 0.62, -0.88),
                Turn(0.77, -0.06, -0.54),
                chest=Turn(-0.03, 0, 0.02),
            ),
            Key(
                2.4, Turn(-1.59, -0.1, 1.62), Turn(1.06, 0.62, -0.87), Turn(0.84, 0.05, -0.54), chest=Turn(-0.03, 0, 0)
            ),
            Key(2.9, Turn(-0.61, -0.1, 1.26), Turn(2, 0.87, -2.11), Turn(0.62, 0, -0.23), chest=Turn(0, 0, 0)),
        ),
    },
    # Quiet and brief: the hand up, tipped once.
    "Curie": {
        Gesture.WAVE: _wave(
            RIGHT_ARM,
            Key(0, Turn(-0.31, 0, 1.49), Turn(-1.57, 0.42, 1.57), Turn(-1.15, -0.07, 0.09)),
            Key(0.55, Turn(-0.9, -0.05, 1.49), Turn(1.82, 0.78, -1.81), Turn(0.72, -0.05, -0.36)),
            Key(0.85, Turn(-0.9, -0.05, 1.49), Turn(1.84, 0.78, -1.81), Turn(0.53, -0.36, -0.4)),
            Key(1.2, Turn(-0.9, -0.05, 1.49), Turn(1.82, 0.78, -1.81), Turn(0.72, -0.05, -0.36)),
            Key(1.55, Turn(-0.9, -0.05, 1.49), Turn(1.82, 0.78, -1.81), Turn(0.72, -0.05, -0.36)),
            Key(2.1, Turn(-0.31, 0, 1.49), Turn(-1.57, 0.42, 1.57), Turn(-1.15, -0.07, 0.09)),
        ),
    },
    # A flourish: the hand out to the side, turning in the wrist.
    "Lovelace": {
        Gesture.WAVE: _wave(
            RIGHT_ARM,
            Key(0, Turn(-0.29, 0, 1.42), Turn(-1.59, 0.68, 1.6), Turn(-0.89, -0.21, 0), chest=Turn(0, 0, 0)),
            Key(
                0.5, Turn(-1.02, -0.06, 1.57), Turn(-1.76, 1.61, 1.78), Turn(0.05, 0.56, -0.06), chest=Turn(0, 0, 0.03)
            ),
            Key(
                0.78,
                Turn(-1.02, -0.08, 1.57),
                Turn(1.62, 1.07, -1.55),
                Turn(0.53, 0.22, -0.52),
                chest=Turn(0, 0, 0.05),
            ),
            Key(
                1.06, Turn(-1.02, -0.1, 1.57), Turn(1.66, 0.69, -1.56), Turn(0.79, -0.17, -0.45), chest=Turn(0, 0, 0.06)
            ),
            Key(
                1.34, Turn(-1.02, -0.06, 1.57), Turn(-1.76, 1.61, 1.78), Turn(0.05, 0.56, -0.06), chest=Turn(0, 0, 0.03)
            ),
            Key(
                1.62,
                Turn(-1.02, -0.08, 1.57),
                Turn(1.64, 0.69, -1.56),
                Turn(0.81, -0.18, -0.54),
                chest=Turn(0, 0, 0.06),
            ),
            Key(
                1.95, Turn(-1.02, -0.08, 1.57), Turn(1.63, 0.69, -1.56), Turn(0.8, -0.18, -0.54), chest=Turn(0, 0, 0.05)
            ),
            Key(2.45, Turn(-0.29, 0, 1.42), Turn(-1.59, 0.68, 1.6), Turn(-0.89, -0.21, 0), chest=Turn(0, 0, 0)),
        ),
    },
    # A blessing: the palm upright and still, sinking a little and rising again.
    "Hildegard": {
        Gesture.WAVE: _wave(
            RIGHT_ARM,
            Key(0, Turn(-0.27, 0.1, 1.45), Turn(-1.58, 0.15, 1.6), Turn(-1.41, -0.21, 0.09), chest=Turn(0, 0, 0)),
            Key(0.8, Turn(-0.74, -0.06, 1.51), Turn(2.22, 0.55, -2.54), Turn(0.74, 0.05, 0), chest=Turn(0, 0, 0)),
            Key(1.6, Turn(-0.74, -0.06, 1.51), Turn(2.22, 0.55, -2.54), Turn(0.74, 0.05, 0), chest=Turn(0, 0, 0)),
            Key(2.3, Turn(-0.74, -0.04, 1.51), Turn(2.12, 0.64, -2.37), Turn(0.75, 0.05, 0.07), chest=Turn(0.07, 0, 0)),
            Key(3, Turn(-0.74, -0.06, 1.51), Turn(2.22, 0.55, -2.54), Turn(0.74, 0.05, 0), chest=Turn(0, 0, 0)),
            Key(3.7, Turn(-0.27, 0.1, 1.45), Turn(-1.58, 0.15, 1.6), Turn(-1.41, -0.21, 0.09), chest=Turn(0, 0, 0)),
        ),
    },
}
