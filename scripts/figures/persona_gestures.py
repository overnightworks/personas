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
            Key(
                0.45, Turn(-1.16, -0.19, 1.42), Turn(2.15, 0.72, -2.36), Turn(0.69, -0.12, 0.2), chest=Turn(0, 0, 0.04)
            ),
            Key(0.62, Turn(-1.16, -0.14, 1.42), Turn(2.15, 0.71, -2.36), Turn(0.68, 0.04, 0.2), chest=Turn(0, 0, 0.05)),
            Key(0.79, Turn(-1.22, -0.49, 1.4), Turn(2.15, 0.8, -2.31), Turn(0.64, -0.14, 0.2), chest=Turn(0, 0, 0.04)),
            Key(
                0.96, Turn(-1.19, -0.33, 1.41), Turn(2.22, 0.71, -2.43), Turn(0.66, -0.06, 0.27), chest=Turn(0, 0, 0.02)
            ),
            Key(1.13, Turn(-1.13, 0.02, 1.42), Turn(2.14, 0.67, -2.38), Turn(0.71, 0.05, 0.21), chest=Turn(0, 0, 0.04)),
            Key(1.3, Turn(-1.16, -0.14, 1.42), Turn(2.15, 0.71, -2.36), Turn(0.68, 0.04, 0.2), chest=Turn(0, 0, 0.05)),
            Key(1.47, Turn(-1.22, -0.49, 1.4), Turn(2.15, 0.8, -2.31), Turn(0.64, -0.14, 0.2), chest=Turn(0, 0, 0.04)),
            Key(
                1.64, Turn(-1.19, -0.33, 1.41), Turn(2.22, 0.71, -2.43), Turn(0.66, -0.06, 0.27), chest=Turn(0, 0, 0.02)
            ),
            Key(1.85, Turn(-1.19, -0.36, 1.41), Turn(2.15, 0.76, -2.33), Turn(0.7, -0.4, 0.2), chest=Turn(0, 0, 0.06)),
            Key(
                2.05, Turn(-1.16, -0.19, 1.42), Turn(2.15, 0.72, -2.36), Turn(0.69, -0.12, 0.2), chest=Turn(0, 0, 0.03)
            ),
            Key(2.5, Turn(-0.31, -0.07, 1.49), Turn(1.81, 0.81, -1.89), Turn(0.74, 0.05, -0.4), chest=Turn(0, 0, 0)),
        ),
    },
    # Left-handed and unhurried: one wide arc with the open palm.
    "Leonardo": {
        Gesture.WAVE: _wave(
            LEFT_ARM,
            Key(0, Turn(-0.24, -0.08, -1.42), Turn(-1.65, -0.65, -1.71), Turn(-0.91, 0.22, -0.06)),
            Key(0.65, Turn(-0.94, -0.02, -1.42), Turn(2.13, -0.62, 2.39), Turn(0.75, -0.1, -0.09)),
            Key(1.1, Turn(-0.94, -0.01, -1.42), Turn(2.17, -0.61, 2.45), Turn(0.74, -0.05, -0.1)),
            Key(1.6, Turn(-1, 0.35, -1.41), Turn(2.26, -0.79, 2.43), Turn(0.58, 0.15, -0.09)),
            Key(2.1, Turn(-1.04, 0.54, -1.39), Turn(2.23, -1, 2.31), Turn(0.43, 0.44, 0.07)),
            Key(2.55, Turn(-1.04, 0.54, -1.39), Turn(2.22, -0.99, 2.3), Turn(0.44, 0.37, 0.05)),
            Key(3, Turn(-0.98, 0.23, -1.42), Turn(2.24, -0.74, 2.43), Turn(0.63, 0.16, -0.09)),
            Key(3.5, Turn(-0.24, -0.08, -1.42), Turn(-1.65, -0.65, -1.71), Turn(-0.91, 0.22, -0.06)),
        ),
    },
    # Exuberant: the hand high up, swinging from the forearm as if hailing someone from far off.
    "Humboldt": {
        Gesture.WAVE: _wave(
            RIGHT_ARM,
            Key(0, Turn(-0.61, -0.1, 1.26), Turn(2, 0.87, -2.11), Turn(0.62, 0, -0.23), chest=Turn(0, 0, 0)),
            Key(
                0.5,
                Turn(-1.6, -0.07, 1.42),
                Turn(1.76, 0.84, -1.83),
                Turn(0.71, -0.02, 0.2),
                chest=Turn(-0.03, 0, 0.02),
            ),
            Key(
                0.82,
                Turn(-1.64, -0.31, 1.41),
                Turn(1.71, 0.84, -1.76),
                Turn(0.74, -0.16, 0.19),
                chest=Turn(-0.03, 0, 0.06),
            ),
            Key(
                1.14,
                Turn(-1.58, 0.07, 1.42),
                Turn(1.79, 0.84, -1.86),
                Turn(0.7, 0.06, 0.2),
                chest=Turn(-0.03, 0, -0.02),
            ),
            Key(
                1.46,
                Turn(-1.64, -0.31, 1.41),
                Turn(1.71, 0.84, -1.76),
                Turn(0.74, -0.16, 0.19),
                chest=Turn(-0.03, 0, 0.06),
            ),
            Key(
                1.78,
                Turn(-1.58, 0.07, 1.42),
                Turn(1.79, 0.84, -1.86),
                Turn(0.7, 0.06, 0.2),
                chest=Turn(-0.03, 0, -0.02),
            ),
            Key(
                2.1,
                Turn(-1.64, -0.31, 1.41),
                Turn(1.71, 0.84, -1.76),
                Turn(0.74, -0.16, 0.19),
                chest=Turn(-0.03, 0, 0.06),
            ),
            Key(
                2.4,
                Turn(-1.6, -0.07, 1.42),
                Turn(1.76, 0.84, -1.83),
                Turn(0.71, -0.02, 0.2),
                chest=Turn(-0.03, 0, 0.02),
            ),
            Key(2.9, Turn(-0.61, -0.1, 1.26), Turn(2, 0.87, -2.11), Turn(0.62, 0, -0.23), chest=Turn(0, 0, 0)),
        ),
    },
    # Quiet and brief: the hand up, tipped once.
    "Curie": {
        Gesture.WAVE: _wave(
            RIGHT_ARM,
            Key(0, Turn(-0.31, 0, 1.49), Turn(-1.57, 0.42, 1.57), Turn(-1.15, -0.07, 0.09)),
            Key(0.55, Turn(-0.9, -0.05, 1.49), Turn(2.22, 0.56, -2.54), Turn(0.74, -0.02, 0.25)),
            Key(0.85, Turn(-0.9, -0.05, 1.49), Turn(2.23, 0.56, -2.54), Turn(0.8, -0.48, 0.26)),
            Key(1.2, Turn(-0.9, -0.05, 1.49), Turn(2.22, 0.56, -2.54), Turn(0.74, -0.02, 0.25)),
            Key(1.55, Turn(-0.9, -0.05, 1.49), Turn(2.22, 0.56, -2.54), Turn(0.74, -0.02, 0.25)),
            Key(2.1, Turn(-0.31, 0, 1.49), Turn(-1.57, 0.42, 1.57), Turn(-1.15, -0.07, 0.09)),
        ),
    },
    # A flourish: the hand out to the side, turning in the wrist.
    "Lovelace": {
        Gesture.WAVE: _wave(
            RIGHT_ARM,
            Key(0, Turn(-0.29, 0, 1.42), Turn(-1.59, 0.68, 1.6), Turn(-0.89, -0.21, 0), chest=Turn(0, 0, 0)),
            Key(
                0.5, Turn(-1.09, -0.24, 1.31), Turn(-2.93, 0.95, 2.97), Turn(-0.12, -0.1, 0.01), chest=Turn(0, 0, 0.03)
            ),
            Key(
                0.78, Turn(-1.14, -0.43, 1.29), Turn(2.6, 1.02, -2.67), Turn(0.26, -0.2, -0.08), chest=Turn(0, 0, 0.05)
            ),
            Key(
                1.06, Turn(-1.14, -0.43, 1.29), Turn(2.12, 0.78, -2.29), Turn(0.68, -0.31, 0.21), chest=Turn(0, 0, 0.06)
            ),
            Key(
                1.34, Turn(-1.09, -0.24, 1.31), Turn(-2.93, 0.95, 2.97), Turn(-0.12, -0.1, 0.01), chest=Turn(0, 0, 0.03)
            ),
            Key(
                1.62, Turn(-1.14, -0.43, 1.29), Turn(2.11, 0.77, -2.28), Turn(0.67, -0.19, 0.09), chest=Turn(0, 0, 0.06)
            ),
            Key(
                1.95, Turn(-1.14, -0.43, 1.29), Turn(2.11, 0.77, -2.28), Turn(0.67, -0.19, 0.09), chest=Turn(0, 0, 0.05)
            ),
            Key(2.45, Turn(-0.29, 0, 1.42), Turn(-1.59, 0.68, 1.6), Turn(-0.89, -0.21, 0), chest=Turn(0, 0, 0)),
        ),
    },
    # A blessing: the palm upright and still, sinking a little and rising again.
    "Hildegard": {
        Gesture.WAVE: _wave(
            RIGHT_ARM,
            Key(0, Turn(-0.27, 0.1, 1.45), Turn(-1.58, 0.15, 1.6), Turn(-1.41, -0.21, 0.09), chest=Turn(0, 0, 0)),
            Key(0.8, Turn(-1, -0.13, 1.35), Turn(2.15, 0.75, -2.34), Turn(0.66, 0.05, 0), chest=Turn(0, 0, 0)),
            Key(1.6, Turn(-1, -0.13, 1.35), Turn(2.15, 0.75, -2.34), Turn(0.66, 0.05, 0), chest=Turn(0, 0, 0)),
            Key(
                2.3, Turn(-0.98, -0.06, 1.35), Turn(1.89, 0.85, -1.99), Turn(0.68, 0.05, -0.03), chest=Turn(0.07, 0, 0)
            ),
            Key(3, Turn(-1, -0.13, 1.35), Turn(2.15, 0.75, -2.34), Turn(0.66, 0.05, 0), chest=Turn(0, 0, 0)),
            Key(3.7, Turn(-0.27, 0.1, 1.45), Turn(-1.58, 0.15, 1.6), Turn(-1.41, -0.21, 0.09), chest=Turn(0, 0, 0)),
        ),
    },
}
