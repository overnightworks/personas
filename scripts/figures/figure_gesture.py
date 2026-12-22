"""A persona's gesture as a VRM animation (VRMA): the bones figure plays, the turns they are keyed to and the file."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING

from figures.figure_skeleton import BONE_INDEX, BONES, bone_nodes
from figures.glb_container import ComponentType, GlbBuilder, JsonObject

if TYPE_CHECKING:
    from collections.abc import Mapping

# The eyes' bones are figure's own to turn, so a clip names no eye.
EYE_BONES = frozenset({"leftEye", "rightEye"})


class Gesture(StrEnum):
    """figure's common gestures: every persona plays each in his own way."""

    WAVE = "wave"


class ClipBone(StrEnum):
    """The bones a persona's gesture may key, a subset of what figure plays from a clip."""

    CHEST = "chest"
    LEFT_UPPER_ARM = "leftUpperArm"
    LEFT_LOWER_ARM = "leftLowerArm"
    LEFT_HAND = "leftHand"
    RIGHT_UPPER_ARM = "rightUpperArm"
    RIGHT_LOWER_ARM = "rightLowerArm"
    RIGHT_HAND = "rightHand"


@dataclass(frozen=True)
class Turn:
    """A bone's rotation in radians about the three axes, as figure writes a bone's turn."""

    pitch: float
    yaw: float
    roll: float

    def quaternion(self) -> tuple[float, float, float, float]:
        """The rotation as (x, y, z, w): about X by the pitch, then Y by the yaw, then Z by the roll, in the turned
        axes, which is three's "XYZ" order."""
        sin_x, sin_y, sin_z = (math.sin(angle / 2) for angle in (self.pitch, self.yaw, self.roll))
        cos_x, cos_y, cos_z = (math.cos(angle / 2) for angle in (self.pitch, self.yaw, self.roll))
        return (
            sin_x * cos_y * cos_z + cos_x * sin_y * sin_z,
            cos_x * sin_y * cos_z - sin_x * cos_y * sin_z,
            cos_x * cos_y * sin_z + sin_x * sin_y * cos_z,
            cos_x * cos_y * cos_z - sin_x * sin_y * sin_z,
        )


@dataclass(frozen=True)
class Frame:
    """A key of a gesture: the seconds from its start and the turn of each bone then."""

    seconds: float
    turns: Mapping[ClipBone, Turn]


# The keys of a gesture in the order of their seconds; every one turns the same bones.
type Clip = tuple[Frame, ...]


def build_clip(clip: Clip) -> bytes:
    """The VRMA file of one gesture: the shared skeleton and one linear rotation track per turned bone."""
    builder = GlbBuilder()
    times = builder.add_accessor([(frame.seconds,) for frame in clip], "SCALAR", ComponentType.FLOAT, bounded=True)
    samplers: list[JsonObject] = []
    channels: list[JsonObject] = []
    for bone in dict.fromkeys(bone for frame in clip for bone in frame.turns):
        rotations = builder.add_accessor(
            [frame.turns[bone].quaternion() for frame in clip], "VEC4", ComponentType.FLOAT
        )
        channels.append({"sampler": len(samplers), "target": {"node": BONE_INDEX[bone], "path": "rotation"}})
        samplers.append({"input": times, "output": rotations, "interpolation": "LINEAR"})
    humanoid = {
        "humanBones": {bone.name: {"node": BONE_INDEX[bone.name]} for bone in BONES if bone.name not in EYE_BONES}
    }
    document: JsonObject = {
        "asset": {"version": "2.0", "generator": "personas figure generator"},
        "extensionsUsed": ["VRMC_vrm_animation"],
        "extensions": {"VRMC_vrm_animation": {"specVersion": "1.0", "humanoid": humanoid}},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": bone_nodes(),
        "animations": [{"samplers": samplers, "channels": channels}],
    }
    return builder.encode(document)
