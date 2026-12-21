"""Reads a GLB file the way a consumer would: the JSON chunk, the binary chunk and typed accessors."""

import json
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from figures.glb_container import ACCESSOR_WIDTHS, STRUCT_FORMATS, ComponentType


type Position = tuple[float, float, float]
type Quaternion = Sequence[float]


def _product(first: Quaternion, second: Quaternion) -> Quaternion:
    """The Hamilton product of two quaternions, each (x, y, z, w)."""
    ax, ay, az, aw = first
    bx, by, bz, bw = second
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )


@dataclass(frozen=True)
class Glb:
    document: dict[str, Any]
    binary: bytes

    def accessor(self, index: int) -> list[tuple[float, ...]]:
        accessor = self.document["accessors"][index]
        view = self.document["bufferViews"][accessor["bufferView"]]
        width = ACCESSOR_WIDTHS[accessor["type"]]
        values = struct.unpack_from(
            "<" + STRUCT_FORMATS[ComponentType(accessor["componentType"])] * (accessor["count"] * width),
            self.binary,
            view["byteOffset"],
        )
        return [values[start : start + width] for start in range(0, len(values), width)]

    def vrm(self) -> dict[str, Any]:
        return self.document["extensions"]["VRMC_vrm"]

    def humanoid_bones(self) -> dict[str, int]:
        """The node of every humanoid bone a figure or a clip names."""
        extensions = self.document["extensions"]
        humanoid = (extensions.get("VRMC_vrm") or extensions["VRMC_vrm_animation"])["humanoid"]
        return {name: bone["node"] for name, bone in humanoid["humanBones"].items()}

    def frames(self) -> list[dict[str, Quaternion]]:
        """Each key of a clip's animation as the rotation of every bone it keys; all bones share the keys' times."""
        animation = self.document["animations"][0]
        bone_of = {node: name for name, node in self.humanoid_bones().items()}
        tracks = {
            bone_of[channel["target"]["node"]]: self.accessor(animation["samplers"][channel["sampler"]]["output"])
            for channel in animation["channels"]
        }
        return [dict(zip(tracks, keys, strict=True)) for keys in zip(*tracks.values(), strict=True)]

    def bone_positions(self, turns: Mapping[str, Quaternion] | None = None) -> dict[str, Position]:
        """The world position of every humanoid bone, from the nodes' translations down the hierarchy, with the bones
        in `turns` rotated."""
        nodes = self.document["nodes"]
        bones = self.humanoid_bones()
        parents = {child: index for index, node in enumerate(nodes) for child in node.get("children", [])}
        turned = {bones[name]: turn for name, turn in (turns or {}).items()}

        def world(index: int) -> tuple[Position, Quaternion]:
            x, y, z = nodes[index]["translation"]
            own = turned.get(index, (0.0, 0.0, 0.0, 1.0))
            if index not in parents:
                return (x, y, z), own
            (origin_x, origin_y, origin_z), rotation = world(parents[index])
            conjugate = (-rotation[0], -rotation[1], -rotation[2], rotation[3])
            moved_x, moved_y, moved_z, _ = _product(_product(rotation, (x, y, z, 0.0)), conjugate)
            return (origin_x + moved_x, origin_y + moved_y, origin_z + moved_z), _product(rotation, own)

        return {name: world(node)[0] for name, node in bones.items()}

    def primitives(self, mesh_name: str) -> list[dict[str, Any]]:
        mesh = next(mesh for mesh in self.document["meshes"] if mesh["name"] == mesh_name)
        return mesh["primitives"]

    def material_name(self, primitive: dict[str, Any]) -> str:
        return self.document["materials"][primitive["material"]]["name"]


def read_glb(data: bytes) -> Glb:
    json_length = struct.unpack_from("<I", data, 12)[0]
    document = json.loads(data[20 : 20 + json_length])
    return Glb(document, data[20 + json_length + 8 :])
