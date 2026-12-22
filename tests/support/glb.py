"""Reads a GLB file the way a consumer would: the JSON chunk, the binary chunk and typed accessors."""

import json
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from figures.glb_container import ACCESSOR_WIDTHS, STRUCT_FORMATS, ComponentType

type Position = tuple[float, float, float]
type Quaternion = Sequence[float]
# The bone that carries most of each corner of a triangle, and where the corners are.
type Triangle = tuple[tuple[str, str, str], tuple[Position, Position, Position]]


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


def _turned(rotation: Quaternion, vector: Position) -> Position:
    conjugate = (-rotation[0], -rotation[1], -rotation[2], rotation[3])
    x, y, z, _ = _product(_product(rotation, (*vector, 0.0)), conjugate)
    return x, y, z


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

    def _bone_frames(self, turns: Mapping[str, Quaternion] | None) -> dict[str, tuple[Position, Quaternion]]:
        """The world position and rotation of every humanoid bone, from the nodes' translations down the hierarchy,
        with the bones in `turns` rotated."""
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
            moved_x, moved_y, moved_z = _turned(rotation, (x, y, z))
            return (origin_x + moved_x, origin_y + moved_y, origin_z + moved_z), _product(rotation, own)

        return {name: world(node) for name, node in bones.items()}

    def bone_positions(self, turns: Mapping[str, Quaternion] | None = None) -> dict[str, Position]:
        """The world position of every humanoid bone, with the bones in `turns` rotated."""
        return {name: position for name, (position, _) in self._bone_frames(turns).items()}

    def bone_point(self, bone: str, offset: Position, turns: Mapping[str, Quaternion]) -> Position:
        """Where the place `offset` from `bone`, along the bone's own axes, is with the bones in `turns` rotated."""
        (x, y, z), rotation = self._bone_frames(turns)[bone]
        moved_x, moved_y, moved_z = _turned(rotation, offset)
        return x + moved_x, y + moved_y, z + moved_z

    def carried_vertices(self, primitive: dict[str, Any]) -> list[tuple[tuple[float, ...], dict[int, float]]]:
        """Each vertex of a skinned primitive: its position and the weight of each bone's node that carries it."""
        joints = self.document["skins"][0]["joints"]
        attributes = primitive["attributes"]
        rows = zip(
            self.accessor(attributes["POSITION"]),
            self.accessor(attributes["JOINTS_0"]),
            self.accessor(attributes["WEIGHTS_0"]),
            strict=True,
        )
        return [
            (
                position,
                {joints[int(joint)]: weight for joint, weight in zip(joint_row, weight_row, strict=True) if weight},
            )
            for position, joint_row, weight_row in rows
        ]

    def posed_triangles(self, turns: Mapping[str, Quaternion]) -> list[Triangle]:
        """Every triangle of a figure's skinned meshes with the bones in `turns` rotated."""
        bone_of = {node: name for name, node in self.humanoid_bones().items()}
        bind, frames = self._bone_frames(None), self._bone_frames(turns)
        triangles: list[Triangle] = []
        for primitive in (primitive for mesh in self.document["meshes"] for primitive in mesh["primitives"]):
            vertices: list[tuple[str, Position]] = []
            for position, carriers in self.carried_vertices(primitive):
                placed = [0.0, 0.0, 0.0]
                for node, weight in carriers.items():
                    origin, rotation = frames[bone_of[node]]
                    at_rest = bind[bone_of[node]][0]
                    moved = _turned(rotation, tuple(a - b for a, b in zip(position, at_rest, strict=True)))
                    for axis in range(3):
                        placed[axis] += weight / sum(carriers.values()) * (origin[axis] + moved[axis])
                carrier = bone_of[max(carriers, key=carriers.__getitem__)]
                vertices.append((carrier, (placed[0], placed[1], placed[2])))
            corners = [int(index) for (index,) in self.accessor(primitive["indices"])]
            for first in range(0, len(corners), 3):
                (a, at_a), (b, at_b), (c, at_c) = (vertices[index] for index in corners[first : first + 3])
                triangles.append(((a, b, c), (at_a, at_b, at_c)))
        return triangles

    def primitives(self, mesh_name: str) -> list[dict[str, Any]]:
        mesh = next(mesh for mesh in self.document["meshes"] if mesh["name"] == mesh_name)
        return mesh["primitives"]

    def material_name(self, primitive: dict[str, Any]) -> str:
        return self.document["materials"][primitive["material"]]["name"]


def read_glb(data: bytes) -> Glb:
    json_length = struct.unpack_from("<I", data, 12)[0]
    document = json.loads(data[20 : 20 + json_length])
    return Glb(document, data[20 + json_length + 8 :])
