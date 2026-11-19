"""Deterministic surface points and world tracks for declared scene objects.

The labels are privileged episode sidecars. State index zero is the initial
state; index ``t + 1`` is the result of LeRobot row ``t``'s action.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from robocasa_relations.scene_identity import scene_identifier

TRACK_SCHEMA_VERSION = 1
VISUAL_GEOM_GROUP = 1


def _is_descendant(model: mujoco.MjModel, body_id: int, root_id: int) -> bool:
    while body_id > 0:
        if body_id == root_id:
            return True
        body_id = int(model.body_parentid[body_id])
    return False


def _visual_geoms(model: mujoco.MjModel, root_id: int) -> list[int]:
    geoms: list[int] = []
    for geom_id in range(model.ngeom):
        body_id = int(model.geom_bodyid[geom_id])
        if not _is_descendant(model, body_id, root_id):
            continue
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or ""
        if name.endswith("reg_bbox") or model.geom_group[geom_id] != VISUAL_GEOM_GROUP:
            continue
        if model.geom_rgba[geom_id, 3] <= 0:
            continue
        geoms.append(geom_id)
    return geoms


def _mesh_triangles(model: mujoco.MjModel, mesh_id: int) -> np.ndarray:
    vertex_start = int(model.mesh_vertadr[mesh_id])
    face_start = int(model.mesh_faceadr[mesh_id])
    vertices = model.mesh_vert[
        vertex_start : vertex_start + int(model.mesh_vertnum[mesh_id])
    ]
    faces = model.mesh_face[face_start : face_start + int(model.mesh_facenum[mesh_id])]
    return np.asarray(vertices[faces], dtype=np.float64)


def _sample_object_local_points(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    root_id: int,
    point_count: int,
    seed: int,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Sample visible geom surfaces and express them in the root-body frame."""
    mesh_triangles: list[np.ndarray] = []
    mesh_areas: list[np.ndarray] = []
    ellipsoids: list[tuple[int, float]] = []
    sources: list[dict[str, Any]] = []
    for geom_id in _visual_geoms(model, root_id):
        geom_type = int(model.geom_type[geom_id])
        geom_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id)
        if geom_type == mujoco.mjtGeom.mjGEOM_MESH:
            mesh_id = int(model.geom_dataid[geom_id])
            triangles = _mesh_triangles(model, mesh_id)
            rotation = data.geom_xmat[geom_id].reshape(3, 3)
            triangles = triangles @ rotation.T + data.geom_xpos[geom_id]
            areas = (
                np.linalg.norm(
                    np.cross(
                        triangles[:, 1] - triangles[:, 0],
                        triangles[:, 2] - triangles[:, 0],
                    ),
                    axis=1,
                )
                / 2
            )
            if np.any(areas > 0):
                mesh_triangles.append(triangles)
                mesh_areas.append(areas)
                sources.append(
                    {"geom": geom_name, "type": "mesh", "area_m2": float(areas.sum())}
                )
        elif geom_type == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
            a, b, c = np.asarray(model.geom_size[geom_id], dtype=np.float64)
            power = 1.6075
            area = (
                4
                * np.pi
                * (
                    (a**power * b**power + a**power * c**power + b**power * c**power)
                    / 3
                )
                ** (1 / power)
            )
            ellipsoids.append((geom_id, area))
            sources.append(
                {"geom": geom_name, "type": "ellipsoid", "area_m2": float(area)}
            )
        else:
            raise ValueError(f"Unsupported visible geom {geom_name}: type {geom_type}")
    if not sources:
        root_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, root_id)
        raise ValueError(f"Declared object {root_name} has no usable visible geometry")

    rng = np.random.default_rng(seed)
    triangles = (
        np.concatenate(mesh_triangles) if mesh_triangles else np.empty((0, 3, 3))
    )
    areas = np.concatenate(mesh_areas) if mesh_areas else np.empty(0)
    weights = np.concatenate((areas, [area for _, area in ellipsoids]))
    if weights.sum() <= 0:
        raise ValueError("Visible geometry has zero surface area")
    choices = rng.choice(len(weights), size=point_count, p=weights / weights.sum())
    world = np.empty((point_count, 3), dtype=np.float64)
    mesh_mask = choices < len(areas)
    if mesh_mask.any():
        chosen = triangles[choices[mesh_mask]]
        barycentric = rng.random((mesh_mask.sum(), 2))
        root = np.sqrt(barycentric[:, 0])
        world[mesh_mask] = (
            (1 - root[:, None]) * chosen[:, 0]
            + (root * (1 - barycentric[:, 1]))[:, None] * chosen[:, 1]
            + (root * barycentric[:, 1])[:, None] * chosen[:, 2]
        )
    for index, (geom_id, _) in enumerate(ellipsoids):
        mask = choices == len(areas) + index
        if not mask.any():
            continue
        directions = rng.normal(size=(mask.sum(), 3))
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        geom_points = directions * model.geom_size[geom_id]
        world[mask] = (
            geom_points @ data.geom_xmat[geom_id].reshape(3, 3).T
            + data.geom_xpos[geom_id]
        )

    root_rotation = data.xmat[root_id].reshape(3, 3)
    local = (world - data.xpos[root_id]) @ root_rotation
    return local.astype(np.float32), sources


def build_surface_point_tracks(
    model_xml: str,
    states: np.ndarray,
    scene: Mapping[str, Any],
    point_count: int,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Build N+1 tracks for every declared rigid object in a recorded episode."""
    if point_count <= 0:
        raise ValueError("point_count must be positive")
    model = mujoco.MjModel.from_xml_string(model_xml)
    data = mujoco.MjData(model)
    state_array = np.asarray(states, dtype=np.float64)
    if state_array.ndim != 2 or state_array.shape[1] != 1 + model.nq + model.nv:
        raise ValueError("Saved states do not match the recorded MuJoCo model")
    objects: Sequence[Mapping[str, Any]] = scene["objects"]
    scene_id = scene_identifier(scene)
    root_ids: list[int] = []
    local_points: list[np.ndarray] = []
    object_metadata: list[dict[str, Any]] = []

    data.time = state_array[0, 0]
    data.qpos[:] = state_array[0, 1 : 1 + model.nq]
    data.qvel[:] = state_array[0, 1 + model.nq :]
    mujoco.mj_forward(model, data)
    for object_index, obj in enumerate(objects):
        name = str(obj["name"])
        root_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{name}_main")
        if root_id < 0:
            raise ValueError(f"Declared object {name} has no root body")
        for joint_id in range(model.njnt):
            joint_body_id = int(model.jnt_bodyid[joint_id])
            if joint_body_id != root_id and _is_descendant(
                model, joint_body_id, root_id
            ):
                raise ValueError(
                    f"Declared object {name} has articulated child geometry"
                )
        seed_bytes = hashlib.sha256(f"{scene_id}:{name}".encode()).digest()[:8]
        seed = int.from_bytes(seed_bytes, "little")
        points, sources = _sample_object_local_points(
            model, data, root_id, point_count, seed
        )
        root_ids.append(root_id)
        local_points.append(points)
        object_metadata.append(
            {
                "object_index": object_index,
                "object_name": name,
                "instance_id": {"scene_id": scene_id, "object_name": name},
                "point_ids": f"0..{point_count - 1}",
                "sources": sources,
            }
        )

    local_array = np.stack(local_points)
    world = np.empty((len(state_array), len(objects), point_count, 3), dtype=np.float32)
    poses = np.empty((len(state_array), len(objects), 7), dtype=np.float64)
    for state_index, state in enumerate(state_array):
        data.time = state[0]
        data.qpos[:] = state[1 : 1 + model.nq]
        data.qvel[:] = state[1 + model.nq :]
        mujoco.mj_forward(model, data)
        for object_index, root_id in enumerate(root_ids):
            position = data.xpos[root_id]
            rotation = data.xmat[root_id].reshape(3, 3)
            world[state_index, object_index] = (
                local_array[object_index] @ rotation.T + position
            )
            poses[state_index, object_index, :3] = position
            poses[state_index, object_index, 3:] = data.xquat[root_id]  # MuJoCo wxyz

    arrays = {
        "local_points": local_array,
        "world_points": world,
        "root_poses_wxyz": poses,
    }
    metadata = {
        "version": TRACK_SCHEMA_VERSION,
        "scene_id": scene_id,
        "frame": "MuJoCo world, right-handed, meters",
        "local_frame": "declared object root body",
        "point_count_per_object": point_count,
        "state_count": len(state_array),
        "alignment": "state[0] initial; state[t+1] successor of action row t",
        "objects": object_metadata,
    }
    return arrays, metadata


def save_surface_point_tracks(
    output_dir: Path,
    model_xml: str,
    states: np.ndarray,
    scene: Mapping[str, Any],
    point_count: int,
) -> None:
    """Write compressed tracks and their human-readable semantic mapping."""
    arrays, metadata = build_surface_point_tracks(model_xml, states, scene, point_count)
    np.savez_compressed(output_dir / "surface_point_tracks.npz", **arrays)
    with (output_dir / "surface_point_tracks.json").open(
        "w", encoding="utf-8"
    ) as stream:
        json.dump(metadata, stream, indent=2, sort_keys=True)
        stream.write("\n")


def load_object_world_track(episode_dir: str | Path, object_name: str) -> np.ndarray:
    """Load an object's world points at every N+1 simulator state."""
    directory = Path(episode_dir)
    with (directory / "surface_point_tracks.json").open(encoding="utf-8") as stream:
        metadata = json.load(stream)
    names = [item["object_name"] for item in metadata["objects"]]
    if object_name not in names:
        raise KeyError(f"Object {object_name!r} is absent from surface tracks")
    with np.load(directory / "surface_point_tracks.npz") as archive:
        return np.asarray(archive["world_points"][:, names.index(object_name)]).copy()
