"""Opt-in axis-aligned survey cameras for the replacement experiment."""

import numpy as np
import open3d as o3d
import trimesh
from langchain_core.runnables.config import ensure_config

from utils import _remove_platform_only, render_n_views


def camera_profile():
    return ensure_config()["configurable"].get("camera_profile", "fibonacci")


def axis_cameras(center, extent, n_views=26):
    """Return axes, level 45° diagonals, and diagonals at ±45° elevation."""
    if not 1 <= n_views <= 26:
        raise ValueError("The axis camera profile supports 1 to 26 views")
    forward = (0, 0, 1)
    right = (1, 0, 0)
    axes = [forward, (0, 0, -1), right, (-1, 0, 0), (0, 1, 0), (0, -1, 0)]
    diagonals = [(1, 0, 1), (-1, 0, -1), (-1, 0, 1), (1, 0, -1)]
    horizontal = axes[:4] + diagonals
    inclined = []
    for x, _, z in horizontal:
        length = np.hypot(x, z)
        inclined.extend([(x / length, 1, z / length), (-x / length, -1, -z / length)])

    views = {}
    for index, direction in enumerate((axes + diagonals + inclined)[:n_views], start=1):
        direction = np.asarray(direction, dtype=float)
        direction /= np.linalg.norm(direction)
        up = [0, 1, 0] if abs(direction[1]) < 1 else [0, 0, -np.sign(direction[1])]
        views[f"view_{index:03d}"] = (np.asarray(center) + direction * extent * 2.2, np.asarray(up))
    return views


def _mesh_frame(mesh_input, is_objaverse_model):
    if isinstance(mesh_input, str):
        mesh_input = o3d.io.read_triangle_mesh(mesh_input)
    if isinstance(mesh_input, o3d.geometry.TriangleMesh):
        bounds = np.array([mesh_input.get_min_bound(), mesh_input.get_max_bound()])
    else:
        parts = mesh_input.dump() if isinstance(mesh_input, trimesh.Scene) else [mesh_input]
        parts = [part for part in parts if isinstance(part, trimesh.Trimesh) and len(part.faces)]
        if not parts:
            raise ValueError("Scene contains no renderable triangle meshes")
        if is_objaverse_model:
            parts = [_remove_platform_only(part) for part in parts]
        bounds = np.array([part.bounds for part in parts])
        bounds = np.stack((bounds[:, 0].min(axis=0), bounds[:, 1].max(axis=0)))
    center, extent = bounds.mean(axis=0), float((bounds[1] - bounds[0]).max())
    if extent <= 0:
        raise ValueError("Axis cameras require a mesh with non-zero extent")
    return center, extent


def render_axis_views(mesh_input, n_views=26, output_dir="rendered_views", width=1008, height=1008,
                      views=None, frame_scale=1.2, is_objaverse_model=True, camera_frame=None):
    if views is None:
        if camera_frame is None:
            camera_frame = _mesh_frame(mesh_input, is_objaverse_model)
        views = axis_cameras(*camera_frame, n_views)
    return render_n_views(mesh_input, n_views=n_views, output_dir=output_dir, width=width, height=height,
                          views=views, frame_scale=frame_scale, is_objaverse_model=is_objaverse_model,
                          camera_frame=camera_frame)


def render_survey_views(*args, **kwargs):
    render = render_axis_views if camera_profile() == "axis" else render_n_views
    return render(*args, **kwargs)
