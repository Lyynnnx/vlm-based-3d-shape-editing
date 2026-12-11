"""Insert a geometric reflection of an accepted component without VLM or renders."""

from pathlib import Path
from uuid import uuid4

import numpy as np
import trimesh
from langchain_core.tools import tool


OPPOSITE_DIRECTIONS = (
    ("left", "right", "left_axis"),
    ("front", "back", "front_axis"),
    ("up", "down", "up_axis"),
)
OUTPUT_ROOT = Path(__file__).resolve().parent.parent / "mirrored_insertion_runs"


@tool
def mirrored_insertion_tool(
    initial_model_path: str,
    object_to_add_path: str,
    reference: dict,
    directions: list[str],
) -> dict:
    """Reflect an accepted component's exact mesh transform to the opposite side.

    ``reference`` holds the source component's scale, rotation, translation,
    object-relative axes and center as saved after its first accepted insertion.
    """
    matched = [axis for first, second, axis in OPPOSITE_DIRECTIONS
               if ((first in reference["directions"] and second in directions)
                   or (second in reference["directions"] and first in directions))]
    if len(matched) != 1:
        raise ValueError(f"Expected exactly one opposite direction pair: {directions!r}")
    axis_name = matched[0]
    normal = np.asarray(reference[axis_name], dtype=float)
    center = np.asarray(reference["base_center"], dtype=float)
    if normal.shape != (3,) or center.shape != (3,) or not np.isfinite(normal).all() or not np.isfinite(center).all():
        raise ValueError("Invalid object symmetry plane")
    norm = np.linalg.norm(normal)
    if norm < 1e-8:
        raise ValueError("Symmetry plane normal cannot be zero")
    normal /= norm

    scale = float(reference["scale"])
    rotation = np.asarray(reference["rotation"], dtype=float)
    translation = np.asarray(reference["translation"], dtype=float)
    if (not np.isfinite(scale) or scale <= 0 or rotation.shape != (3, 3)
            or translation.shape != (3,) or not np.isfinite(rotation).all()
            or not np.isfinite(translation).all()):
        raise ValueError("Invalid source component transform")
    source_transform = np.eye(4)
    source_transform[:3, :3] = scale * rotation
    source_transform[:3, 3] = translation
    reflection = np.eye(4)
    reflection[:3, :3] -= 2 * np.outer(normal, normal)
    reflection[:3, 3] = 2 * np.dot(center, normal) * normal
    mirrored_transform = reflection @ source_transform

    base_path, component_path = Path(initial_model_path), Path(object_to_add_path)
    for path in (base_path, component_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    base_scene = trimesh.load(str(base_path), force="scene", process=False)
    component_scene = trimesh.load(str(component_path), force="scene", process=False)
    result = trimesh.Scene()
    for mesh in base_scene.dump():
        if isinstance(mesh, trimesh.Trimesh) and len(mesh.faces):
            result.add_geometry(mesh.copy())
    component_count = 0
    for mesh in component_scene.dump():
        if isinstance(mesh, trimesh.Trimesh) and len(mesh.faces):
            copy = mesh.copy()
            copy.apply_transform(mirrored_transform)
            result.add_geometry(copy)
            component_count += 1
    if not component_count:
        raise ValueError(f"No meshes in component: {component_path}")
    output_dir = Path(OUTPUT_ROOT) / uuid4().hex
    output_dir.mkdir(parents=True, exist_ok=False)
    output_path = output_dir / "mirrored_edited_object.glb"
    result.export(output_path)
    metadata = {**reference, "directions": list(directions),
                "component_path": str(component_path.resolve()),
                "scale": scale, "rotation": (mirrored_transform[:3, :3] / scale).tolist(),
                "translation": mirrored_transform[:3, 3].tolist(),
                "transform_matrix": mirrored_transform.tolist(),
                "mirror_axis": axis_name, "mirrored": True}
    return {"mesh_path": str(output_path.resolve()), "insertion_metadata": metadata}
