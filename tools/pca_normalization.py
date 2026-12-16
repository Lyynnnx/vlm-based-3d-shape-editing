"""Experimental graph node for aligning mesh vertices with their principal axes."""

from pathlib import Path
from typing import TypedDict

import numpy as np
import trimesh


class PCANormalizationInput(TypedDict):
    mesh_path: str
    output_dir: str


def mesh_vertices(scene: trimesh.Scene) -> np.ndarray:
    """Collect all mesh vertices after applying each instance's scene transform."""
    parts = [mesh.vertices for mesh in scene.dump() if isinstance(mesh, trimesh.Trimesh)
             and len(mesh.vertices)]
    if not parts:
        raise ValueError("PCA requires a scene containing mesh vertices")
    return np.concatenate(parts)


def normalize_pca_node(state: PCANormalizationInput) -> dict:
    """Export a new GLB with its vertex centroid at the origin and PCA axes aligned."""
    path = Path(state["mesh_path"]).expanduser().resolve()
    scene = trimesh.load(str(path), force="scene", process=False)
    vertices = mesh_vertices(scene)
    center = vertices.mean(axis=0)
    centered = vertices - center
    _, singular_values, basis_rows = np.linalg.svd(centered, full_matrices=False)
    if len(singular_values) < 3 or singular_values[1] <= singular_values[0] * 1e-12:
        raise ValueError("PCA requires at least two non-degenerate mesh directions")

    # Resolve each of the first two sign ambiguities using the point cloud itself.
    # The third axis completes a right-handed frame.
    axes = basis_rows.T.copy()
    for axis in range(2):
        projection = centered @ axes[:, axis]
        scaled = projection / np.max(np.abs(projection))
        skew = np.mean(scaled**3)
        sign_reference = skew if abs(skew) > 1e-8 else scaled[np.argmax(np.abs(scaled))]
        if sign_reference < 0:
            axes[:, axis] *= -1
    axes[:, 2] = np.cross(axes[:, 0], axes[:, 1])

    world_to_pca = np.eye(4)
    world_to_pca[:3, :3] = axes.T
    world_to_pca[:3, 3] = -axes.T @ center
    normalized = scene.copy()
    normalized.apply_transform(world_to_pca)
    output_dir = Path(state["output_dir"]).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{path.stem}_pca.glb"
    normalized.export(output_path)
    variance = singular_values**2
    return {
        "normalized_mesh_path": str(output_path),
        "vertex_count": len(vertices),
        "pca_center_world": center.tolist(),
        "pca_axes_world": axes.T.tolist(),
        "explained_variance_ratio": (variance / variance.sum()).tolist(),
        "world_to_pca": world_to_pca.tolist(),
        "pca_to_world": np.linalg.inv(world_to_pca).tolist(),
    }
