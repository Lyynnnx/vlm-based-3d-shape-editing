"""Material-aware rendering and orientation review for the PCA notebook."""

import json
from pathlib import Path

import numpy as np
import ollama
import open3d as o3d
import trimesh
from PIL import Image, ImageDraw

from tools.inference_timing import timed_chat


def _albedo(part):
    visual = part.visual
    material = getattr(visual, "material", None)
    if material is None:
        return None, None
    texture = getattr(material, "baseColorTexture", None)
    if texture is None:
        texture = getattr(material, "image", None)
    if getattr(visual, "uv", None) is None:
        texture = None
    if texture is None:
        return None, np.asarray(material.main_color, dtype=float) / 255
    factor = getattr(material, "baseColorFactor", None)
    rgba = np.ones(4) if factor is None else np.asarray(factor, dtype=float) / 255
    return texture, rgba


def vertex_preview_colors(part):
    """Approximate textures with vertex colors for Plotly's interactive mesh."""
    texture, factor = _albedo(part)
    if texture is not None:
        return np.uint8(trimesh.visual.color.uv_to_color(part.visual.uv, texture) * factor)
    if factor is not None:
        return np.tile(np.uint8(factor * 255), (len(part.vertices), 1))
    colors = getattr(part.visual, "vertex_colors", None)
    if colors is not None and np.shape(colors) == (len(part.vertices), 4):
        return colors
    return np.tile([170, 179, 192, 255], (len(part.vertices), 1))


def render_color_views(scene, views, center, extent, output_dir, size=360):
    """Keep texture and material boundaries by rendering each scene mesh separately."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    renderer = o3d.visualization.rendering.OffscreenRenderer(size, size)
    try:
        renderer.scene.set_background([0.2, 0.2, 0.2, 1.0])
        for i, part in enumerate(scene.dump()):
            if not isinstance(part, trimesh.Trimesh) or not len(part.faces):
                continue
            mesh = o3d.geometry.TriangleMesh(
                o3d.utility.Vector3dVector(part.vertices),
                o3d.utility.Vector3iVector(part.faces),
            )
            mesh.compute_vertex_normals()
            material = o3d.visualization.rendering.MaterialRecord()
            material.shader = "defaultLit"
            texture, factor = _albedo(part)
            if factor is not None:
                material.base_color = factor.tolist()
            else:
                mesh.vertex_colors = o3d.utility.Vector3dVector(vertex_preview_colors(part)[:, :3] / 255)
            if texture is not None:
                mesh.triangle_uvs = o3d.utility.Vector2dVector(part.visual.uv[part.faces].reshape(-1, 2))
                material.albedo_img = o3d.geometry.Image(np.ascontiguousarray(texture.convert("RGB")))
            renderer.scene.add_geometry(f"mesh_{i}", mesh, material)

        paths = []
        half = extent * 0.8
        projection = o3d.visualization.rendering.Camera.Projection.Ortho
        for name, (eye, up) in views.items():
            renderer.scene.camera.look_at(center, eye, up)
            renderer.scene.camera.set_projection(projection, -half, half, -half, half, extent * 0.01, extent * 11)
            path = output / f"{name}.png"
            if not o3d.io.write_image(str(path), renderer.render_to_image()):
                raise OSError(f"Could not save render: {path}")
            paths.append((eye, str(path)))
        return paths
    finally:
        renderer.scene.clear_geometry()


def review_orientation(host, model, original_views, pca_views, timeout=240, debug=True):
    if not original_views or len(original_views) != len(pca_views):
        raise ValueError("Provide the same set of camera views for both poses")
    camera_names = [Path(path).stem for path in original_views]
    if camera_names != [Path(path).stem for path in pca_views]:
        raise ValueError("Original and PCA renders must be in the same camera order")
    output = Path(pca_views[0]).parent.parent / "review_pairs"
    output.mkdir(parents=True, exist_ok=True)
    by_camera = dict(zip(camera_names, zip(original_views, pca_views)))
    # Judge vertical alignment from level cameras. Top and bottom remain preview-only.
    order = [name for name in ("plus_x", "minus_x", "plus_z") if name in by_camera]
    if not order:
        raise ValueError("Provide level axis views for orientation review")
    client = ollama.Client(host=host, timeout=timeout)
    observations = []
    for name in order:
        original, pca = by_camera[name]
        first = _judge_pair(client, model, name, original, pca, output, False, debug)
        observations.append(first)
        if first["choice"] == "tie":
            continue
        swapped = _judge_pair(client, model, name, pca, original, output, True, debug)
        observations.append(swapped)
        if first["choice"] == swapped["choice"]:
            return {"choice": first["choice"], "reason": first["reason"], "comparisons": observations}
    return {"choice": "tie", "reason": "No consistent alignment preference across the tested comparisons.",
            "comparisons": observations}


def _judge_pair(client, model, camera, left_path, right_path, output, swapped, debug):
    with Image.open(left_path) as left, Image.open(right_path) as right:
        if left.size != right.size:
            raise ValueError("Compare renders with matching image dimensions")
        width, height = left.size
        pair = Image.new("RGB", (width * 2, height + 40), "white")
        labels = ImageDraw.Draw(pair)
        labels.text((12, 12), "A — LEFT", fill="black")
        labels.text((width + 12, 12), "B — RIGHT", fill="black")
        pair.paste(left, (0, 40))
        pair.paste(right, (width, 40))
        path = output / f"{camera}{'_swapped' if swapped else ''}.png"
        pair.save(path)

    response = timed_chat(
        client, label=f"PCA review {camera}{' swapped' if swapped else ''}", debug=debug, model=model, think=False,
        messages=[
            {"role": "system", "content": (
                "Compare the left image A and right image B, two orientations of the same model from "
                "one level camera. Image vertical is world up. Identify body landmarks in each panel "
                "before deciding. For a duck, look for a head above the body and a broad, roughly level "
                "underside. A view of the belly from a level camera suggests roll. For a humanoid, trace "
                "the hips–torso–head line and compare the elevations of the feet. Ignore accessories. "
                "Choose the upright panel when one is clearly tilted or lies on its side. Use tie "
                "only when both look comparably upright or key landmarks are obscured. In reason, "
                "include one concrete observation about A and one about B."
            )},
            {"role": "user", "content": "Which panel shows the more upright pose: A (left), B (right), or tie?",
             "images": [str(path)]},
        ],
        format={"type": "object",
                "properties": {"choice": {"type": "string", "enum": ["A", "B", "tie"]},
                               "reason": {"type": "string"}},
                "required": ["choice", "reason"]},
        options={"temperature": 0.0, "num_ctx": 8192, "num_predict": 192},
    )
    verdict = json.loads(response["message"]["content"])
    if (not isinstance(verdict, dict) or type(verdict.get("choice")) is not str
            or verdict["choice"] not in {"A", "B", "tie"}
            or not isinstance(verdict.get("reason"), str) or not verdict["reason"].strip()):
        raise ValueError(f"Invalid orientation verdict: {verdict!r}")
    mapping = {"A": "pca", "B": "original"} if swapped else {"A": "original", "B": "pca"}
    return {"camera": camera, "swapped": swapped, "panel_choice": verdict["choice"],
            "choice": mapping.get(verdict["choice"], "tie"), "reason": verdict["reason"],
            "image": str(path)}
