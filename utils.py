import random
import time
from pathlib import Path

import requests
from segment_anything import sam_model_registry, SamPredictor
import torch
import cv2
import open3d as o3d
import ollama
from prompts import BOUNDING_BOX_GENERATOR_SYSTEM_PROMPT, PROMPT_ENHANCEMENT_SYSTEM_PROMPT
import json
import trimesh.visual
import os
import math
import matplotlib.pyplot as plt
from PIL import Image
from IPython.display import Image as IPyImage, display


import numpy as np
import trimesh
# =============================================================================
# 3D to multi-view 2D
# =============================================================================
#TODO: Clean the code
#TODO: В generate_bounding_box_for_image сейчас слишком много проверок. Убрать лишние и сделать код более читаемым
def _remove_platform_only(tmesh):
    """
    Remove small platforms for some objaverse models
    :param tmesh: Raw mesh
    :return: mesh without platforms
    """
    # Если на входе сцена, собираем все меши
    if isinstance(tmesh, trimesh.Scene):
        geoms = [g for g in tmesh.geometry.values() if isinstance(g, trimesh.Trimesh)]
        if not geoms:
            return tmesh
        components = []
        for g in geoms:
            components.extend(g.split(only_watertight=False))
    elif isinstance(tmesh, trimesh.Trimesh):
        components = tmesh.split(only_watertight=False)
    else:
        return tmesh

    if len(components) <= 1:
        return tmesh

    cat_parts = []
    for comp in components:
        extents = comp.extents
        # Платформа характеризуется почти нулевой высотой по Y и малым числом полигонов
        is_platform = (extents[1] < 0.05 * max(extents[0], extents[2])) and (len(comp.faces) < 100)

        if not is_platform:
            cat_parts.append(comp)

    # Объединяем обратно все части кота с сохранением текстур/цветов
    if cat_parts:
        return trimesh.util.concatenate(cat_parts)
    return tmesh

def _convert_trimesh_to_o3d(tmesh, is_objaverse_model = True):
    """Convert Trimesh to Open3D TriangleMesh by preserving the colors"""
    if is_objaverse_model:
        tmesh = _remove_platform_only(tmesh)


    o3d_mesh = o3d.geometry.TriangleMesh()
    o3d_mesh.vertices = o3d.utility.Vector3dVector(tmesh.vertices)
    o3d_mesh.triangles = o3d.utility.Vector3iVector(tmesh.faces)

    # Color transmition
    if hasattr(tmesh.visual, 'to_color'):
        color_visual = tmesh.visual.to_color()
        colors = color_visual.vertex_colors[:, :3] / 255.0
        o3d_mesh.vertex_colors = o3d.utility.Vector3dVector(colors)
    elif hasattr(tmesh.visual, 'vertex_colors') and tmesh.visual.vertex_colors is not None:
        colors = tmesh.visual.vertex_colors[:, :3] / 255.0
        o3d_mesh.vertex_colors = o3d.utility.Vector3dVector(colors)

    o3d_mesh.compute_vertex_normals()
    return o3d_mesh


def render_n_views(mesh_input, n_views=6, output_dir="rendered_views", width=1008, height=1008, views=None, frame_scale=1.2, is_objaverse_model=True, camera_frame=None):
    """
    Generates N images evenly distributed on a sphere around the mesh.
    Returns a list of tuples formatted as [(eye_pos, file_path), ...].

    Parameters:
        - mesh_input: file path (.obj), trimesh.Trimesh, trimesh.Scene, or o3d.geometry.TriangleMesh
        - n_views: number of viewpoints to generate if views is None
        - output_dir: directory to save rendered frames
        - width, height: resolution of output images
        - views: dict of viewpoints formatted as {"name": (eye_np_array, up_np_array)}.
                 If None, n_views camera positions will be calculated using Fibonacci Sphere algorithm.
        - frame_scale: Orthographic framing multiplier.
        - camera_frame: Optional (target_center, extent) shared by paired renders.
    """
    os.makedirs(output_dir, exist_ok=True)

    # Convert input object to Open3D TriangleMesh
    if isinstance(mesh_input, str):
        mesh = o3d.io.read_triangle_mesh(mesh_input)
    elif isinstance(mesh_input, trimesh.Trimesh):
        mesh = _convert_trimesh_to_o3d(mesh_input)
    elif isinstance(mesh_input, trimesh.Scene):
        # Bake each texture into vertex colors before joining geometries.
        # Concatenating textured meshes first mixes their distinct materials/UVs.
        mesh = o3d.geometry.TriangleMesh()
        for part in mesh_input.dump():
            if isinstance(part, trimesh.Trimesh) and len(part.faces):
                mesh += _convert_trimesh_to_o3d(part, is_objaverse_model=is_objaverse_model)
        if not mesh.has_triangles():
            raise ValueError("Scene contains no renderable triangle meshes")
    else:
        mesh = mesh_input

    mesh.compute_vertex_normals()

    # Automatically calculate center and camera offset distance
    bbox = mesh.get_axis_aligned_bounding_box()
    center = bbox.get_center()
    extent = bbox.get_max_extent()
    if camera_frame is not None:
        center, extent = camera_frame
    dist = extent * 2.2  # Camera offset distance

    # Generate N evenly spaced camera views using Fibonacci Sphere algorithm
    if views is None:
        views = {}
        phi = np.pi * (3.0 - np.sqrt(5.0))  # Golden angle in radians

        for i in range(n_views):
            # Calculate y-coordinate along the sphere axis from 1 to -1
            y = 1.0 - (i / float(n_views - 1)) * 2.0 if n_views > 1 else 0.0
            radius = np.sqrt(1.0 - y * y)  # Radius at height y
            theta = phi * i  # Golden angle increment

            # Calculate direction on sphere
            x = np.cos(theta) * radius
            z = np.sin(theta) * radius

            direction = np.array([x, y, z])
            eye = center + direction * dist

            # Set correct up-vector (avoid singular vector alignment near poles)
            if np.abs(y) > 0.99:
                up = np.array([0.0, 0.0, -1.0]) if y > 0 else np.array([0.0, 0.0, 1.0])
            else:
                up = np.array([0.0, 1.0, 0.0])

            views[f"view_{i + 1:03d}"] = (eye, up)

    # Setup Open3D offscreen renderer
    renderer = o3d.visualization.rendering.OffscreenRenderer(width, height)
    material = o3d.visualization.rendering.MaterialRecord()
    material.shader = "defaultLit"

    renderer.scene.add_geometry("mesh", mesh, material)
    renderer.scene.set_background(np.array([0.2, 0.2, 0.2, 1.0]))

    half_size = (extent / 2.0) * frame_scale
    aspect = width / height

    rendered_results = []

    for name, (eye, up) in views.items():
        # 1. Point the camera
        renderer.scene.camera.look_at(center, eye, up)

        # 2. Set orthographic projection
        renderer.scene.camera.set_projection(
            o3d.visualization.rendering.Camera.Projection.Ortho,
            -half_size * aspect, half_size * aspect,
            -half_size, half_size,
            0.1, dist * 5.0
        )

        # Render and save image
        img = renderer.render_to_image()
        file_path = os.path.join(output_dir, f"{name}.png")
        o3d.io.write_image(file_path, img)

        # Append tuple (camera_position, file_path) to results
        rendered_results.append((eye, file_path))

    del renderer  # Free resources

    return rendered_results


def measure_removed_region(before_path, after_path, selection_bounds):
    """Estimate world-space bounds of the surface that disappeared inside the selection."""
    before = trimesh.load(str(before_path), force="mesh")
    after = trimesh.load(str(after_path), force="mesh")
    bounds = np.asarray(selection_bounds, dtype=float)
    points, _ = trimesh.sample.sample_surface(before, 20000, seed=0)
    points = points[np.all((points >= bounds[0]) & (points <= bounds[1]), axis=1)]
    if not len(points):
        return bounds.tolist()

    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(
        o3d.core.Tensor(np.asarray(after.vertices, dtype=np.float32)),
        o3d.core.Tensor(np.asarray(after.faces, dtype=np.uint32)),
    )
    distances = scene.compute_distance(o3d.core.Tensor(points.astype(np.float32))).numpy()
    # Ignore shallow resurfacing from hole filling or smoothing when a larger
    # geometric change is present in the same selection.
    threshold = max(before.extents.max() * 0.01, float(np.quantile(distances, 0.98)) * 0.20)
    removed = points[distances > threshold]
    if len(removed) < 20:
        return bounds.tolist()
    return np.quantile(removed, [0.01, 0.99], axis=0).tolist()


def show_rendered_grid(input_dir="rendered_views", n_views=None, cols=4):
    """
    Displays a grid of N rendered view images.

    Parameters:
        - input_dir: Directory where rendered view images are stored
        - n_views: Maximum number of images to display (if None, displays all found images)
        - cols: Number of columns in the grid layout (default is 4)
    """
    if not os.path.exists(input_dir):
        print(f"Directory {input_dir} does not exist.")
        return

    # Collect and sort all image files in the input directory
    image_files = sorted([f for f in os.listdir(input_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])

    if not image_files:
        print(f"No rendered images found in directory {input_dir}.")
        return

    # Limit the number of images if n_views is specified
    if n_views is not None:
        image_files = image_files[:n_views]

    total_views = len(image_files)

    # Automatically calculate rows and columns count
    cols = min(total_views, cols)
    rows = math.ceil(total_views / cols)

    # Create Matplotlib figure with dynamic size based on grid dimensions
    fig, axes = plt.subplots(rows, cols, figsize=(3.5 * cols, 3.5 * rows))

    # Flatten axes array to ensure consistent 1D indexing
    if total_views == 1:
        axes = [axes]
    else:
        axes = axes.flatten()

    # Draw each rendered image onto the grid
    for i, file_name in enumerate(image_files):
        path = os.path.join(input_dir, file_name)
        img = Image.open(path)

        axes[i].imshow(img)
        title = os.path.splitext(file_name)[0].replace('_', ' ').capitalize()
        axes[i].set_title(title, fontsize=10)
        axes[i].axis('off')

    # Turn off remaining empty subplots if total_views is not divisible by cols
    for j in range(total_views, len(axes)):
        axes[j].axis('off')

    plt.tight_layout()
    plt.show()

# ==============================================================================
# VLM-based bounding box generation
# ==============================================================================
# def generate_bounding_box_for_image(
#     ollama_host,
#     image_path,
#     user_prompt,
#     model_name="qwen3-vl:8b",
#     temperature=0.1,
# ):
#     """Locate a part and return JSON with a pixel-space bounding box.
#
#     A visible target returns {"is_found": true, "bbox_2d": [x1,y1,x2,y2]}.
#     A genuinely absent target returns {"is_found": false, "bbox_2d": null}.
#     Inference/format failures raise RuntimeError or ValueError, never 'not found'.
#     """
#
#     with Image.open(image_path) as image:
#         width, height = image.size
#
#     name = model_name.lower()
#     is_qwen3 = "qwen3" in name
#     is_qwen25 = "qwen2.5" in name
#     if not (is_qwen3 or is_qwen25):
#         raise ValueError(f"Unknown coordinate convention for {model_name!r}")
#
#     system_prompt = BOUNDING_BOX_GENERATOR_SYSTEM_PROMPT
#     if is_qwen25:
#         system_prompt = system_prompt.replace(
#             "Coordinates must be integers normalized to [0, 1000],",
#             f"Coordinates must be absolute pixel integers for a {width}x{height} image,",
#         )
#
#     client = ollama.Client(host=ollama_host)
#     messages = [
#         {"role": "system", "content": system_prompt},
#         {"role": "user", "content": str(user_prompt), "images": [str(image_path)]},
#     ]
#
#     # Retrying a truncated generation is different from a legitimate 'not found'.
#     #limits = (1024, 4096) if is_qwen3 else (1024, 2048)
#     content = None
#     last_reason = None
#     # for attempt, limit in enumerate(limits, 1):
#     kwargs = {
#         "model": model_name,
#         "messages": messages,
#         "format": "json",
#         "options": {"temperature": temperature},
#     }
#     if is_qwen3:
#         kwargs["think"] = False
#         response = client.chat(**kwargs)
#         content = response["message"]["content"]
#         last_reason = response.get("done_reason")
#
#     try:
#         result = json.loads(content)
#     except json.JSONDecodeError as exc:
#         raise ValueError(f"Invalid JSON from {model_name} for {image_path}: {content[:400]!r}") from exc
#     if not isinstance(result, dict) or type(result.get("is_found")) is not bool:
#         raise ValueError(f"Invalid detection response: {result!r}")
#     if result["is_found"] is False:
#         return json.dumps({"is_found": False, "bbox_2d": None})
#
#     bbox = result.get("bbox_2d")
#     if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
#         raise ValueError(f"Invalid bbox_2d: {bbox!r}")
#     if any(isinstance(v, bool) for v in bbox):
#         raise ValueError(f"Boolean bbox coordinate: {bbox!r}")
#     try:
#         coords = [float(v) for v in bbox]
#     except (ValueError, TypeError) as exc:
#         raise ValueError(f"Non-numeric bbox: {bbox!r}") from exc
#     if not all(math.isfinite(v) for v in coords):
#         raise ValueError(f"Non-finite bbox: {bbox!r}")
#     if is_qwen3:
#         if not all(0 <= v <= 1000 for v in coords):
#             raise ValueError(f"Qwen3 coordinates outside [0,1000]: {bbox!r}")
#         coords = [coords[0]*width/1000, coords[1]*height/1000,
#                   coords[2]*width/1000, coords[3]*height/1000]
#     x1, y1, x2, y2 = coords
#     if x1 >= x2 or y1 >= y2:
#         raise ValueError(f"Inverted bbox: {bbox!r}")
#     x1, y1 = max(0, min(width-1, round(x1))), max(0, min(height-1, round(y1)))
#     x2, y2 = max(0, min(width-1, round(x2))), max(0, min(height-1, round(y2)))
#     if x1 >= x2 or y1 >= y2:
#         raise ValueError(f"Collapsed bbox after conversion: {bbox!r}")
#     return json.dumps({"is_found": True, "bbox_2d": [x1, y1, x2, y2]})


# ==============================================================================
# Image Segmentation
# ==============================================================================
# def download_SAM_weights() -> str:
#     """
#     Download SAM weights.
#     :return: path to the SAM weights
#     """
#
#     # prepare the folder for weights
#     weights_dir = "./weights"
#     os.makedirs(weights_dir, exist_ok=True)
#     weights_filename = "sam_vit_h_4b8939.pth"
#     weights_path = os.path.join(weights_dir, weights_filename)
#
#     # download the model weights
#     url = "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth"
#     if not os.path.exists(weights_path):
#         # if weights are not installed yet
#         torch.hub.download_url_to_file(url, weights_path)
#         print("Download of SAM weight complete")
#     else:
#         print("./weights are already installed")
#
#     return weights_path

# def segment_image(image_path: str, x1, y1, x2, y2):
#     """
#     Generate a mask for specific object in the image inside the bounding box
#     :param image_path: path to the image
#     :param x1: upper left x coordinate
#     :param y1: upper left y coordinate
#     :param x2: lower right x coordinate
#     :param y2: lower right y coordinate
#     :return: boolean mask for specific object in the image
#     """
#     SAM_weights = download_SAM_weights()
#     model_type = "vit_h"
#     device = "cuda" if torch.cuda.is_available() else "cpu"
#
#     # load SAM to RAM
#     sam = sam_model_registry[model_type](checkpoint=SAM_weights)
#     sam.to(device=device)
#     predictor = SamPredictor(sam)
#
#     # setup the current image
#     image = cv2.imread(image_path)
#     image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
#
#     input_image = predictor.transform.apply_image(image)
#     input_image_torch = torch.as_tensor(input_image, device=device, dtype=torch.float32)
#     input_image_torch = input_image_torch.permute(2, 0, 1).contiguous()[None, :, :, :]
#     predictor.set_torch_image(input_image_torch, image.shape[:2])
#
#     # form the box
#     input_box = np.array([x1, y1, x2, y2])
#
#     # start segmentation for given image on the bounding box
#     masks, scores, logits = predictor.predict(
#         point_coords=None,
#         point_labels=None,
#         box=input_box,
#         multimask_output=False # output one mask instead of many masks
#     )
#
#     # masks — numpy array of booleans (1, H, W)
#     return masks[0]

# def visualize_segmentation(image_path: str, mask, x1, y1, x2, y2):
#     """
#     Visualize the segmentation mask on the image including bounding box
#     :param image_path:
#     :param mask:
#     :param x1:
#     :param y1:
#     :param x2:
#     :param y2:
#     :return:
#     """
#     image = cv2.imread(image_path)
#     print("Image size (H, W, C):", image.shape)
#     image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
#     plt.figure(figsize=(10, 10))
#     plt.imshow(image)  # original image
#
#     # apply the mask
#     if mask is not None:
#         overlay = np.zeros((*mask.shape, 4), dtype=np.float32)
#         overlay[mask] = [1.0, 0.0, 0.0, 0.5]  # Color of the mask
#         plt.imshow(overlay)
#
#     # Show bounding box
#     plt.gca().add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1,
#                                       edgecolor='yellow', facecolor='none', linewidth=2))
#
#     plt.title("Output of SAM including bounding box")
#     plt.axis('off')
#     plt.show()

# ==============================================================================
# Segmentation Masks to 3D Mesh
# ==============================================================================

def project_masks_to_3d(mesh, masks_data, width=1008, height=1008, min_views=1, normal_thresh=0.3, frame_scale = 1.2):
    """
    Projects 2D masks onto a 3D trimesh model using camera parameters with Z-Buffer depth testing.

    Parameters:
        mesh: trimesh.Trimesh object
        masks_data: list or dict containing mask and camera positions.
        width, height: Resolution of the rendered views
        min_views: Minimum view hits required to mark vertex (set to 2 for strict voting)
        normal_thresh: Threshold for back-face culling (0.3 eliminates tangential angles)
        frame_scale: How far the camera is from object

    Returns:
        colored_mesh: trimesh.Trimesh with green highlighted masked vertices
        mask_submesh: trimesh.Trimesh submesh of the masked region
    """
    # Work on triangles: interpolated vertex colors create a green halo on
    # neighbouring faces, even when their centres are outside the 2D mask.
    face_centers = mesh.triangles_center
    face_normals = mesh.face_normals

    bounds = mesh.bounds
    center = bounds.mean(axis=0)
    extent = mesh.extents.max()

    half_size = (extent / 2.0) * frame_scale
    aspect = width / height

    face_hit_count = np.zeros(len(mesh.faces), dtype=int)
    face_visible_count = np.zeros(len(mesh.faces), dtype=int)
    rel_faces = face_centers - center

    ray_mesh = o3d.t.geometry.TriangleMesh(
        o3d.core.Tensor(np.asarray(mesh.vertices), dtype=o3d.core.Dtype.Float32),
        o3d.core.Tensor(np.asarray(mesh.faces), dtype=o3d.core.Dtype.UInt32),
    )
    ray_scene = o3d.t.geometry.RaycastingScene()
    ray_scene.add_triangles(ray_mesh)

    # Unify masks_data into a list of tuples: (mask, eye, up)
    items = []
    if isinstance(masks_data, dict):
        for val in masks_data.values():
            if isinstance(val, dict):
                mask = val["mask"]
                eye = np.array(val["eye"], dtype=float)
                up = np.array(val["up"], dtype=float) if "up" in val and val["up"] is not None else None
            elif isinstance(val, (tuple, list)):
                mask = val[0]
                eye = np.array(val[1], dtype=float)
                up = np.array(val[2], dtype=float) if len(val) > 2 else None
            items.append((mask, eye, up))
    elif isinstance(masks_data, (list, tuple)):
        for val in masks_data:
            if isinstance(val, dict):
                mask = val["mask"]
                eye = np.array(val["eye"], dtype=float)
                up = np.array(val["up"], dtype=float) if "up" in val and val["up"] is not None else None
            elif isinstance(val, (tuple, list)):
                mask = val[0]
                eye = np.array(val[1], dtype=float)
                up = np.array(val[2], dtype=float) if len(val) > 2 else None
            items.append((mask, eye, up))

    for mask_img, eye, up in items:
        # Convert mask to boolean numpy array
        mask_arr = np.asarray(mask_img)
        if mask_arr.ndim == 3:
            mask_arr = mask_arr[..., 0]
        mask_arr = mask_arr > 0 if mask_arr.dtype == bool else mask_arr > 128
        image_height, image_width = mask_arr.shape

        # Camera orientation basis
        z_cam = (eye - center) / np.linalg.norm(eye - center)

        # Auto-detect 'up' vector if missing
        if up is None:
            if np.abs(z_cam[1]) > 0.99:  # Top or Bottom view
                up = np.array([0.0, 0.0, -1.0]) if z_cam[1] > 0 else np.array([0.0, 0.0, 1.0])
            else:
                up = np.array([0.0, 1.0, 0.0])

        x_cam = np.cross(up, z_cam)
        x_cam /= np.linalg.norm(x_cam)
        y_cam = np.cross(z_cam, x_cam)
        y_cam /= np.linalg.norm(y_cam)

        # 1. Back-face culling (усилен с 0.1 до 0.3)
        visible_mask = np.dot(face_normals, z_cam) > normal_thresh

        # 2. Project 3D coordinates to NDC & pixels
        x_proj = np.dot(rel_faces, x_cam)
        y_proj = np.dot(rel_faces, y_cam)

        u_ndc = x_proj / (half_size * aspect)
        v_ndc = y_proj / half_size

        px = np.round((u_ndc + 1.0) / 2.0 * (image_width - 1)).astype(int)
        py = np.round((1.0 - v_ndc) / 2.0 * (image_height - 1)).astype(int)
        in_frame = (px >= 0) & (px < image_width) & (py >= 0) & (py < image_height)
        candidates = np.flatnonzero(visible_mask & in_frame)
        if len(candidates) == 0:
            continue

        # Orthographic rays have the same direction for every image pixel.
        origins = face_centers[candidates] + z_cam * (2.0 * extent)
        directions = np.broadcast_to(-z_cam, origins.shape)
        rays = np.concatenate((origins, directions), axis=1).astype(np.float32)
        hits = ray_scene.cast_rays(o3d.core.Tensor(rays))
        first_faces = hits['primitive_ids'].numpy()
        visible_faces = candidates[first_faces == candidates]
        face_visible_count[visible_faces] += 1
        face_hit_count[visible_faces] += mask_arr[py[visible_faces], px[visible_faces]]

    # Применяем фильтр по количеству ракурсов
    masked_faces = (face_hit_count >= min_views)

    # --- Color 3D Mesh ---
    colored_mesh = mesh.copy()
    colors = np.full((len(mesh.faces), 4), [180, 180, 180, 255], dtype=np.uint8)
    colors[masked_faces] = [0, 255, 0, 255]
    colored_mesh.visual = trimesh.visual.ColorVisuals(mesh=colored_mesh, face_colors=colors)

    # --- Extract Mask Submesh ---
    mask_submesh = mesh.submesh([masked_faces], append=True)

    return colored_mesh, mask_submesh

# ==============================================================================
# 3d Object Generation From Text
# ==============================================================================
COMFY_URL = "http://192.168.178.23:8188"
PROJECT_ROOT = Path(__file__).resolve().parent
COMFY_WORKFLOW_DIR = PROJECT_ROOT / "comfyUI_workflows"

def _wait_for_completion(prompt_id, timeout=1000, poll_interval=1.0):
    """
    Performs busy waiting to extract file from queue when ComfyUI is done with a task
    :param prompt_id: id of image in queue
    :param timeout: time to wait for completion
    :param poll_interval: time between requests
    :return: the extracted file
    """
    start = time.time()
    last_progress = start
    print(f"Waiting for ComfyUI job {prompt_id}…", flush=True)

    while time.time() - start < timeout:
        r = requests.get(f"{COMFY_URL}/history/{prompt_id}", timeout=(5, 30))
        r.raise_for_status()
        history = r.json()

        if prompt_id in history:
            item = history[prompt_id]
            status = item.get("status", {})
            if status.get("status_str") == "error":
                raise RuntimeError(f"ComfyUI error for job {prompt_id}: {status}")
            if status.get("completed", True):
                print(f"ComfyUI job finished in {time.time() - start:.0f}s", flush=True)
                return item

        now = time.time()
        if now - last_progress >= 15:
            queue_state = "not listed in the active queue"
            try:
                queue_response = requests.get(f"{COMFY_URL}/queue", timeout=(5, 10))
                queue_response.raise_for_status()
                queue_data = queue_response.json()
                for queue_name, label in (("queue_running", "running"), ("queue_pending", "pending")):
                    entries = queue_data.get(queue_name, [])
                    if any(len(entry) > 1 and entry[1] == prompt_id for entry in entries):
                        queue_state = label
                        break
            except requests.RequestException as exc:
                queue_state = f"queue status unavailable ({exc.__class__.__name__})"
            print(
                f"ComfyUI is still processing ({now - start:.0f}s elapsed; "
                f"job state: {queue_state})…",
                flush=True,
            )
            last_progress = now
        time.sleep(poll_interval)

    raise TimeoutError(
        f"ComfyUI job {prompt_id} did not finish within {timeout}s. "
        "Check the ComfyUI queue and server console for a failed or stalled node."
    )


def _extract_image_info(history_item, save_node_id="9"):
    """
    Extracts information from the file to download it in future
    save_node_id = ID of SaveImage node in comfy config.
    9 for text_to_image workflow
    """
    outputs = history_item.get("outputs", {})
    if save_node_id not in outputs:
        raise KeyError(f"Node {save_node_id} not found in outputs: {list(outputs.keys())}")

    node_output = outputs[save_node_id]
    images = node_output.get("images", [])

    if not images:
        raise ValueError("No images returned by SaveImage node")

    return images[0]  # take first image


def _download_file(file_info, output_path="generated.png"):
    """
    Downloads the file by given file info
    image_info looks like that:
    {
        'filename': 'Flux2-Klein_00001_.png',
        'subfolder': '',
        'type': 'output'
    }
    :param file_info: information of the file that should be downloaded
    :param output_path: path where the file should be downloaded
    :return: the path to the downloaded file
    """
    r = requests.get(f"{COMFY_URL}/view", params=file_info, timeout=(5, 120))
    r.raise_for_status()

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(r.content)
    return output_path

def _enhance_prompt(prompt, ollama_host):
    """
    Enhances simple prompt to fit the image generation model
    :param prompt: input prompt
    :param ollama_host: ollama host
    :return: enhanced prompt
    """
    client = ollama.Client(host=ollama_host)

    response = client.chat(
        model="qwen3-vl:8b-instruct",
        messages=[
            {
                "role": "system",
                "content": PROMPT_ENHANCEMENT_SYSTEM_PROMPT
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        think=False,
        options={"temperature": 0.2}
    )

    return response["message"]["content"]

def generate_image_from_text(prompt, ollama_host= "192.168.178.23"):
    """
    Generates image from ComfyUI for given text prompt and displays it.
    :param prompt: text describing the image that should be generated
    :return: path to generated image
    """
    enhanced_prompt = _enhance_prompt(prompt, ollama_host)
    print(f"""
    GENERATING IMAGE FOR PROMPT:
    {prompt}""")
    print(f"enhanced prompt: {enhanced_prompt}")
    with (COMFY_WORKFLOW_DIR / "image_flux2_large_text_to_image.json").open(encoding="utf-8") as f:
        workflow = json.load(f)

        # Positive prompt
        workflow["98:6"]["inputs"]["text"] = enhanced_prompt

        # Random seed
        workflow["98:25"]["inputs"]["noise_seed"] = random.randint(0, 2**32 - 1)

        # Disable turbo for better quality
        workflow["98:104"]["inputs"]["value"] = False

        # Normal steps (used when turbo=False)
        workflow["98:100"]["inputs"]["value"] = 28

        # Guidance
        workflow["98:26"]["inputs"]["guidance"] = 4.0

        # Resolution
        workflow["98:47"]["inputs"]["width"] = 1024
        workflow["98:47"]["inputs"]["height"] = 1024
        workflow["98:48"]["inputs"]["width"] = 1024
        workflow["98:48"]["inputs"]["height"] = 1024

    response = requests.post(
        f"{COMFY_URL}/prompt",
        json={"prompt": workflow},
        timeout=(5, 60),
    )

    response.raise_for_status()
    prompt_id = response.json()["prompt_id"]

    # collect the generated image
    history_item = _wait_for_completion(prompt_id)

    # extract image metadata
    image_info = _extract_image_info(history_item, save_node_id="9")

    # download image
    image_path = _download_file(
        image_info,
        output_path=PROJECT_ROOT / "generated_images" / image_info["filename"]
    )

    display(IPyImage(filename=str(image_path)))
    return image_path

def _upload_image(image_path):
    """
    Uploads the image to the Comfy UI server
    :param image_path: path to the image
    :return: response from the server
    """
    image_path = Path(image_path)
    with open(image_path, "rb") as f:
        response = requests.post(
            f"{COMFY_URL}/upload/image",
            files={"image": (image_path.name, f)},
            data={"type": "input", "overwrite": "false"},
            timeout=(5, 120),
        )
    response.raise_for_status()
    return response.json()

def generate_3d_object_from_image(image_path):
    """
    Generates 3d object from image
    :param image_path: path to image
    :return: path to generated 3d object
    """
    image_info = _upload_image(image_path)
    with (COMFY_WORKFLOW_DIR / "pixal3d_trellis2_image_to_model.json").open(encoding="utf-8") as f:
        workflow = json.load(f)
    # set the image path in 3d object generation workflow
    workflow["122"]["inputs"]["image"] = image_info["name"]
    print("Submitting image-to-3D job to ComfyUI…", flush=True)
    response = requests.post(
        f"{COMFY_URL}/prompt",
        json={"prompt": workflow},
        timeout=(5, 60),
    )
    # Download the generated 3D file after ComfyUI records completion.
    response.raise_for_status()
    prompt_id = response.json()["prompt_id"]
    print(f"3D job queued: {prompt_id}", flush=True)
    history_item = _wait_for_completion(prompt_id, timeout=1800)
    outputs = history_item.get("outputs", {})
    model_files = outputs.get("322", {}).get("3d", [])
    if not model_files:
        raise RuntimeError(
            "ComfyUI finished the 3D job but Save3DAdvanced node 322 returned no model. "
            f"Available output nodes: {list(outputs)}; status: {history_item.get('status', {})}"
        )
    model_info = model_files[0]
    model_path = _download_file(
        model_info,
        PROJECT_ROOT / "generated_models" / model_info["filename"]
    )
    print(f"Saved 3D model: {model_path}", flush=True)
    return model_path
