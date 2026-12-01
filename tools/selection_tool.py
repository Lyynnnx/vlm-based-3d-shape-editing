import trimesh
from langchain_core.tools import tool
import json
import math
import matplotlib.pyplot as plt
import numpy as np
import torch
import cv2
import os
from segment_anything import sam_model_registry, SamPredictor
import ollama
from PIL import Image
from IPython.display import display
from prompts import BOUNDING_BOX_GENERATOR_SYSTEM_PROMPT
import open3d as o3d

OLLAMA_HOST = "192.168.178.23"
debug = True

@tool
def selection_tool(input_model_uid, input_model_mesh_path, feature_to_detect, rendered_info):
    """
    Detect the feature and get a 3d mask of selected feature
    :param input_model_uid: uid of the model. Used as a name for the model
    :param input_model_mesh_path: mesh path of the input model
    :param feature_to_detect: feature that should be detected on the input model
    :param rendered_info: Multi-view tuple of (eye_pos and view_path)
    :return: set of valid 2d binary masks
    """
    valid_masks_set = []  # Stores tuples (mask, eye_pos)
    detected_count = 0
    not_found_count = 0
    error_count = 0

    mesh = trimesh.load_mesh(input_model_mesh_path)

    for eye_pos, view_path in rendered_info:
        view_path_str = str(view_path)

        # A failed inference must not stop the remaining camera views or objects.
        try:
            json_output = _generate_bounding_box_for_image(
                OLLAMA_HOST, view_path_str, feature_to_detect,
                temperature=0.1, model_name="qwen3-vl:8b"
            )
            data = json.loads(json_output)
            if not data.get("is_found") or data.get("bbox_2d") is None:
                not_found_count += 1
                print(f"[NOT FOUND] '{feature_to_detect}' on {view_path_str}")
                continue

            xmin, ymin, xmax, ymax = data["bbox_2d"]
            mask = _segment_image(view_path_str, xmin, ymin, xmax, ymax)
            _visualize_segmentation(
                image_path=view_path_str, mask=mask,
                x1=xmin, y1=ymin, x2=xmax, y2=ymax
            )
            valid_masks_set.append((mask, eye_pos))
            detected_count += 1
            print("Added (mask, eye_pos) pair to valid_masks_set")
        except (RuntimeError, ValueError, ollama.ResponseError) as exc:
            error_count += 1
            print(f"[ERROR] {view_path_str}: {type(exc).__name__}: {exc}")
            continue

    print(f"Detection summary for {input_model_uid}: detected={detected_count}, "
          f"not_found={not_found_count}, errors={error_count}")

    # 4. Проекция на 3D модель и отображение результата
    if (debug):
        if valid_masks_set:
            dense_mesh = mesh.subdivide()
            colored_mesh, mask_submesh = _project_masks_to_3d(dense_mesh, valid_masks_set)
            display(mask_submesh.show())

            # Проверка: сколько граней действительно окрасилось в зеленый цвет
            green_faces = (colored_mesh.visual.face_colors[:, 1] == 255).sum()
            print(f"UID: {input_model_uid} | Граней попало в маску: {green_faces}")

            # 3. Отображение

            display(colored_mesh.show())
        else:
            print(f"No valid masks generated for UID: {input_model_uid}")
    return valid_masks_set


### Helper functions

def _generate_bounding_box_for_image(
    ollama_host,
    image_path,
    user_prompt,
    model_name="qwen3-vl:8b",
    temperature=0.1,
):
    """Locate a part and return JSON with a pixel-space bounding box.

    A visible target returns {"is_found": true, "bbox_2d": [x1,y1,x2,y2]}.
    A genuinely absent target returns {"is_found": false, "bbox_2d": null}.
    Inference/format failures raise RuntimeError or ValueError, never 'not found'.
    """

    with Image.open(image_path) as image:
        width, height = image.size

    name = model_name.lower()
    is_qwen3 = "qwen3" in name
    is_qwen25 = "qwen2.5" in name
    if not (is_qwen3 or is_qwen25):
        raise ValueError(f"Unknown coordinate convention for {model_name!r}")

    system_prompt = BOUNDING_BOX_GENERATOR_SYSTEM_PROMPT
    if is_qwen25:
        system_prompt = system_prompt.replace(
            "Coordinates must be integers normalized to [0, 1000],",
            f"Coordinates must be absolute pixel integers for a {width}x{height} image,",
        )

    client = ollama.Client(host=ollama_host)
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": str(user_prompt), "images": [str(image_path)]},
    ]

    # Retrying a truncated generation is different from a legitimate 'not found'.
    #limits = (1024, 4096) if is_qwen3 else (1024, 2048)
    content = None
    last_reason = None
    # for attempt, limit in enumerate(limits, 1):
    kwargs = {
        "model": model_name,
        "messages": messages,
        "format": "json",
        "options": {"temperature": temperature},
    }
    if is_qwen3:
        kwargs["think"] = False
        response = client.chat(**kwargs)
        content = response["message"]["content"]
        last_reason = response.get("done_reason")

    try:
        result = json.loads(content)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON from {model_name} for {image_path}: {content[:400]!r}") from exc
    if not isinstance(result, dict) or type(result.get("is_found")) is not bool:
        raise ValueError(f"Invalid detection response: {result!r}")
    if result["is_found"] is False:
        return json.dumps({"is_found": False, "bbox_2d": None})

    bbox = result.get("bbox_2d")
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        raise ValueError(f"Invalid bbox_2d: {bbox!r}")
    if any(isinstance(v, bool) for v in bbox):
        raise ValueError(f"Boolean bbox coordinate: {bbox!r}")
    try:
        coords = [float(v) for v in bbox]
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Non-numeric bbox: {bbox!r}") from exc
    if not all(math.isfinite(v) for v in coords):
        raise ValueError(f"Non-finite bbox: {bbox!r}")
    if is_qwen3:
        if not all(0 <= v <= 1000 for v in coords):
            raise ValueError(f"Qwen3 coordinates outside [0,1000]: {bbox!r}")
        coords = [coords[0]*width/1000, coords[1]*height/1000,
                  coords[2]*width/1000, coords[3]*height/1000]
    x1, y1, x2, y2 = coords
    if x1 >= x2 or y1 >= y2:
        raise ValueError(f"Inverted bbox: {bbox!r}")
    x1, y1 = max(0, min(width-1, round(x1))), max(0, min(height-1, round(y1)))
    x2, y2 = max(0, min(width-1, round(x2))), max(0, min(height-1, round(y2)))
    if x1 >= x2 or y1 >= y2:
        raise ValueError(f"Collapsed bbox after conversion: {bbox!r}")
    return json.dumps({"is_found": True, "bbox_2d": [x1, y1, x2, y2]})

def _segment_image(image_path: str, x1, y1, x2, y2):
    """
    Generate a mask for specific object in the image inside the bounding box
    :param image_path: path to the image
    :param x1: upper left x coordinate
    :param y1: upper left y coordinate
    :param x2: lower right x coordinate
    :param y2: lower right y coordinate
    :return: boolean mask for specific object in the image
    """
    SAM_weights = _download_SAM_weights()
    model_type = "vit_h"
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # load SAM to RAM
    sam = sam_model_registry[model_type](checkpoint=SAM_weights)
    sam.to(device=device)
    predictor = SamPredictor(sam)

    # setup the current image
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    input_image = predictor.transform.apply_image(image)
    input_image_torch = torch.as_tensor(input_image, device=device, dtype=torch.float32)
    input_image_torch = input_image_torch.permute(2, 0, 1).contiguous()[None, :, :, :]
    predictor.set_torch_image(input_image_torch, image.shape[:2])

    # form the box
    input_box = np.array([x1, y1, x2, y2])

    # start segmentation for given image on the bounding box
    masks, scores, logits = predictor.predict(
        point_coords=None,
        point_labels=None,
        box=input_box,
        multimask_output=False # output one mask instead of many masks
    )

    # masks — numpy array of booleans (1, H, W)
    return masks[0]

def _visualize_segmentation(image_path: str, mask, x1, y1, x2, y2):
    """
    Visualize the segmentation mask on the image including bounding box
    :param image_path:
    :param mask:
    :param x1:
    :param y1:
    :param x2:
    :param y2:
    :return:
    """
    image = cv2.imread(image_path)
    print("Image size (H, W, C):", image.shape)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    plt.figure(figsize=(10, 10))
    plt.imshow(image)  # original image

    # apply the mask
    if mask is not None:
        overlay = np.zeros((*mask.shape, 4), dtype=np.float32)
        overlay[mask] = [1.0, 0.0, 0.0, 0.5]  # Color of the mask
        plt.imshow(overlay)

    # Show bounding box
    plt.gca().add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1,
                                      edgecolor='yellow', facecolor='none', linewidth=2))

    plt.title("Output of SAM including bounding box")
    plt.axis('off')
    plt.show()

def _download_SAM_weights() -> str:
    """
    Download SAM weights.
    :return: path to the SAM weights
    """

    # prepare the folder for weights
    weights_dir = "./weights"
    os.makedirs(weights_dir, exist_ok=True)
    weights_filename = "sam_vit_h_4b8939.pth"
    weights_path = os.path.join(weights_dir, weights_filename)

    # download the model weights
    url = "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth"
    if not os.path.exists(weights_path):
        # if weights are not installed yet
        torch.hub.download_url_to_file(url, weights_path)
        print("Download of SAM weight complete")
    else:
        print("./weights are already installed")

    return weights_path

def _project_masks_to_3d(mesh, masks_data, width=1008, height=1008, min_views=1, normal_thresh=0.3, frame_scale = 1.2):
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