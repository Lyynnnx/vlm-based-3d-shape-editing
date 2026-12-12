"""VLM-guided insertion of an existing 3D component into a base 3D model.

Public interface: insertion_tool(initial_model_path, object_to_add_path, directions,
                             placement_prompt, component_name=None).

The insertion workflow uses semantic viewpoint selection, multi-view grounding,
voxel initialization, and Qwen-VL selection over scale / rotation / translation.
Geometry is evaluated as vertex-colored meshes, while original GLB scene
materials are retained in the final export whenever possible.
"""

from __future__ import annotations

import json
import math
import os
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import ollama
import trimesh
import open3d as o3d
from PIL import Image, ImageDraw
from IPython.display import display
from langchain_core.tools import tool
from matplotlib import pyplot as plt
from sklearn.cluster import DBSCAN

from utils import _remove_platform_only, render_n_views

# Standalone defaults; the agent can override these for one tool call.
OLLAMA_HOST = "192.168.178.23"
MODEL_NAME = os.getenv("INSERTION_VLM_MODEL", "qwen4:latest")
FITTING_MODEL = os.getenv("INSERTION_FITTING_MODEL", MODEL_NAME)
SELECTION_MODE = "selection"
SEED = 42
N_BASE_VIEWS = 24
N_PART_VIEWS = 6
N_REFERENCE_VIEWS = 3
BASE_IMAGE_SIZE = 1008
FRAME_SCALE = 1.8
PART_FRAME_SCALE = 1.2
VIEW_THRESHOLD = 0.3
MAX_ANCHOR_VIEWS = 6
ANCHOR_MIN_SAMPLES = 3
ANCHOR_CLUSTER_RADIUS = 0.2
MARKER_RADIUS_RATIO = 0.015
ANCHOR_VISIBILITY_RADIUS = 30
REMOVE_BASE_PLATFORM = False
VOXEL_RESOLUTION = 64
VOXEL_PADDING = 0.3
VOXEL_THRESHOLD = 0.75
PENETRATION_RATIO = 0.08
N_FITTING_VIEWS = 3
FITTING_IMAGE_SIZE = 512
FITTING_FRAME_SCALE = FRAME_SCALE
N_SCALE_CANDIDATES = 3
N_SCALE_ITERATIONS = 3
INITIAL_SCALE_RADIUS = 0.4
N_ROTATION_ITERATIONS = 3
INITIAL_ANGLE_STEP = 45
N_TRANSLATION_ITERATIONS = 3
INITIAL_TRANSLATION_RATIO = 0.1
OUTPUT_ROOT = Path(os.getenv("INSERTION_OUTPUT_DIR", "insertion_runs"))
debug = True
SHOW_PREVIEWS = True
PREVIEW_SIZE = 480
DIAGNOSTIC_SIZE = 640
ORIENTATION_NUM_CTX = 32768
ORIENTATION_NUM_PREDICT = 1024
ORIENTATION_TEMPERATURE = 0.05
ATTACHMENT_NUM_CTX = 16384
ATTACHMENT_NUM_PREDICT = 1024
ATTACHMENT_TEMPERATURE = 0.1
BBOX_NUM_CTX = 16384
BBOX_TEMPERATURE = 0.1
TRANSFORM_NUM_CTX = 16384
TRANSFORM_NUM_PREDICT = 512
TRANSFORM_TEMPERATURE = 0.1
_FRONT_VIEW_CACHE = {}

def get_cached_front_view(mesh_path: str) -> int | None:
    """Return the front view chosen for this base mesh, including failed insertions."""
    return _FRONT_VIEW_CACHE.get(str(Path(mesh_path).expanduser().resolve()))

def _debug_print(*args, **kwargs):
    """Print diagnostics only when the module-level debug flag is enabled."""
    if debug:
        print(*args, **kwargs)

#TODO:
# 1) сделать так что когда происходить bounding box для anchor point, модель может говорить "не знаю",
# и эти view не учитываются
# 2) Пробовать делать так, чтобы модель лучше умела двигать обьекты. Мб больше view ей предлагать при движении


@tool
def insertion_tool(
        initial_model_path: str,
        object_to_add_path: str,
        directions: list[str],
        placement_prompt: str,
        component_name: str | None = None,
        front_view: int | None = None,
        return_metadata: bool = False,
        feedback: str | None = None,
        reference_model_path: str | None = None,
        removed_part_name: str | None = None,
        removed_part_bounds: list[list[float]] | None = None,
) -> str | dict:
    """
    Insert an existing component into a base 3D model using VLM-guided fitting.

    Args:
        initial_model_path: Path to the original/base OBJ, GLB or other Trimesh-supported model.
        object_to_add_path: Path to the existing component mesh to insert.
        directions: Object-relative directions, e.g. ["left", "down"].
        placement_prompt: Natural-language placement constraints (scale, rotation,
            attachment location, collision/occlusion, etc.).
        component_name: Short semantic description of the component (e.g. "car wheel");
            defaults to the filename stem if omitted.
        front_view: 1-based index of the base object's front among the 24 views;
            when omitted, it is selected once and cached for this mesh.
        return_metadata: Include the front view with the output path for the agent.
        feedback: Verifier feedback on a rejected attempt at this placement.
        reference_model_path: Original input mesh for matched reference views.
        removed_part_name: Name of the part being replaced.
        removed_part_bounds: World-space bounds of the deleted selection.

    Returns:
        Absolute path to the exported combined GLB scene.
    """
    initial_path = Path(initial_model_path).expanduser().resolve()
    component_path = Path(object_to_add_path).expanduser()
    directions = _normalize_directions(directions)
    if not placement_prompt or not placement_prompt.strip():
        raise ValueError("placement_prompt must not be empty")
    component_name = component_name or component_path.stem.replace("_", " ")
    base_scene = _load_scene(initial_path)
    component_scene = _load_scene(component_path)
    request = (f"Component: {component_name}\n"
               f"Attachment directions: {', '.join(directions)}\n"
               f"{placement_prompt.strip()}")
    if removed_part_name:
        request += (f"\nReplace the former {removed_part_name} at its original attachment site. "
                    "Use its position and direction as the reference for the replacement unless "
                    "the user specifies a change. Avoid floating above the attachment site.")
    if feedback and feedback.strip():
        request += ("\nVerifier feedback from the previous attempt at this insertion "
                    "(use it to correct the placement): " + feedback.strip())
    random.seed(SEED)
    np.random.seed(SEED)
    if SELECTION_MODE not in {"selection", "ranking"}:
        raise ValueError("SELECTION_MODE must be selection or ranking")
    if not (0 < VOXEL_THRESHOLD <= 1 and 0 < INITIAL_SCALE_RADIUS < 1):
        raise ValueError("Invalid voxel threshold or scale radius")
    if N_SCALE_CANDIDATES < 3 or N_SCALE_CANDIDATES % 2 == 0:
        raise ValueError("Use odd N_SCALE_CANDIDATES >= 3")
    if not (1 <= N_REFERENCE_VIEWS <= N_PART_VIEWS and 1 <= N_FITTING_VIEWS <= MAX_ANCHOR_VIEWS <= N_BASE_VIEWS):
        raise ValueError("Invalid view counts")
    if min(N_SCALE_ITERATIONS, N_ROTATION_ITERATIONS, N_TRANSLATION_ITERATIONS) < 1:
        raise ValueError("All search stages must run at least once")
    run_dir = OUTPUT_ROOT / f"{initial_path.stem}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    run_dir.mkdir(parents=True, exist_ok=False)
    config_snapshot = {
        "initial_model_path": str(initial_path),
        "object_to_add_path": str(component_path),
        "directions": directions,
        "placement_prompt": placement_prompt,
        "component_name": component_name,
        "debug": debug,
        "ollama_host": OLLAMA_HOST,
        "orientation_model": MODEL_NAME,
        "fitting_model": FITTING_MODEL,
        "front_view": front_view,
        "reference_model_path": reference_model_path,
        "removed_part_name": removed_part_name,
        "removed_part_bounds": removed_part_bounds,
        "feedback": feedback,
    }
    (run_dir / "config.json").write_text(json.dumps(config_snapshot, indent=2), encoding="utf-8")
    _debug_print(f"Run directory: {run_dir}")

    # 1. Prepare meshes and render reference views.
    _log_stage("1 / 8 | Prepare and render meshes")
    base_mesh_fit = _ensure_trimesh(base_scene)
    if REMOVE_BASE_PLATFORM:
        base_mesh_fit = _ensure_trimesh(_remove_platform_only(base_mesh_fit))
    new_object_mesh_fit = _ensure_trimesh(component_scene)
    base_o3d = _to_o3d_mesh(base_mesh_fit)
    part_o3d = _to_o3d_mesh(new_object_mesh_fit)
    base_bbox = base_o3d.get_axis_aligned_bounding_box()
    base_center = base_bbox.get_center()
    base_extent = float(base_bbox.get_max_extent())
    if base_extent <= 0 or new_object_mesh_fit.extents.max() <= 0:
        raise ValueError("Mesh has zero extent")

    rendered_info = render_n_views(
        base_o3d, n_views=N_BASE_VIEWS, output_dir=str(run_dir / "base_views"),
        width=BASE_IMAGE_SIZE, height=BASE_IMAGE_SIZE, frame_scale=FRAME_SCALE,
        is_objaverse_model=False
    )
    rendered_new_object_info = render_n_views(
        part_o3d, n_views=N_PART_VIEWS, output_dir=str(run_dir / "component_views"),
        width=BASE_IMAGE_SIZE, height=BASE_IMAGE_SIZE, frame_scale=PART_FRAME_SCALE,
        is_objaverse_model=False
    )
    views_grid_path = run_dir / "base_views_grid.png"
    reference_grid_path = views_grid_path
    reference_views = {}
    reference_scene = None
    if reference_model_path:
        reference_path = Path(reference_model_path).expanduser().resolve()
        if reference_path == initial_path and not REMOVE_BASE_PLATFORM:
            reference_scene = base_scene
            before = rendered_info
        else:
            reference_scene = _load_scene(reference_path)
            camera_views = _rendered_info_to_views(base_o3d, rendered_info)
            before = render_n_views(
                reference_scene, views=camera_views, output_dir=str(run_dir / "before_views"),
                width=BASE_IMAGE_SIZE, height=BASE_IMAGE_SIZE, frame_scale=FRAME_SCALE,
                is_objaverse_model=False, camera_frame=(base_center, base_extent),
            )
            reference_grid_path = run_dir / "before_views_grid.png"
            with _create_views_grid(before) as before_grid:
                before_grid.save(reference_grid_path)
        reference_views = {i: path for i, (_, path) in enumerate(before)}

    views_grid = _create_views_grid(rendered_info)
    views_grid.save(views_grid_path)
    part_grid = _create_views_grid(rendered_new_object_info, cols=min(6, N_PART_VIEWS))
    part_grid.save(run_dir / "component_views_grid.png")
    if debug and SHOW_PREVIEWS:
        display(views_grid, part_grid)
    views_grid.close()
    part_grid.close()
    del views_grid, part_grid

    # 2. Semantic front, object-centric axes, relevant cameras.
    _log_stage("2 / 8 | Semantic orientation and relevant views")
    if front_view is None:
        front_view = get_cached_front_view(str(initial_path))
    orientation = _estimate_object_orientation(
        base_mesh_fit, rendered_info,
        grid_path=str(reference_grid_path),
        ollama_host=OLLAMA_HOST, model_name=MODEL_NAME, front_view=front_view
    )
    front_view = orientation["front_view_idx"] + 1
    _FRONT_VIEW_CACHE[str(initial_path)] = front_view
    config_snapshot["front_view"] = front_view
    (run_dir / "config.json").write_text(json.dumps(config_snapshot, indent=2), encoding="utf-8")
    classified_views = _classify_views(rendered_info, orientation)
    selected_views = _select_relevant_views(classified_views, directions,
                                            threshold=VIEW_THRESHOLD, max_views=MAX_ANCHOR_VIEWS)
    _debug_print("Front view:", orientation["front_view_idx"] + 1)
    _debug_print("Relevant views:", [i + 1 for i in selected_views])
    if not selected_views:
        raise ValueError("No surface anchor found: no relevant camera views for attachment")

    # 3. Predict attachment points; select a real surface sample from the largest cluster.
    _log_stage("3 / 8 | Attachment point prediction")
    anchor_points, anchor_normals = [], []
    for i in selected_views:
        eye_pos, view_path = rendered_info[i]
        point_2d = _generate_attachment_point(
            ollama_host=OLLAMA_HOST, image_path=view_path,
            rendered_new_object_info=rendered_new_object_info,
            user_prompt=request, model_name=MODEL_NAME, before_image=reference_views.get(i),
        )
        if point_2d is None:
            _debug_print(f"View {i + 1}: VLM rejected")
            continue
        if debug and SHOW_PREVIEWS:
            fig, ax = plt.subplots(figsize=(4, 4))
            ax.imshow(Image.open(view_path))
            ax.scatter(*point_2d, c="red", s=60)
            ax.set_title(f"Attachment point view {i + 1}")
            ax.axis("off")
            plt.show()
            plt.close(fig)
        point_3d, normal = _pixel_to_3d(base_mesh_fit, point_2d, eye_pos,
                                        width=BASE_IMAGE_SIZE, height=BASE_IMAGE_SIZE,
                                        frame_scale=FRAME_SCALE)
        if point_3d is None:
            _debug_print(f"View {i + 1}: ray missed")
            continue
        anchor_points.append(point_3d)
        anchor_normals.append(normal)
        _debug_print(f"View {i + 1}: {point_3d}")
    anchor_points = np.asarray(anchor_points)
    anchor_normals = np.asarray(anchor_normals)
    if removed_part_bounds is not None and len(anchor_points):
        bounds = np.asarray(removed_part_bounds, dtype=float)
        if bounds.shape != (2, 3) or not np.isfinite(bounds).all() or np.any(bounds[0] > bounds[1]):
            raise ValueError("Invalid bounds for the removed part")
        margin = base_extent * 0.06
        nearby = np.all((anchor_points >= bounds[0] - margin)
                        & (anchor_points <= bounds[1] + margin), axis=1)
        if not nearby.any():
            raise ValueError("No surface anchor found: all predictions missed the removed part's region")
        _debug_print(f"Anchors near removed part: {nearby.sum()}/{len(nearby)}")
        anchor_points, anchor_normals = anchor_points[nearby], anchor_normals[nearby]
    anchor_point, anchor_normal = _select_anchor_cluster(
        anchor_points, anchor_normals, base_extent, ANCHOR_CLUSTER_RADIUS, ANCHOR_MIN_SAMPLES
    )
    if np.linalg.norm(anchor_normal) < 1e-8:
        raise ValueError("Invalid anchor normal")
    _debug_print("Anchor:", anchor_point, "Normal:", anchor_normal)
    # Choose a diagnostic camera looking toward the selected surface point.
    # This does not change the grounding or fitting camera sets.
    diagnostic_idx = max(range(len(rendered_info)), key=lambda i: float(np.dot(
        _normalize(np.asarray(rendered_info[i][0]) - anchor_point), _normalize(anchor_normal))))
    diagnostic_eye = np.asarray(rendered_info[diagnostic_idx][0])
    diagnostic_up = _auto_camera_up(base_center, diagnostic_eye)
    if debug:
        anchor_preview = _render_grounding_diagnostic(
            base_mesh_fit, anchor_point, diagnostic_eye, diagnostic_up,
            run_dir / "final_anchor.png", image_size=DIAGNOSTIC_SIZE,
            frame_scale=FRAME_SCALE, marker_radius_ratio=MARKER_RADIUS_RATIO,
            anchor_normal=anchor_normal
        )
        _debug_print("Final 3D anchor")
        if SHOW_PREVIEWS:
            _show_image(anchor_preview, PREVIEW_SIZE)

    # 4. Anchor-marked views and relative bounding boxes (absolute image coordinates).
    _log_stage("4 / 8 | Bounding box prediction")
    anchor_rendered_info = _rerender_scene_with_anchor(
        mesh=base_mesh_fit, anchor_point=anchor_point, anchor_normal=anchor_normal,
        rendered_info=rendered_info,
        output_dir=str(run_dir / "anchor_views"), width=BASE_IMAGE_SIZE, height=BASE_IMAGE_SIZE,
        frame_scale=FRAME_SCALE, marker_radius_ratio=MARKER_RADIUS_RATIO,
        camera_frame=(base_center, base_extent) if reference_views else None,
    )
    # Anchor rendering uses combined base + marker bounds; match them for projection.
    marker = _create_anchor_marker(base_extent, anchor_point, anchor_normal, MARKER_RADIUS_RATIO)
    render_bbox = (base_o3d + marker).get_axis_aligned_bounding_box()
    render_center, render_extent = ((base_center, base_extent) if reference_views
                                    else (render_bbox.get_center(), render_bbox.get_max_extent()))
    inserted_object_image_paths = [path for _, path in rendered_new_object_info[:N_REFERENCE_VIEWS]]
    relative_bbox_results = []
    for i, (eye_pos, view_path) in enumerate(anchor_rendered_info):
        camera_up = _auto_camera_up(base_center, eye_pos)
        anchor_2d = _project_points_to_image(
            np.array([anchor_point]), eye_pos, render_center, render_extent,
            width=BASE_IMAGE_SIZE, height=BASE_IMAGE_SIZE, frame_scale=FRAME_SCALE, up=camera_up
        )[0]
        if not _is_anchor_visible(view_path, anchor_2d, radius=ANCHOR_VISIBILITY_RADIUS):
            _debug_print(f"View {i + 1:03d}: anchor not visible")
            continue
        result = _generate_relative_insertion_bbox(
            ollama_host=OLLAMA_HOST, image_path=view_path, reference_images=inserted_object_image_paths,
            anchor_2d=anchor_2d, user_prompt=request, model_name=MODEL_NAME,
            before_image=reference_views.get(i),
        )
        result.update(view_idx=i, eye_pos=eye_pos, image_path=view_path, up=camera_up, anchor_2d=anchor_2d)
        relative_bbox_results.append(result)
        _debug_print(f"View {i + 1:03d}: {result['bbox_2d']}")
        if debug and SHOW_PREVIEWS:
            _visualize_bbox_result(view_path, result)
    _debug_print("Valid bounding boxes:", sum(r["is_found"] for r in relative_bbox_results))

    # 5. Multi-view voxel voting and initial candidate transformation.
    _log_stage("5 / 8 | Voxel voting and initialization")
    voxel_points, voxel_size = _create_voxel_grid(base_mesh_fit, resolution=VOXEL_RESOLUTION, padding=VOXEL_PADDING)
    relative_voxel_scores = _vote_for_voxels(
        voxel_points, relative_bbox_results, render_center, render_extent,
        width=BASE_IMAGE_SIZE, height=BASE_IMAGE_SIZE, frame_scale=FRAME_SCALE
    )
    selected_voxels = voxel_points[relative_voxel_scores >= VOXEL_THRESHOLD]
    if len(selected_voxels) == 0:
        raise ValueError("No voxels satisfy the voting threshold")
    _debug_print(f"Selected voxels: {len(selected_voxels)} / {len(voxel_points)}")
    np.savez_compressed(run_dir / "grounding.npz", anchor_point=anchor_point, anchor_normal=anchor_normal,
                        selected_voxels=selected_voxels, voxel_size=voxel_size)
    if debug:
        voxel_preview = _render_grounding_diagnostic(
            base_mesh_fit, anchor_point, diagnostic_eye, diagnostic_up,
            run_dir / "selected_voxels.png", voxel_points=selected_voxels,
            image_size=DIAGNOSTIC_SIZE, frame_scale=FRAME_SCALE,
            marker_radius_ratio=MARKER_RADIUS_RATIO, anchor_normal=anchor_normal
        )
        _debug_print("Selected voxel centers")
        if SHOW_PREVIEWS:
            _show_image(voxel_preview, PREVIEW_SIZE)
    fitting_views = _select_fitting_views(
        relative_bbox_results, selected_views, rendered_info, base_center, orientation["front"],
        n_views=N_FITTING_VIEWS
    )
    if not fitting_views:
        raise ValueError("No valid fitting views: no relevant view has a usable insertion bounding box")
    _debug_print(f"Fitting primary view: {fitting_views[0]['view_idx'] + 1}; "
                 f"side azimuths (degrees): {[v['azimuth_deg'] for v in fitting_views[1:]]}")
    init_scale, base_rotation, base_translation, attachment_axis_local = _initialize_scale_transform(
        base_mesh_fit, new_object_mesh_fit, selected_voxels, anchor_point, anchor_normal,
        penetration_ratio=PENETRATION_RATIO
    )
    _debug_print("Initial scale:", init_scale)

    # Render before/candidate pairs using the fitting cameras and projection.
    comparison_before_views, comparison_indices = [], []
    if reference_scene is not None:
        comparison_indices = list(range(1, len(fitting_views)))[:2] or [0]
        comparison_cameras = {
            f"view_{index + 1:02d}": (fitting_views[index]["eye_pos"], fitting_views[index]["up"])
            for index in comparison_indices
        }
        comparison_before_views = [path for _, path in render_n_views(
            reference_scene, views=comparison_cameras, output_dir=str(run_dir / "before_fitting_views"),
            width=FITTING_IMAGE_SIZE, height=FITTING_IMAGE_SIZE, frame_scale=FITTING_FRAME_SCALE,
            is_objaverse_model=False, camera_frame=(base_center, base_extent),
        )]
    comparison_images = list(zip(comparison_indices, comparison_before_views))

    # Shared fitting settings: all stages see the same cameras and image layout.
    search_options = dict(ollama_host=OLLAMA_HOST, model_name=FITTING_MODEL, mode=SELECTION_MODE,
                          image_size=FITTING_IMAGE_SIZE, frame_scale=FITTING_FRAME_SCALE,
                          show_intermediate=debug and SHOW_PREVIEWS, preview_size=PREVIEW_SIZE,
                          save_candidate_grids=debug, before_views=comparison_images)

    # 6. Scale: update size AND pivot-compensated translation.
    _log_stage("6 / 8 | Scale search")
    scale_history = _run_scale_search(
        base_mesh=base_mesh_fit, new_object_mesh=new_object_mesh_fit, fitting_views=fitting_views,
        base_rotation=base_rotation, base_translation=base_translation, init_scale=init_scale,
        anchor_point=anchor_point, user_prompt=request, output_root=str(run_dir / "scale_search"),
        n_iterations=N_SCALE_ITERATIONS, n_candidates=N_SCALE_CANDIDATES,
        initial_radius=INITIAL_SCALE_RADIUS, **search_options
    )
    best_scale_candidate = scale_history[-1]["selected_candidate"]
    best_scale = best_scale_candidate["scale"]
    best_scale_rotation = best_scale_candidate["rotation"].copy()
    best_scale_translation = best_scale_candidate["translation"].copy()

    # 7. Rotation: start from the complete selected scale transformation.
    _log_stage("7 / 8 | Rotation search")
    rotation_history = _run_rotation_search(
        base_mesh=base_mesh_fit, new_object_mesh=new_object_mesh_fit, fitting_views=fitting_views,
        anchor_point=anchor_point, best_scale=best_scale, base_rotation=best_scale_rotation,
        base_translation=best_scale_translation, user_prompt=request,
        output_root=str(run_dir / "rotation_search"), n_iterations=N_ROTATION_ITERATIONS,
        initial_angle_step=INITIAL_ANGLE_STEP, **search_options
    )
    best_rotation_candidate = rotation_history[-1]["selected_candidate"]
    best_rotation = best_rotation_candidate["rotation"].copy()
    best_rotation_translation = best_rotation_candidate["translation"].copy()

    # 8. Translation: keep the selected scale and rotation unchanged.
    _log_stage("8 / 8 | Translation search and export")
    translation_history = _run_translation_search(
        base_mesh=base_mesh_fit, new_object_mesh=new_object_mesh_fit, fitting_views=fitting_views,
        anchor_point=anchor_point, anchor_normal=anchor_normal, best_scale=best_scale,
        base_rotation=best_rotation, base_translation=best_rotation_translation,
        object_front=orientation["front"], user_prompt=request,
        output_root=str(run_dir / "translation_search"), n_iterations=N_TRANSLATION_ITERATIONS,
        initial_step=base_extent * INITIAL_TRANSLATION_RATIO, **search_options
    )
    best_translation_candidate = translation_history[-1]["selected_candidate"]
    best_translation = best_translation_candidate["translation"].copy()

    # Apply the final transform once to the ORIGINAL inserted mesh.
    final_scale = best_scale
    final_rotation = best_rotation.copy()
    final_translation = best_translation.copy()
    final_inserted_mesh = _transform_object_mesh(new_object_mesh_fit, final_scale, final_rotation, final_translation)
    assert np.isclose(final_scale, best_translation_candidate["scale"])
    assert np.allclose(final_rotation, best_translation_candidate["rotation"])
    expected_vertices = (new_object_mesh_fit.vertices @ best_translation_candidate["rotation"].T
                         * best_translation_candidate["scale"] + best_translation_candidate["translation"])
    assert np.allclose(final_inserted_mesh.vertices, expected_vertices), "Final transform differs from VLM selection"
    del expected_vertices
    final_transform = np.eye(4)
    final_transform[:3, :3] = final_scale * final_rotation
    final_transform[:3, 3] = final_translation
    final_scene = _assemble_scene(base_scene, component_scene, final_transform,
                                  base_fallback=base_mesh_fit if REMOVE_BASE_PLATFORM else None)

    # Keep decisions and exact transforms for later model comparisons.
    for name, history in [("scale", scale_history), ("rotation", rotation_history),
                          ("translation", translation_history)]:
        records = []
        for step in history:
            record = {key: value for key, value in step.items() if key not in {"candidate_infos", "selected_candidate"}}
            record["candidates"] = [
                {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in candidate.items() if k != "mesh"}
                for candidate in step["candidate_infos"]
            ]
            record["selected_candidate"] = {
                k: (v.tolist() if isinstance(v, np.ndarray) else v)
                for k, v in step["selected_candidate"].items() if k != "mesh"
            }
            records.append(record)
        (run_dir / f"{name}_history.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    (run_dir / "final_transform.json").write_text(json.dumps({
        "scale": float(final_scale), "rotation": final_rotation.tolist(),
        "translation": final_translation.tolist(), "matrix": final_transform.tolist()
    }, indent=2), encoding="utf-8")
    final_scene.export(str(run_dir / "final_edited_object.glb"))
    final_view_paths = _render_scene_views_with_object(
        base_mesh_fit, final_inserted_mesh, fitting_views, str(run_dir / "final_views"),
        image_size=FITTING_IMAGE_SIZE, frame_scale=FITTING_FRAME_SCALE
    )
    _build_candidate_collage(final_view_paths, str(run_dir / "final_collage.png"))
    if debug and SHOW_PREVIEWS:
        _show_image(final_view_paths[0], PREVIEW_SIZE)
    _debug_print("\nDone. Final scale:", final_scale)
    _debug_print("Final rotation:\n", final_rotation)
    _debug_print("Final translation:", final_translation)
    _debug_print("Results:", run_dir.resolve())

    result_path = str((run_dir / "final_edited_object.glb").resolve())
    if not return_metadata:
        return result_path
    return {"mesh_path": result_path, "front_view": front_view,
            "insertion_metadata": {"component_name": component_name, "directions": directions,
                                   "comparison_before_views": comparison_before_views,
                                   "comparison_after_views": [final_view_paths[i]
                                                              for i in comparison_indices],
                                   "base_center": base_center.tolist(),
                                   "left_axis": orientation["left"].tolist(),
                                   "front_axis": orientation["front"].tolist(),
                                   "up_axis": orientation["up"].tolist(),
                                   "anchor_point": anchor_point.tolist(),
                                   "scale": float(final_scale),
                                   "rotation": final_rotation.tolist(),
                                   "translation": final_translation.tolist()}}

def _normalize_directions(directions: list[str] | str) -> list[str]:
    """Accept e.g. ['left', 'down'] or 'left, down'; preserve the order."""
    if isinstance(directions, str):
        directions = [part.strip().lower() for part in directions.split(",") if part.strip()]
    elif isinstance(directions, (list, tuple)):
        directions = [str(part).strip().lower() for part in directions]
    else:
        raise ValueError("directions must be a direction string or a list of strings")
    allowed = {"front", "back", "left", "right", "up", "down"}
    if not directions or any(part not in allowed for part in directions):
        raise ValueError(f"directions must contain one or more of {sorted(allowed)}")
    return list(dict.fromkeys(directions))


def _load_scene(path: Path) -> trimesh.Scene:
    if not path.is_file():
        raise FileNotFoundError(f"3D model not found: {path}")
    scene = trimesh.load(str(path), force="scene", process=False)
    if not any(isinstance(g, trimesh.Trimesh) and len(g.faces) for g in scene.geometry.values()):
        raise ValueError(f"No usable triangle mesh in: {path}")
    return scene


def _assemble_scene(original_scene: trimesh.Scene, new_scene: trimesh.Scene,
                    transform: np.ndarray, base_fallback=None) -> trimesh.Scene:
    """Preserve original material/UV data instead of exporting a color-baked fit mesh."""
    result = trimesh.Scene()
    for mesh in ([base_fallback] if base_fallback is not None else original_scene.dump()):
        if isinstance(mesh, trimesh.Trimesh) and len(mesh.faces):
            result.add_geometry(mesh.copy())
    for mesh in new_scene.dump():
        if isinstance(mesh, trimesh.Trimesh) and len(mesh.faces):
            copied = mesh.copy()
            copied.apply_transform(transform)
            result.add_geometry(copied)
    return result







FRONT_VIEW_SELECTION_SYSTEM_PROMPT = """
You are a visual reasoning model for 3D object editing.

The input image contains numbered views of the
same 3D object from different camera positions.

Identify the view that most directly shows
the object's intrinsic front side.

The object may have an arbitrary 3D orientation.
Do not assume that it is standing upright.

Compare all views and identify characteristic
features that indicate the object's front.

Return a JSON object with the following fields:
- reasoning: a brief explanation of your selection.
- front_view: the integer ID of the selected view.
"""

ATTACHMENT_POINT_SYSTEM_PROMPT = """
You are a visual reasoning model for 3D object editing.

Image 1 shows the current base object.
The following images show the component to attach. An optional final BEFORE image
is explicitly identified in the user message and shows the base object before editing.

Imagine the component attached to the original object
according to the user's instructions.

Predict the single point on the original object's
surface where the new component should connect.

The point represents the center of the contact area
between the two objects.

Return coordinates relative to Image 1 only.
Use integer coordinates normalized to [0, 1000].

Return a JSON object with the following fields:
- is_found: boolean
- point_2d: [x, y] or null if not found
"""

RELATIVE_INSERTION_BBOX_SYSTEM_PROMPT = """
You are a spatial reasoning model for 3D object insertion.

Image 1 shows the current base object with an attachment marker.
The following images show the standalone component. An optional final BEFORE image
is explicitly identified in the user message and shows the base object before editing.

Imagine the component physically attached at the given anchor.

The standalone component images illustrate its shape
and appearance, NOT its intended scale.
The component was rendered independently.
Do not transfer its apparent size from the standalone component images.

Consider:
- The geometry and proportions of the inserted component.
- Its natural size relative to the original object.
- Its orientation after attachment.
- The current camera viewing angle.
- The user request.

Predict the tightest bounding box of the entire imagined
component, including its occluded portions.

The bounding box must contain the attachment anchor,
but the anchor is not necessarily its center.

Do not assume a square bounding box.
Account for the current viewing angle.
Do not surround the original object.

Return absolute image coordinates as integers
normalized to [0, 1000].

Return only JSON:
{
    "xmin": integer,
    "ymin": integer,
    "xmax": integer,
    "ymax": integer
}
"""

TRANSFORMATION_PROMPTS = {
    "scale": """
You are evaluating different scales of a component
inserted into a 3D object.

Each candidate image contains different camera views
of the same candidate.

Candidate numbering follows the input image order.

Compare the same camera viewpoints across candidates.

Evaluate:
- The size of the inserted component relative to the base object.
- Natural proportions.
- Consistency with the user request.

Do not prefer larger or more visually prominent components.
Do not judge image quality.
Focus on the relative size of the inserted component. If a BEFORE view shows the
replaced part, use its proportions as the scale reference.
Feedback about a gap, tilt, or offset is addressed in later stages. Do not select a
different scale merely to hide those defects.
""",
    "rotation": """
You are evaluating different orientations of a component
inserted into a 3D object.

Each candidate image contains different camera viewpoints.

Compare the same camera viewpoints across candidates.

Evaluate:
- The orientation of the inserted component
  relative to the base object.
- Natural alignment.
- Consistency with the user request.

Do not prefer larger or more visually prominent components.
Do not judge image quality.
Focus on the relative orientation of the inserted component. If replacing a part,
compare its direction with the BEFORE view. Use feedback about tilt or facing to
judge the rotation. Any position adjustment is handled in the translation stage.
""",
    "translation": """
You are a visual evaluator of 3D object placement.

Each candidate image contains multiple views of that candidate.
Each candidate shows the same inserted object attached to the same base object.

Scale, orientation and object identity are fixed.
Only the position of the inserted object differs.

Your task is to choose which candidate has the best placement.

Evaluation criteria:
- the inserted object should be attached at the intended anchor area
- it should look naturally connected to the base object
- it should not float too far away
- it should not intersect the base object too deeply
- the inserted component must remain visible as a distinct replacement
  rather than being hidden inside the body
- it should not be obviously misplaced
- prefer candidates whose placement is physically plausible

Do not prefer a candidate only because the inserted object is larger
or more visible.
""",
}

# Internal geometry, grounding, rendering and fitting helpers.

def _ensure_trimesh(mesh_like):
    if isinstance(mesh_like, trimesh.Scene):
        meshes = []

        for geometry in mesh_like.dump():
            if not isinstance(geometry, trimesh.Trimesh):
                continue

            geometry = geometry.copy()

            # Convert textures BEFORE concatenation
            if geometry.visual.kind == "texture":
                geometry.visual = geometry.visual.to_color()

            colors = geometry.visual.vertex_colors.copy()

            geometry.visual = trimesh.visual.ColorVisuals(
                mesh=geometry,
                vertex_colors=colors
            )

            meshes.append(geometry)

        if not meshes:
            raise ValueError("Scene contains no valid meshes")

        return trimesh.util.concatenate(meshes)

    if isinstance(mesh_like, trimesh.Trimesh):
        return mesh_like.copy()

    raise TypeError(f"Unsupported mesh type: {type(mesh_like)}")


def _normalize(v, eps=1e-8):
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    if n < eps:
        return v
    return v / n






def _rotation_matrix_from_vectors(a, b):
    """
    Rotation matrix that rotates vector a onto vector b.
    """
    a = _normalize(a)
    b = _normalize(b)

    cross = np.cross(a, b)
    dot = np.clip(np.dot(a, b), -1.0, 1.0)

    if np.linalg.norm(cross) < 1e-8:
        if dot > 0:
            return np.eye(3)
        # 180-degree rotation around any orthogonal axis
        ortho = np.array([1.0, 0.0, 0.0])
        if abs(a[0]) > 0.9:
            ortho = np.array([0.0, 1.0, 0.0])
        axis = _normalize(np.cross(a, ortho))
        return trimesh.transformations.rotation_matrix(np.pi, axis)[:3, :3]

    s = np.linalg.norm(cross)
    kmat = np.array([
        [0, -cross[2], cross[1]],
        [cross[2], 0, -cross[0]],
        [-cross[1], cross[0], 0]
    ])

    R = np.eye(3) + kmat + kmat @ kmat * ((1 - dot) / (s ** 2))
    return R


def _mesh_extents_in_frame(mesh, R):
    """
    Extents of vertices after rotation R.
    """
    verts = mesh.vertices @ R.T
    return verts.max(axis=0) - verts.min(axis=0)


def _to_o3d_mesh(mesh_like, is_objaverse_model=False):
    """Convert without applying platform removal twice; mirror project's color conversion."""
    if isinstance(mesh_like, o3d.geometry.TriangleMesh):
        return mesh_like
    tmesh = _ensure_trimesh(mesh_like)
    if is_objaverse_model:
        tmesh = _ensure_trimesh(_remove_platform_only(tmesh))
    result = o3d.geometry.TriangleMesh()
    result.vertices = o3d.utility.Vector3dVector(np.asarray(tmesh.vertices))
    result.triangles = o3d.utility.Vector3iVector(np.asarray(tmesh.faces))
    visual = tmesh.visual.to_color() if hasattr(tmesh.visual, "to_color") else tmesh.visual
    colors = getattr(visual, "vertex_colors", None)
    if colors is not None and len(colors) == len(tmesh.vertices):
        result.vertex_colors = o3d.utility.Vector3dVector(np.asarray(colors)[:, :3] / 255.0)
    result.compute_vertex_normals()
    return result


def _show_image(path, max_size=480, handle=None, live=False):
    """Small notebook-only preview; never modify a VLM input file."""
    with Image.open(path) as image:
        preview = image.convert("RGB")
        preview.thumbnail((max_size, max_size))
        if handle is not None:
            handle.update(preview)
            return handle
        return display(preview, display_id=True) if live else display(preview)


def _create_anchor_marker(extent, anchor_point, anchor_normal, radius_ratio):
    """Draw a small marker embedded in the surface, centered near the true ray hit."""
    radius = extent * radius_ratio
    marker = o3d.geometry.TriangleMesh.create_sphere(radius=radius)
    marker.translate(np.asarray(anchor_point) - _normalize(anchor_normal) * radius * 0.6)
    marker.compute_vertex_normals()
    marker.paint_uniform_color([1.0, 0.0, 0.0])
    return marker


def _render_grounding_diagnostic(base_mesh, anchor_point, eye, up, output_path,
                                 anchor_normal,
                                 voxel_points=None, image_size=640,
                                 frame_scale=1.8, marker_radius_ratio=0.015):
    """Static 3D render: red final anchor, optional cyan selected voxel centers."""
    base = _to_o3d_mesh(base_mesh)
    bbox = base.get_axis_aligned_bounding_box()
    center, extent = bbox.get_center(), float(bbox.get_max_extent())
    half = extent * frame_scale / 2
    marker = _create_anchor_marker(extent, anchor_point, anchor_normal,
                                   marker_radius_ratio)
    renderer = o3d.visualization.rendering.OffscreenRenderer(image_size, image_size)
    try:
        material = o3d.visualization.rendering.MaterialRecord()
        material.shader = "defaultLit"
        renderer.scene.add_geometry("base", base, material)
        marker_material = o3d.visualization.rendering.MaterialRecord()
        marker_material.shader = "defaultUnlit"
        renderer.scene.add_geometry("anchor", marker, marker_material)
        if voxel_points is not None and len(voxel_points):
            cloud = o3d.geometry.PointCloud()
            cloud.points = o3d.utility.Vector3dVector(np.asarray(voxel_points))
            cloud.paint_uniform_color([0.0, 0.85, 1.0])
            cloud_material = o3d.visualization.rendering.MaterialRecord()
            cloud_material.shader = "defaultUnlit"
            cloud_material.point_size = 4.0
            renderer.scene.add_geometry("voxels", cloud, cloud_material)
        renderer.scene.set_background(np.array([0.2, 0.2, 0.2, 1.0]))
        renderer.scene.camera.look_at(center, np.asarray(eye), np.asarray(up))
        renderer.scene.camera.set_projection(
            o3d.visualization.rendering.Camera.Projection.Ortho,
            -half, half, -half, half, 0.1, extent * 10.0
        )
        img = renderer.render_to_image()
        if not o3d.io.write_image(str(output_path), img):
            raise IOError(f"Could not save {output_path}")
    finally:
        renderer.scene.clear_geometry()
        del renderer
    return str(output_path)


def _log_stage(name):
    _debug_print(f"\n{'=' * 72}\n{name}\n{'=' * 72}")


def _select_anchor_cluster(
        anchor_points,
        anchor_normals,
        extent,
        radius_ratio,
        min_samples
):
    anchor_points = np.asarray(anchor_points)
    anchor_normals = np.asarray(anchor_normals)

    n_points = len(anchor_points)

    if n_points == 0:
        raise ValueError("No surface anchor found: every relevant view was rejected or its ray missed")

    # Try clustering with progressively relaxed requirements.
    for current_min_samples in range(
            min(min_samples, n_points), 1, -1
    ):
        labels = DBSCAN(
            eps=extent * radius_ratio,
            min_samples=current_min_samples
        ).fit_predict(anchor_points)

        valid_labels = labels[labels != -1]

        if len(valid_labels) == 0:
            continue

        best_label = np.bincount(valid_labels).argmax()

        indices = np.where(labels == best_label)[0]

        cluster_points = anchor_points[indices]
        center = cluster_points.mean(axis=0)

        best_idx = indices[
            np.argmin(
                np.linalg.norm(cluster_points - center, axis=1)
            )
        ]

        _debug_print(
            f"Anchor clustering: {len(indices)}/{n_points} points, "
            f"min_samples={current_min_samples}"
        )

        return anchor_points[best_idx], anchor_normals[best_idx]

    # Isolated points still define singleton clusters. Choose the most central
    # valid point so distant predictions never make clustering fail.
    distances = np.linalg.norm(
        anchor_points[:, None, :] - anchor_points[None, :, :],
        axis=-1
    )

    best_idx = np.argmin(distances.sum(axis=1))

    _debug_print(f"Anchor clustering: 1/{n_points} points (singleton cluster, medoid fallback)")

    return anchor_points[best_idx], anchor_normals[best_idx]


def _create_views_grid(rendered_info, cols=6, size=320):
    """
    Create a numbered grid of rendered views. So that model has access to all views at the same time
    """

    rows = math.ceil(len(rendered_info) / cols)

    grid = Image.new(
        "RGB",
        (cols * size, rows * (size + 30)),
        (35, 35, 35)
    )

    draw = ImageDraw.Draw(grid)

    for i, (_, path) in enumerate(rendered_info):
        image = Image.open(path).convert("RGB")
        image = image.resize((size, size))

        x = (i % cols) * size
        y = (i // cols) * (size + 30)

        grid.paste(image, (x, y + 30))
        draw.text(
            (x + 10, y + 8),
            f"View {i + 1:03d}",
            fill="white"
        )

    return grid


def _estimate_object_orientation(
        mesh,
        rendered_info,
        grid_path,
        ollama_host,
        model_name="qwen3-vl:8b-instruct",
        front_view=None,
):
    """Estimate object-centric coordinate axes."""
    if front_view is None:
        client = ollama.Client(host=ollama_host)
        messages = [{"role": "system", "content": FRONT_VIEW_SELECTION_SYSTEM_PROMPT},
                    {"role": "user", "content": "Identify the most frontal view.",
                     "images": [str(grid_path)]}]
        for attempt in range(2):
            response = client.chat(
                model=model_name, messages=messages, format="json", think=False,
                options={"temperature": ORIENTATION_TEMPERATURE, "num_ctx": ORIENTATION_NUM_CTX,
                         "num_predict": ORIENTATION_NUM_PREDICT},
            )
            content = response["message"]["content"]
            if not content or not content.strip():
                _debug_print(f"Orientation VLM returned empty content (attempt {attempt + 1}); "
                             f"done_reason={getattr(response, 'done_reason', None)}")
                continue
            try:
                result = json.loads(content)
            except json.JSONDecodeError:
                _debug_print(f"Orientation VLM returned invalid JSON: {content[:500]!r}")
                continue
            if isinstance(result, dict) and type(result.get("front_view")) is int:
                front_view = result["front_view"]
                _debug_print("Orientation VLM response:", result)
                break
            _debug_print("Orientation VLM returned an invalid front view:", result)
        if front_view is None:
            raise ValueError("Could not determine front view: orientation VLM returned no valid JSON")
    else:
        _debug_print(f"Using cached front view: {front_view}")

    if type(front_view) is not int:
        raise ValueError(f"Invalid front view index: {front_view!r}")
    front_idx = front_view - 1

    if not 0 <= front_idx < len(rendered_info):
        raise ValueError("Invalid front view index")

    # Use the same mesh center as the renderer
    mesh_o3d = _to_o3d_mesh(mesh)
    center = mesh_o3d.get_axis_aligned_bounding_box().get_center()

    eye_pos, _ = rendered_info[front_idx]

    # Assume Y-up orientation
    up = np.array([0., 1., 0.])

    # Project front direction onto the horizontal plane
    front = np.asarray(eye_pos) - center
    front -= np.dot(front, up) * up

    if np.linalg.norm(front) < 1e-8:
        raise ValueError("Invalid frontal camera direction")

    front /= np.linalg.norm(front)

    # Compute anatomical directions
    left = np.cross(up, front)
    left /= np.linalg.norm(left)

    return {
        "center": center,
        "front_view_idx": front_idx,
        "front": front,
        "back": -front,
        "left": left,
        "right": -left,
        "up": up,
        "down": -up
    }


def _classify_views(rendered_info, orientation, threshold=0.35):
    """
    Classify camera views using object-centric axes. No VLM is used
    Example output:
    {
    "index": 8,
    "eye_pos": array([1.8, 0.9, 1.2]),
    "path": "rendered_views/view_009.png",
    "labels": ["front", "left", "up"],
    "scores": {
        "front": 0.51,
        "back": -0.51,
        "left": 0.77,
        "right": -0.77,
        "up": 0.38,
        "down": -0.38
    }
}
    """

    directions = [
        "front", "back",
        "left", "right",
        "up", "down"
    ]

    center = orientation["center"]
    classified_views = []

    for i, (eye_pos, path) in enumerate(rendered_info):
        camera_dir = np.asarray(eye_pos) - center
        camera_dir /= np.linalg.norm(camera_dir)
        # scores of each direction are decided by dot product with orientation vector
        scores = {
            name: float(np.dot(camera_dir, orientation[name]))
            for name in directions
        }

        labels = [
            name for name in directions
            if scores[name] >= threshold
        ]

        classified_views.append({
            "index": i,
            "eye_pos": eye_pos,
            "path": path,
            "labels": labels,
            "scores": scores
        })

    return classified_views


def _select_relevant_views(
        classified_views,
        directions,
        threshold=0.35,
        max_views=6
):
    """
    Select and rank views matching all requested directions.
    Selection is based on scores for each direction and not labels
    """

    relevant_views = []

    for view in classified_views:
        scores = [
            view["scores"][direction]
            for direction in directions
        ]

        # Check all spatial constraints
        if all(score >= threshold for score in scores):
            relevance = np.mean(scores)

            relevant_views.append(
                (view["index"], relevance)
            )

    # Sort views by relevance
    relevant_views.sort(
        key=lambda item: item[1],
        reverse=True
    )

    return [
        index for index, score
        in relevant_views[:max_views]
    ]


def _generate_attachment_point(
        ollama_host,
        image_path,
        user_prompt,
        rendered_new_object_info,
        model_name="qwen3-vl:8b-instruct",
        before_image=None,
):
    """Predict a surface attachment point."""
    reference_images = [element[1] for element in rendered_new_object_info[:N_REFERENCE_VIEWS]]
    with Image.open(image_path) as image:
        width, height = image.size

    images = [str(image_path), *map(str, reference_images)]
    if before_image:
        images.append(str(before_image))
        user_prompt += (
            f"\nImage {len(images)} is the BEFORE reference from exactly the same camera. "
            "Use it for spatial context. For a replacement, use it to identify the removed part and its direction. "
            "The images between Image 1 and the BEFORE reference show the standalone component. "
            "Return coordinates for Image 1, the current object."
        )
    client = ollama.Client(host=ollama_host)

    request = dict(
        model=model_name,
        messages=[
            {
                "role": "system",
                "content": ATTACHMENT_POINT_SYSTEM_PROMPT
            },
            {
                "role": "user",
                "content": user_prompt,
                "images": images
            }
        ],
        format="json",
        think=False,
        options={
            "temperature": ATTACHMENT_TEMPERATURE,
            "num_ctx": ATTACHMENT_NUM_CTX,
            "num_predict": ATTACHMENT_NUM_PREDICT
        }
    )
    if debug:
        _debug_print("3 / 8 | Attachment point | Ollama request:",
                     json.dumps(request, ensure_ascii=False, indent=2), flush=True)
    response = client.chat(**request)

    content = response["message"]["content"]
    if not content or not content.strip():
        _debug_print(f"Attachment VLM returned an empty response for {image_path}; "
                     f"done_reason={getattr(response, 'done_reason', None)}, "
                     f"eval_count={getattr(response, 'eval_count', None)}")
        return None
    try:
        result = json.loads(content)
    except json.JSONDecodeError:
        _debug_print(f"Attachment VLM returned invalid JSON for {image_path}: {content[:500]!r}")
        return None
    _debug_print(f"Attachment VLM response for {image_path}: {result}")

    if not isinstance(result, dict) or result.get("is_found") is not True:
        return None

    point = result.get("point_2d")
    if not isinstance(point, (list, tuple)) or len(point) != 2:
        _debug_print(f"Attachment VLM returned an invalid point for {image_path}: {point!r}")
        return None
    x, y = point
    if not all(isinstance(v, (int, float, np.number)) and not isinstance(v, (bool, np.bool_))
               and np.isfinite(v) and 0 <= v <= 1000 for v in (x, y)):
        _debug_print(f"Attachment VLM returned invalid coordinates for {image_path}: {point!r}")
        return None

    return (
        round(x / 1000 * (width - 1)),
        round(y / 1000 * (height - 1))
    )


def _pixel_to_3d(
        mesh,
        point_2d,
        eye_pos,
        width=1008,
        height=1008,
        frame_scale=1.8
):
    """
    Project a 2D pixel onto the mesh surface using raycasting.
    """

    # Use the same geometry as in render_n_views
    mesh_o3d = _to_o3d_mesh(mesh)

    bbox = mesh_o3d.get_axis_aligned_bounding_box()
    center = bbox.get_center()
    extent = bbox.get_max_extent()

    half_size = extent / 2 * frame_scale
    aspect = width / height

    # Camera coordinate system
    z_cam = eye_pos - center
    z_cam /= np.linalg.norm(z_cam)

    if abs(z_cam[1]) > 0.99:
        up = np.array([0, 0, -1 if z_cam[1] > 0 else 1])
    else:
        up = np.array([0, 1, 0])

    x_cam = np.cross(up, z_cam)
    x_cam /= np.linalg.norm(x_cam)
    y_cam = np.cross(z_cam, x_cam)

    # Convert pixel coordinates to orthographic coordinates
    px, py = point_2d

    x = (2 * (px + 0.5) / width - 1) * half_size * aspect
    y = (1 - 2 * (py + 0.5) / height) * half_size

    # Construct an orthographic ray
    origin = eye_pos + x * x_cam + y * y_cam
    direction = -z_cam

    ray_mesh = o3d.t.geometry.TriangleMesh.from_legacy(mesh_o3d)

    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(ray_mesh)

    ray = np.concatenate([origin, direction])
    rays = o3d.core.Tensor([ray], dtype=o3d.core.Dtype.Float32)

    hits = scene.cast_rays(rays)

    t_hit = hits["t_hit"].numpy()[0]

    if not np.isfinite(t_hit):
        return None, None

    anchor_point = origin + t_hit * direction
    anchor_normal = hits["primitive_normals"].numpy()[0]
    if np.dot(anchor_normal, direction) > 0:
        anchor_normal = -anchor_normal

    return anchor_point, anchor_normal


def _auto_camera_up(center, eye):
    """
    Place camera to the up
    :param center:
    :param eye:
    :return:
    """
    eye = np.asarray(eye, dtype=float)
    center = np.asarray(center, dtype=float)

    z_cam = eye - center
    z_cam /= np.linalg.norm(z_cam)

    if abs(z_cam[1]) > 0.99:
        return np.array([0.0, 0.0, -1.0]) if z_cam[1] > 0 else np.array([0.0, 0.0, 1.0])
    return np.array([0.0, 1.0, 0.0])


def _rendered_info_to_views(mesh_input, rendered_info):
    """
    Converts rendered info to {
        "view_001": (eye_pos, up),
        "view_002": (eye_pos, up),
        ...
    }
    :param mesh_input:
    :param rendered_info:
    :return:
    """
    if isinstance(mesh_input, trimesh.Scene):
        tmesh = mesh_input.dump(concatenate=True)
        mesh_o3d = _to_o3d_mesh(tmesh, is_objaverse_model=False)
    elif isinstance(mesh_input, trimesh.Trimesh):
        mesh_o3d = _to_o3d_mesh(mesh_input, is_objaverse_model=False)
    elif isinstance(mesh_input, str):
        mesh_o3d = o3d.io.read_triangle_mesh(mesh_input)
    else:
        mesh_o3d = mesh_input

    center = mesh_o3d.get_axis_aligned_bounding_box().get_center()

    views = {}
    for idx, (eye, _) in enumerate(rendered_info):
        eye = np.asarray(eye, dtype=float)
        up = _auto_camera_up(center, eye)
        views[f"view_{idx + 1:03d}"] = (eye, up)

    return views


def _rerender_scene_with_anchor(
        mesh,
        anchor_point,
        anchor_normal,
        rendered_info,
        output_dir="rendered_anchor_views",
        width=1008,
        height=1008,
        frame_scale=1.8,
        marker_radius_ratio=0.015,
        camera_frame=None,
):
    """Render the original mesh with a red attachment marker."""

    # Convert the original mesh while preserving colors
    base_mesh = _to_o3d_mesh(mesh)

    bbox = base_mesh.get_axis_aligned_bounding_box()
    extent = bbox.get_max_extent()

    # Create a red anchor marker
    marker = _create_anchor_marker(extent, anchor_point, anchor_normal,
                                   marker_radius_ratio)

    # Combine geometries after color conversion
    scene = base_mesh + marker

    # Restore original camera positions
    views = _rendered_info_to_views(base_mesh, rendered_info)

    return render_n_views(
        scene,
        output_dir=output_dir,
        width=width,
        height=height,
        views=views,
        frame_scale=frame_scale,
        is_objaverse_model=False, camera_frame=camera_frame,
    )


def _generate_relative_insertion_bbox(
        ollama_host,
        image_path,
        reference_images,
        anchor_2d,
        user_prompt,
        model_name="qwen3-vl:8b-instruct",
        before_image=None,
):
    with Image.open(image_path) as image:
        width, height = image.size

    ax, ay = anchor_2d

    nx = round(ax / width * 1000)
    ny = round(ay / height * 1000)

    content = f"""
    User request: {user_prompt}

    Attachment anchor in Image 1:
    x = {nx}
    y = {ny}

    Predict the absolute bounding box coordinates
    of the imagined inserted component.
    """

    images = [str(image_path), *map(str, reference_images)]
    if before_image:
        images.append(str(before_image))
        content += (
            f"\nImage {len(images)} is the BEFORE reference from exactly the same camera. "
            "Use it for spatial context. For a replacement, use it to identify the removed part and its direction. "
            "The images between Image 1 and the BEFORE reference show the standalone component. "
            "Return coordinates for Image 1, the current object."
        )
    client = ollama.Client(host=ollama_host)

    request = dict(
        model=model_name,
        messages=[
            {
                "role": "system",
                "content": RELATIVE_INSERTION_BBOX_SYSTEM_PROMPT
            },
            {
                "role": "user",
                "content": content,
                "images": images
            }
        ],
        format="json",
        think=False,
        options={
            "temperature": BBOX_TEMPERATURE,
            "num_ctx": BBOX_NUM_CTX
        }
    )
    if debug:
        _debug_print("4 / 8 | Insertion bounding box | Ollama request:",
                     json.dumps(request, ensure_ascii=False, indent=2), flush=True)
    response = client.chat(**request)

    result = json.loads(response["message"]["content"])

    _debug_print("Raw VLM response:", result)

    coords = [float(result[k]) for k in ("xmin", "ymin", "xmax", "ymax")]
    if not all(np.isfinite(v) and 0 <= v <= 1000 for v in coords):
        return {"is_found": False, "bbox_2d": None, "anchor_inside": False}

    x1 = coords[0] * width / 1000
    y1 = coords[1] * height / 1000
    x2 = coords[2] * width / 1000
    y2 = coords[3] * height / 1000

    bbox = [round(v) for v in [x1, y1, x2, y2]]

    anchor_inside = (
            x1 <= ax <= x2 and
            y1 <= ay <= y2
    )

    _debug_print("Anchor inside:", anchor_inside)

    return {
        "is_found": x1 < x2 and y1 < y2,
        "bbox_2d": bbox,
        "anchor_inside": anchor_inside
    }


def _visualize_bbox_result(image_path, bbox_result):
    """
    Visualizes bounding box result
    :param image_path:
    :param bbox_result:
    :return:
    """
    image = np.array(Image.open(image_path).convert("RGB"))

    fig = plt.figure(figsize=(8, 8))
    plt.imshow(image)

    if bbox_result.get("is_found") and bbox_result.get("bbox_2d") is not None:
        x1, y1, x2, y2 = bbox_result["bbox_2d"]
        plt.gca().add_patch(
            plt.Rectangle(
                (x1, y1),
                x2 - x1,
                y2 - y1,
                edgecolor="yellow",
                facecolor="none",
                linewidth=2
            )
        )

    plt.axis("off")
    plt.show()
    plt.close(fig)


def _is_anchor_visible(image_path, anchor_2d, radius=30):
    image = np.array(
        Image.open(image_path).convert("RGB"),
        dtype=np.float32
    )

    height, width = image.shape[:2]
    x, y = np.round(anchor_2d).astype(int)

    if not (0 <= x < width and 0 <= y < height):
        return False

    region = image[
        max(0, y - radius):min(height, y + radius + 1),
        max(0, x - radius):min(width, x + radius + 1)
    ]

    red = (
            (region[:, :, 0] > 100) &
            (region[:, :, 0] > region[:, :, 1] * 1.5) &
            (region[:, :, 0] > region[:, :, 2] * 1.5)
    )

    return np.sum(red) > 10


def _create_voxel_grid(mesh, resolution=64, padding=0.3):
    """Create a regular voxel grid around the original mesh."""

    extent = mesh.extents.max()
    center = mesh.bounds.mean(axis=0)

    grid_size = extent * (1 + 2 * padding)
    voxel_size = grid_size / resolution

    # Generate voxel center coordinates
    axis = (
            -grid_size / 2
            + (np.arange(resolution) + 0.5) * voxel_size
    )

    x, y, z = np.meshgrid(axis, axis, axis, indexing="ij")

    voxel_points = np.stack(
        [x, y, z], axis=-1
    ).reshape(-1, 3)

    voxel_points += center

    return voxel_points, voxel_size


def _project_points_to_image(
        points,
        eye_pos,
        center,
        extent,
        width=1008,
        height=1008,
        frame_scale=1.8,
        up=None
):
    """
    Project 3D points onto an orthographic image.
    """

    half_size = extent / 2 * frame_scale
    aspect = width / height

    # Camera coordinate system
    z_cam = np.asarray(eye_pos) - center
    z_cam /= np.linalg.norm(z_cam)

    if up is None:
        if abs(z_cam[1]) > 0.99:
            up = np.array([
                0., 0., -1. if z_cam[1] > 0 else 1.
            ])
        else:
            up = np.array([0., 1., 0.])

    x_cam = np.cross(up, z_cam)
    x_cam /= np.linalg.norm(x_cam)

    y_cam = np.cross(z_cam, x_cam)

    # Project points onto camera axes
    relative_points = points - center

    x_proj = relative_points @ x_cam
    y_proj = relative_points @ y_cam

    # Convert to pixel coordinates
    px = (
            (x_proj / (half_size * aspect) + 1)
            * width / 2 - 0.5
    )

    py = (
            (1 - y_proj / half_size)
            * height / 2 - 0.5
    )

    return np.column_stack([px, py])


def _vote_for_voxels(
        voxel_points,
        bbox_results,
        center,
        extent,
        width=1008,
        height=1008,
        frame_scale=1.8
):
    """Calculate multi-view support for each voxel."""

    votes = np.zeros(len(voxel_points), dtype=np.int32)

    valid_results = [
        result for result in bbox_results
        if result["is_found"]
           and result["bbox_2d"] is not None
    ]

    if not valid_results:
        raise ValueError("No valid bounding boxes")

    for result in valid_results:
        projected = _project_points_to_image(
            points=voxel_points,
            eye_pos=result["eye_pos"],
            center=center,
            extent=extent,
            width=width,
            height=height,
            frame_scale=frame_scale,
            up=result.get("up")
        )

        px = projected[:, 0]
        py = projected[:, 1]

        x1, y1, x2, y2 = result["bbox_2d"]

        # Check whether projected voxels are inside the box
        inside = (
                (px >= x1) &
                (px <= x2) &
                (py >= y1) &
                (py <= y2)
        )

        votes += inside.astype(np.int32)

    scores = votes / len(valid_results)

    return scores


def _select_fitting_views(bbox_results, selected_views, rendered_info, center,
                          object_front, n_views=3):
    """Keep the first relevant view with a bbox and space the side cameras evenly."""
    valid_indices = {result["view_idx"] for result in bbox_results if result["is_found"]}
    first = next((index for index in selected_views if index in valid_indices), None)
    if first is None:
        return []

    primary_eye = rendered_info[first][0]
    views = [{"view_idx": first, "eye_pos": primary_eye,
              "up": _auto_camera_up(center, primary_eye)}]
    if n_views <= 1:
        return views

    up = np.array([0.0, 1.0, 0.0])
    side = np.cross(up, object_front)
    radius = np.linalg.norm(primary_eye - center)
    elevation = np.deg2rad(10.0)
    for azimuth_deg in np.linspace(0.0, 360.0, n_views - 1, endpoint=False):
        azimuth = np.deg2rad(azimuth_deg)
        horizontal = np.cos(azimuth) * object_front + np.sin(azimuth) * side
        direction = np.cos(elevation) * horizontal + np.sin(elevation) * up
        views.append({"azimuth_deg": float(azimuth_deg),
                      "eye_pos": center + radius * direction, "up": up})
    return views


def _initialize_scale_transform(
        base_mesh,
        new_object_mesh,
        selected_voxels,
        anchor_point,
        anchor_normal,
        penetration_ratio=0.08
):
    """
    Returns:
        init_scale,
        base_rotation (3x3),
        base_translation (3,),
        attachment_axis_local (3,)
    """
    base_mesh = _ensure_trimesh(base_mesh)
    obj_mesh = _ensure_trimesh(new_object_mesh)

    voxel_min = selected_voxels.min(axis=0)
    voxel_max = selected_voxels.max(axis=0)
    voxel_extent = voxel_max - voxel_min
    voxel_center = selected_voxels.mean(axis=0)

    # Use axis-aligned bounding box extents
    obj_extent = obj_mesh.extents
    attachment_axis_idx = np.argmin(obj_extent)  # thinnest axis
    attachment_axis_local = np.eye(3)[attachment_axis_idx]

    # Align thinnest object axis with anchor normal
    normal = _normalize(anchor_normal)
    base_rotation = _rotation_matrix_from_vectors(
        attachment_axis_local,
        normal
    )

    rotated_extent = _mesh_extents_in_frame(obj_mesh, base_rotation)

    # Use voxel support size as initial scale estimate
    # robust scalar: mean of non-small extents
    target_size = np.mean(np.sort(voxel_extent)[-2:])
    source_size = np.mean(np.sort(rotated_extent)[-2:])
    init_scale = float(target_size / max(source_size, 1e-8))

    # Build transformed vertices only for translation estimation
    verts = obj_mesh.vertices @ base_rotation.T
    verts = verts * init_scale

    # Tangential alignment: object center -> voxel cloud center
    obj_center = verts.mean(axis=0)

    normal = _normalize(anchor_normal)

    # Shift along normal so object slightly penetrates the mesh
    proj = verts @ normal
    min_proj = proj.min()

    anchor_proj = np.dot(anchor_point, normal)
    penetration = base_mesh.extents.max() * penetration_ratio

    delta_n = (anchor_proj - penetration) - min_proj

    # Tangent-plane alignment using voxel center
    obj_center_tangent = obj_center - np.dot(obj_center, normal) * normal
    voxel_center_tangent = voxel_center - np.dot(voxel_center, normal) * normal
    delta_tangent = voxel_center_tangent - obj_center_tangent

    base_translation = delta_tangent + delta_n * normal

    return init_scale, base_rotation, base_translation, attachment_axis_local


def _transform_object_mesh(
        new_object_mesh,
        scale,
        rotation_matrix,
        translation
):
    obj_mesh = _ensure_trimesh(new_object_mesh)

    verts = obj_mesh.vertices @ rotation_matrix.T
    verts = verts * scale
    verts = verts + translation

    obj_mesh.vertices = verts
    return obj_mesh


def _render_scene_views_with_object(
        base_mesh,
        object_mesh,
        fitting_views,
        output_dir,
        image_size=512,
        frame_scale=1.8
):
    os.makedirs(output_dir, exist_ok=True)

    base_o3d = _to_o3d_mesh(base_mesh, is_objaverse_model=False)
    obj_o3d = _to_o3d_mesh(object_mesh, is_objaverse_model=False)

    bbox = base_o3d.get_axis_aligned_bounding_box()
    center = bbox.get_center()
    extent = bbox.get_max_extent()

    half_size = (extent / 2.0) * frame_scale
    aspect = 1.0

    renderer = o3d.visualization.rendering.OffscreenRenderer(image_size, image_size)

    try:
        material_base = o3d.visualization.rendering.MaterialRecord()
        material_base.shader = "defaultLit"

        material_obj = o3d.visualization.rendering.MaterialRecord()
        material_obj.shader = "defaultLit"

        renderer.scene.add_geometry("base_mesh", base_o3d, material_base)
        renderer.scene.add_geometry("inserted_mesh", obj_o3d, material_obj)
        renderer.scene.set_background(np.array([0.2, 0.2, 0.2, 1.0]))

        rendered_paths = []

        for local_idx, view in enumerate(fitting_views):
            eye = np.asarray(view["eye_pos"], dtype=float)
            up = np.asarray(view["up"], dtype=float)

            renderer.scene.camera.look_at(center, eye, up)
            renderer.scene.camera.set_projection(
                o3d.visualization.rendering.Camera.Projection.Ortho,
                -half_size * aspect, half_size * aspect,
                -half_size, half_size,
                0.1, extent * 10.0
            )

            img = renderer.render_to_image()
            path = os.path.join(output_dir, f"view_{local_idx:02d}.png")
            o3d.io.write_image(path, img)
            rendered_paths.append(path)

    finally:
        renderer.scene.clear_geometry()
        del renderer
    return rendered_paths


def _build_candidate_collage(image_paths, out_path):
    images = [Image.open(p).convert("RGB") for p in image_paths]

    w, h = images[0].size
    header_h = 40
    canvas = Image.new("RGB", (w * len(images), h + header_h), "white")
    draw = ImageDraw.Draw(canvas)

    for i, img in enumerate(images):
        canvas.paste(img, (i * w, header_h))
        draw.text((i * w + 10, 10), f"View {i + 1}", fill="black")

    canvas.save(out_path)
    return out_path


def _build_candidates_grid(collage_paths, out_path, columns=2):
    collages = [Image.open(p).convert("RGB") for p in collage_paths]

    w, h = collages[0].size
    rows = math.ceil(len(collages) / columns)

    canvas = Image.new("RGB", (columns * w, rows * (h + 24)), "white")
    draw = ImageDraw.Draw(canvas)

    for idx, img in enumerate(collages):
        x = (idx % columns) * w
        y = (idx // columns) * (h + 24)
        draw.text((x + 10, y + 5), f"Candidate {idx + 1}", fill="black")
        canvas.paste(img, (x, y + 24))

    canvas.save(out_path)
    return out_path


def _generate_scale_candidates(center_scale, radius=0.4, n=5):
    """
    Example:
    center=1.0, radius=0.4, n=5
    -> [0.6, 0.8, 1.0, 1.2, 1.4]
    """
    offsets = np.linspace(-radius, radius, n)
    candidates = [center_scale * (1.0 + o) for o in offsets]
    return [float(max(1e-4, c)) for c in candidates]


def _generate_rotation_candidates(
        current_rotation,
        current_translation,
        anchor_point,
        axis,
        angle_step
):
    candidates = []

    for angle in [-angle_step, 0, angle_step]:
        delta_rotation = trimesh.transformations.rotation_matrix(
            np.deg2rad(angle),
            axis
        )[:3, :3]

        rotation = delta_rotation @ current_rotation

        translation = (
                anchor_point
                + delta_rotation @ (current_translation - anchor_point)
        )

        candidates.append({
            "angle": angle,
            "rotation": rotation,
            "translation": translation
        })

    random.shuffle(candidates)

    return candidates


def _build_anchor_frame(anchor_normal, object_front=None):
    """
    Returns local orthonormal basis:
    tangent_1, tangent_2, normal

    tangent_1: preferred lateral direction on surface
    tangent_2: preferred vertical-like direction on surface
    normal: outward normal
    """
    n = _normalize(anchor_normal)

    if object_front is None:
        object_front = np.array([1.0, 0.0, 0.0])

    f = _normalize(object_front)

    # remove normal component from front
    t1 = f - np.dot(f, n) * n
    if np.linalg.norm(t1) < 1e-8:
        # fallback
        up = np.array([0.0, 1.0, 0.0])
        t1 = np.cross(up, n)
        if np.linalg.norm(t1) < 1e-8:
            up = np.array([1.0, 0.0, 0.0])
            t1 = np.cross(up, n)

    t1 = _normalize(t1)
    t2 = _normalize(np.cross(n, t1))

    return t1, t2, n


def _generate_translation_candidates(
        base_translation,
        axis,
        step,
        include_center=True
):
    candidates = []

    if include_center:
        candidates.append({
            "label": "center",
            "translation": base_translation.copy(),
            "delta": 0.0
        })

    candidates.append({
        "label": "minus",
        "translation": base_translation - axis * step,
        "delta": -step
    })

    candidates.append({
        "label": "plus",
        "translation": base_translation + axis * step,
        "delta": step
    })

    return candidates


def _select_best_transformation_candidate(candidate_collage_paths, user_prompt, transformation,
                                          ollama_host, model_name="qwen3-vl:8b-instruct",
                                          mode="selection", before_views=()):
    """Return a validated 1-based candidate ID (and optional full ranking)."""
    n = len(candidate_collage_paths)
    if n < 2:
        raise ValueError("At least two candidates are required")
    system_prompt = TRANSFORMATION_PROMPTS[transformation] + f"""

The first {n} images are candidates, each containing views of the same scene.
Compare corresponding views across candidates.
Candidate IDs follow the order of those images, starting from 1.
"""
    if mode == "selection":
        system_prompt += '\nSelect the best candidate. Return JSON only: {"best_candidate": integer, "reason": string}.'
    elif mode == "ranking":
        system_prompt += '\nRank all candidates best to worst; use each ID exactly once. Return JSON only: {"ranking": [integer, ...], "reason": string}.'
    else:
        raise ValueError(f"Unknown selection mode: {mode}")
    images = [str(path) for path in candidate_collage_paths]
    if before_views:
        camera_labels = ", ".join(f"View {index + 1}" for index, _ in before_views)
        system_prompt += (f"\nOnly the first {n} images are candidates. The remaining "
                          f"images are BEFORE references matching {camera_labels}, in that order. "
                          "For replacements, use them to compare the removed part's size, direction, or placement.")
        images.extend(str(path) for _, path in before_views)
    client = ollama.Client(host=ollama_host)
    response = client.chat(
        model=model_name,
        messages=[{"role": "system", "content": system_prompt},
                  {"role": "user", "content": f"User request:\n{user_prompt}", "images": images}],
        format="json", think=False,
        options={"temperature": TRANSFORM_TEMPERATURE, "num_ctx": TRANSFORM_NUM_CTX,
                 "num_predict": TRANSFORM_NUM_PREDICT}
    )
    result = json.loads(response["message"]["content"])
    if mode == "ranking":
        ranking = result.get("ranking")
        if not isinstance(ranking, list) or any(type(i) is not int for i in ranking) or sorted(ranking) != list(
                range(1, n + 1)):
            raise ValueError(f"Invalid ranking: {result}")
        result["best_candidate"] = ranking[0]
    chosen = result.get("best_candidate")
    if type(chosen) is not int or not 1 <= chosen <= n:
        raise ValueError(f"Invalid selection: {result}")
    _debug_print(f"VLM {transformation}: {result}")
    return result


def _run_scale_search(
        base_mesh,
        new_object_mesh,
        fitting_views,
        base_rotation,
        base_translation,
        init_scale,
        user_prompt,
        anchor_point,
        output_root="scale_search",
        n_iterations=3,
        n_candidates=5,
        initial_radius=0.4,
        image_size=512,
        *, ollama_host, model_name, mode="selection", frame_scale=1.8, show_intermediate=True,
        preview_size=480, save_candidate_grids=False, before_views=()
):
    os.makedirs(output_root, exist_ok=True)

    if not np.isfinite(init_scale) or init_scale <= 0:
        raise ValueError("Initial scale must be positive")
    current_scale = init_scale
    current_radius = initial_radius

    history = []
    preview_handle = None

    for iteration in range(n_iterations):
        _debug_print(f"\n=== Scale iteration {iteration + 1} ===")
        _debug_print(f"Center scale: {current_scale:.6f}")
        _debug_print(f"Search radius: {current_radius:.6f}")

        iter_dir = os.path.join(output_root, f"iter_{iteration + 1:02d}")
        os.makedirs(iter_dir, exist_ok=True)

        candidate_scales = _generate_scale_candidates(
            center_scale=current_scale,
            radius=current_radius,
            n=n_candidates
        )
        random.shuffle(candidate_scales)

        candidate_infos = []
        collage_paths = []

        for cand_idx, scale_value in enumerate(candidate_scales, start=1):
            # candidate_name = f"Candidate {cand_idx} | scale={scale_value:.4f}"

            candidate_translation = (
                    anchor_point
                    + (scale_value / init_scale)
                    * (base_translation - anchor_point)
            )

            transformed_mesh = _transform_object_mesh(
                new_object_mesh=new_object_mesh,
                scale=scale_value,
                rotation_matrix=base_rotation,
                translation=candidate_translation
            )

            render_dir = os.path.join(iter_dir, f"candidate_{cand_idx:02d}_views")
            view_paths = _render_scene_views_with_object(
                base_mesh=base_mesh,
                object_mesh=transformed_mesh,
                fitting_views=fitting_views,
                output_dir=render_dir,
                image_size=image_size,
                frame_scale=frame_scale
            )
            del transformed_mesh

            collage_path = os.path.join(iter_dir, f"candidate_{cand_idx:02d}_collage.png")
            _build_candidate_collage(
                image_paths=view_paths,
                # candidate_name=candidate_name,
                out_path=collage_path
            )

            collage_paths.append(collage_path)

            candidate_infos.append({
                "candidate_idx": cand_idx,
                "scale": scale_value,
                "rotation": base_rotation.copy(),
                "translation": candidate_translation.copy(),
                "view_paths": view_paths,
                "collage_path": collage_path
            })

        grid_path = None
        if save_candidate_grids:
            grid_path = os.path.join(iter_dir, "all_candidates_grid.png")
            _build_candidates_grid(collage_paths, grid_path, columns=1)

        # Send the separate collages to VLM
        vlm_result = _select_best_transformation_candidate(
            candidate_collage_paths=collage_paths,
            user_prompt=user_prompt, transformation="scale",
            ollama_host=ollama_host, model_name=model_name, mode=mode, before_views=before_views
        )

        best_idx = int(vlm_result["best_candidate"]) - 1
        if not 0 <= best_idx < len(candidate_infos):
            raise ValueError("Invalid candidate ID")
        best_info = candidate_infos[best_idx]
        if show_intermediate:
            preview_handle = _show_image(best_info["view_paths"][0], preview_size,
                                         handle=preview_handle, live=True)

        _debug_print(f"Selected candidate: {best_info['candidate_idx']}")
        _debug_print(f"Selected scale: {best_info['scale']:.6f}")

        history.append({
            "iteration": iteration + 1,
            "grid_path": grid_path,
            "vlm_result": vlm_result,
            "candidate_infos": candidate_infos,
            "selected_candidate": best_info
        })

        current_scale = best_info["scale"]
        current_radius *= 0.5

    return history


def _run_rotation_search(
        base_mesh,
        new_object_mesh,
        fitting_views,
        anchor_point,
        best_scale,
        base_rotation,
        base_translation,
        user_prompt,
        output_root="rotation_search",
        n_iterations=3,
        initial_angle_step=45,
        image_size=512,
        *, ollama_host, model_name, mode="selection", frame_scale=1.8, show_intermediate=True,
        preview_size=480, save_candidate_grids=False, before_views=()
):
    current_rotation = base_rotation.copy()
    current_translation = base_translation.copy()
    angle_step = initial_angle_step

    axes = {
        "X": np.array([1., 0., 0.]),
        "Y": np.array([0., 1., 0.]),
        "Z": np.array([0., 0., 1.])
    }

    history = []
    preview_handle = None

    for iteration in range(n_iterations):

        for axis_name, axis in axes.items():

            _debug_print(f"\n=== Rotation iteration {iteration + 1} ===")
            _debug_print(f"Axis: {axis_name}")
            _debug_print(f"Angle step: {angle_step:.2f}")

            iter_dir = os.path.join(
                output_root,
                f"iter_{iteration + 1:02d}_{axis_name}"
            )

            os.makedirs(iter_dir, exist_ok=True)

            candidates = _generate_rotation_candidates(
                current_rotation=current_rotation,
                current_translation=current_translation,
                anchor_point=anchor_point,
                axis=axis,
                angle_step=angle_step
            )

            collage_paths = []

            for i, candidate in enumerate(candidates, start=1):
                transformed_mesh = _transform_object_mesh(
                    new_object_mesh=new_object_mesh,
                    scale=best_scale,
                    rotation_matrix=candidate["rotation"],
                    translation=candidate["translation"]
                )

                view_paths = _render_scene_views_with_object(
                    base_mesh=base_mesh,
                    object_mesh=transformed_mesh,
                    fitting_views=fitting_views,
                    output_dir=os.path.join(
                        iter_dir, f"candidate_{i:02d}"
                    ),
                    image_size=image_size,
                    frame_scale=frame_scale
                )
                del transformed_mesh

                collage_path = os.path.join(
                    iter_dir,
                    f"candidate_{i:02d}.png"
                )

                _build_candidate_collage(
                    image_paths=view_paths,
                    out_path=collage_path
                )

                collage_paths.append(collage_path)

                candidate["scale"] = best_scale
                candidate["candidate_idx"] = i
                candidate["collage_path"] = collage_path
                candidate["view_paths"] = view_paths

            grid_path = None
            if save_candidate_grids:
                grid_path = os.path.join(iter_dir, "all_candidates_grid.png")
                _build_candidates_grid(collage_paths, grid_path, columns=1)

            result = _select_best_transformation_candidate(
                candidate_collage_paths=collage_paths,
                user_prompt=user_prompt, transformation="rotation",
                ollama_host=ollama_host, model_name=model_name, mode=mode, before_views=before_views
            )

            best_idx = int(result["best_candidate"]) - 1

            if not 0 <= best_idx < len(candidates):
                raise ValueError("Invalid candidate ID")

            best_candidate = candidates[best_idx]
            if show_intermediate:
                preview_handle = _show_image(best_candidate["view_paths"][0], preview_size,
                                             handle=preview_handle, live=True)

            current_rotation = best_candidate["rotation"]
            current_translation = best_candidate["translation"]

            _debug_print("Selected candidate:", best_idx + 1)
            _debug_print("Selected angle:", best_candidate["angle"])

            history.append({
                "iteration": iteration + 1,
                "axis": axis_name,
                "angle_step": angle_step,
                "selected_candidate": best_candidate,
                "candidate_infos": candidates,
                "vlm_result": result,
                "grid_path": grid_path
            })

        angle_step *= 0.5

    return history


def _run_translation_search(
        base_mesh,
        new_object_mesh,
        fitting_views,
        anchor_point,
        anchor_normal,
        best_scale,
        base_rotation,
        base_translation,
        object_front,
        user_prompt,
        output_root="translation_search",
        n_iterations=3,
        initial_step=0.08,
        image_size=512,
        *, ollama_host, model_name, mode="selection", frame_scale=1.8, show_intermediate=True,
        preview_size=480, save_candidate_grids=False, before_views=()
):
    t1, t2, n = _build_anchor_frame(
        anchor_normal, object_front
    )

    axes = {
        "tangent_1": t1,
        "tangent_2": t2,
        "normal": n
    }

    current_translation = base_translation.copy()
    step = initial_step
    history = []
    preview_handle = None

    for iteration in range(n_iterations):
        for axis_name, axis in axes.items():

            _debug_print(f"\n=== Translation iteration {iteration + 1} ===")
            _debug_print(f"Axis: {axis_name}")
            _debug_print(f"Step: {step:.4f}")

            iter_dir = os.path.join(
                output_root,
                f"iter_{iteration + 1:02d}_{axis_name}"
            )

            os.makedirs(iter_dir, exist_ok=True)

            candidates = _generate_translation_candidates(
                base_translation=current_translation,
                axis=axis,
                step=step
            )

            random.shuffle(candidates)

            collage_paths = []

            for i, candidate in enumerate(candidates, start=1):
                transformed_mesh = _transform_object_mesh(
                    new_object_mesh=new_object_mesh,
                    scale=best_scale,
                    rotation_matrix=base_rotation,
                    translation=candidate["translation"]
                )

                view_paths = _render_scene_views_with_object(
                    base_mesh=base_mesh,
                    object_mesh=transformed_mesh,
                    fitting_views=fitting_views,
                    output_dir=os.path.join(
                        iter_dir, f"candidate_{i:02d}"
                    ),
                    image_size=image_size,
                    frame_scale=frame_scale
                )
                del transformed_mesh

                collage_path = os.path.join(
                    iter_dir, f"candidate_{i:02d}.png"
                )

                _build_candidate_collage(
                    image_paths=view_paths,
                    out_path=collage_path
                )

                collage_paths.append(collage_path)

                candidate["scale"] = best_scale
                candidate["candidate_idx"] = i
                candidate["collage_path"] = collage_path
                candidate["view_paths"] = view_paths
                candidate["rotation"] = base_rotation.copy()

            grid_path = None
            if save_candidate_grids:
                grid_path = os.path.join(iter_dir, "all_candidates_grid.png")
                _build_candidates_grid(collage_paths, grid_path, columns=1)

            result = _select_best_transformation_candidate(
                candidate_collage_paths=collage_paths,
                user_prompt=user_prompt, transformation="translation",
                ollama_host=ollama_host, model_name=model_name, mode=mode, before_views=before_views
            )

            best_idx = int(result["best_candidate"]) - 1

            if not 0 <= best_idx < len(candidates):
                raise ValueError("Invalid candidate ID")

            best_candidate = candidates[best_idx]
            if show_intermediate:
                preview_handle = _show_image(best_candidate["view_paths"][0], preview_size,
                                             handle=preview_handle, live=True)

            current_translation = best_candidate["translation"]

            _debug_print("VLM selection:", result)
            _debug_print("Selected delta:", best_candidate["delta"])

            history.append({
                "iteration": iteration + 1,
                "axis": axis_name,
                "step": step,
                "selected_candidate": best_candidate,
                "candidate_infos": candidates,
                "vlm_result": result,
                "grid_path": grid_path
            })

        step *= 0.5

    return history
