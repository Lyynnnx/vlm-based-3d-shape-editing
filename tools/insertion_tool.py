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

from tools.inference_timing import timed_chat, timed_render
from tools.llama_server_client import llama_server_chat
from tools.render_profiles import camera_profile, render_survey_views as render_n_views
from utils import _remove_platform_only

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
N_ROTATION_ITERATIONS = 3  # independent random batches
INITIAL_ANGLE_STEP = 15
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
VERIFICATION_MODEL = None  # Standalone calls use the fitting model by default.
VERIFICATION_NUM_CTX = 32768
VERIFICATION_KEEP_ALIVE = None
VERIFICATION_TIMEOUT = 240
DECISION_SERVER_URL = None
DECISION_SERVER_MODEL = "qwen4-q3-shield"
DECISION_SERVER_TIMEOUT = 240
DECISION_SERVER_ANCHOR_TIMEOUT = 480
STAGE_ATTEMPTS = 2
INSERTION_STAGES = ("anchor", "voxel", "scale", "rotation", "translation")
_FRONT_VIEW_CACHE = {}


def _decision_chat(ollama_host, *, label, **request):
    if DECISION_SERVER_URL:
        timeout = DECISION_SERVER_ANCHOR_TIMEOUT if label == "Anchor" else DECISION_SERVER_TIMEOUT
        return llama_server_chat(
            DECISION_SERVER_URL, DECISION_SERVER_MODEL, timeout,
            label=label, debug=debug, messages=request["messages"], options=request["options"],
        )
    return timed_chat(ollama.Client(host=ollama_host), label=label, debug=debug, **request)


class InsertionStageError(ValueError):
    """A stage exhausted its retries while earlier checkpoints remain usable."""

    def __init__(self, stage, reason, checkpoint):
        super().__init__(reason)
        self.stage = stage
        self.checkpoint = str(Path(checkpoint).resolve())

    def verdict(self, pending=None):
        downstream = INSERTION_STAGES[INSERTION_STAGES.index(self.stage) + 1:]
        feedback = {stage: pending[stage] for stage in downstream if pending and pending.get(stage)}
        return {"is_correct": False, "reason": str(self), "feedback": {self.stage: str(self), **feedback}}


def _stage_request(request, stage, feedback):
    if not feedback:
        return request
    return f"{request}\nVerifier correction for {stage} only: {feedback}"


def _anchor_lateral_half(point, center, left_axis, extent):
    lateral = float(np.dot(np.asarray(point) - center, left_axis))
    if abs(lateral) <= 0.02 * extent:
        return None
    return "left" if lateral > 0 else "right"


def _anchor_side_verdict(half, directions):
    requested = {"left", "right"}.intersection(directions)
    if half is None or len(requested) != 1 or half in requested:
        return None
    target = next(iter(requested))
    return {"is_correct": False, "reason": (
        f"The marker is on the object's {half} half. Move it across the midline to the requested "
        f"attachment region on the object's {target} side."
    )}


def _anchor_verification_request(request, half):
    if half is None:
        return request
    return (f"{request}\nIn the object's coordinate frame, the marker lies on the object's "
            f"{half} half. This indicates sidedness only. Use the images to judge the surface "
            "region: a point on that half can still be on the front, back, or underside.")


def _write_stage_json(path, value):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(value, default=lambda item: item.tolist(), indent=2), encoding="utf-8")
    pending.replace(path)


def _invalidate_insertion_stages(run_dir, stage):
    if stage in ("anchor", "voxel"):
        (run_dir / "scale_bounds.json").unlink(missing_ok=True)
    for name in INSERTION_STAGES[INSERTION_STAGES.index(stage):]:
        (run_dir / f"accepted_{name}.json").unlink(missing_ok=True)


def _run_checked_stage(stage, run_dir, request, feedback, propose, verify):
    checkpoint = run_dir / f"accepted_{stage}.json"
    if checkpoint.is_file():
        _debug_print(f"Insertion {stage}: using accepted checkpoint")
        return json.loads(checkpoint.read_text(encoding="utf-8"))
    reason = feedback or ""
    previous = None
    bounds_path = run_dir / "scale_bounds.json"
    scale_bounds = {}
    if stage == "scale" and bounds_path.is_file():
        scale_bounds = json.loads(bounds_path.read_text(encoding="utf-8"))
        reason = scale_bounds["reason"]
    attempt_root = run_dir / stage
    attempt_root.mkdir(exist_ok=True)
    first_attempt = len(list(attempt_root.glob("attempt_*"))) + 1
    for attempt in range(first_attempt, first_attempt + STAGE_ATTEMPTS):
        out = attempt_root / f"attempt_{attempt:02d}"
        out.mkdir()
        stage_request = _stage_request(request, stage, reason)
        try:
            if scale_bounds:
                candidate = propose(stage_request, out, previous, scale_bounds=scale_bounds)
            else:
                candidate = propose(stage_request, out, previous)
        except InsertionStageError as exc:
            if exc.stage != stage:
                raise
            verdict = {"is_correct": False, "reason": str(exc)}
        else:
            verdict = verify(candidate, stage_request)
            if verdict["is_correct"]:
                _write_stage_json(checkpoint, candidate)
            elif stage == "anchor":
                _write_stage_json(out / "rejected_point.json", candidate["point"])
            elif stage == "scale" and verdict.get("size_feedback") in ("too_small", "too_large"):
                scale_bounds = _update_scale_bounds(scale_bounds, candidate["scale"], verdict)
                _write_stage_json(bounds_path, scale_bounds)
                _debug_print("Scale bounds:", scale_bounds)
            previous = candidate
        _write_stage_json(out / "verdict.json", verdict)
        _debug_print(f"Insertion {stage} verification (attempt {attempt}): {verdict}")
        if verdict["is_correct"]:
            return candidate
        restart_anchor = stage == "voxel" and verdict.get("retry_stage") == "anchor"
        target = verdict.get("target_region") if stage == "anchor" or restart_anchor else None
        reason = verdict["reason"]
        if isinstance(target, str) and target.strip():
            reason = f"Target attachment region: {target.strip()}"
        if restart_anchor:
            saved_anchor = run_dir / "accepted_anchor.json"
            anchor = json.loads(saved_anchor.read_text(encoding="utf-8"))
            _write_stage_json(out / "rejected_anchor.json", anchor["point"])
            _invalidate_insertion_stages(run_dir, "anchor")
            _debug_print(f"Insertion voxel: returning to anchor search. {reason}")
            raise InsertionStageError("anchor", reason, run_dir)
    raise InsertionStageError(stage, reason, run_dir)


STAGE_CRITERIA = {
    "anchor": ("The red marker is an approximate surface contact point for a component that will be "
               "inserted later. Judge the intended region and side from the request and compare the "
               "marked views together. Accept any plausible starting point in the requested region or "
               "near its boundary if a small local adjustment could seat the component there. For a "
               "broad side request, nearby landmarks are guides, not exact targets. When a particular "
               "part is explicitly requested, a point at its edge or immediately next to it can pass "
               "if attachment to that part is plausible. Accept when the views are ambiguous but the "
               "region is plausible. Reject only a clearly wrong side, surface, or region that would "
               "require a substantial relocation. When rejecting, identify the marker's current region "
               "and give a concrete target region relative to a visible landmark, such as 'on the lower "
               "flank just below the front edge of the wing'. Use landmarks appropriate to the object. "
               "A side name alone is not a target region. Avoid directions relative to the image. "
               "Leave precise contact, size, and orientation to later stages."),
    "voxel": ("The red marker is the approved contact point. The cyan points show a coarse 3D starting "
              "volume for fitting the component. Accept a plausible volume near the anchor on the intended "
              "side, with enough room for the component. Reject only a clear gross error: the volume misses "
              "the anchor region, lies predominantly on the wrong side, or is plainly too small or too large "
              "to initialize fitting. Scale, rotation and translation will refine the result. Allow some "
              "spillover and apparent overlap with nearby geometry in individual views. Projection overlap "
              "alone is insufficient evidence of misplaced volume. Use multiple views to confirm a gross "
              "error and accept plausible placements when the views are ambiguous. Check the red marker "
              "independently of the cyan volume. A marker on the requested lateral half can still sit "
              "on the front or underside instead of the requested surface."),
    "scale": ("Accept plausible component proportions relative to the base and the request. Reject a "
              "clear size mismatch. Ignore orientation, position, gaps and overlap."),
    "rotation": ("Accept a plausible orientation that satisfies the requested direction. Reject a "
                 "clear facing or tilt error. Ignore size, position, gaps and overlap."),
    "translation": ("Judge whether the component sits in the requested region with scale and rotation "
                    "fixed. Accept a plausible placement with a small visible gap, a small contact patch, "
                    "or shallow overlap. Exact surface contact is optional unless the user expressly "
                    "requires it. If contact is ambiguous but the part is close to the intended region, "
                    "accept. Reject for separation only if a substantial gap is visible in multiple "
                    "views and makes the component look clearly displaced from the intended region. "
                    "Also reject deep burial or clear misplacement. On rejection explain which way to "
                    "move the component."),
}


def _update_scale_bounds(bounds, scale, verdict):
    lower, upper = bounds.get("lower"), bounds.get("upper")
    if verdict["size_feedback"] == "too_small":
        lower = scale if lower is None else max(lower, scale)
    else:
        upper = scale if upper is None else min(upper, scale)
    if lower is not None and upper is not None and lower >= upper:
        _debug_print("Conflicting scale feedback. Keeping the newest limit.")
        lower, upper = (scale, None) if verdict["size_feedback"] == "too_small" else (None, scale)
    return {"lower": lower, "upper": upper, "reason": verdict["reason"]}


def _verify_insertion_stage(stage, request, images, image_roles):
    properties = {"is_correct": {"type": "boolean"}, "reason": {"type": "string"}}
    extra_instruction = ""
    if stage == "anchor":
        properties["target_region"] = {"type": "string"}
        extra_instruction = (" On rejection, return target_region as a short, positive description of "
                             "where to place the new point, tied to a visible landmark. Put the "
                             "explanation of the mistake in reason. On acceptance return an empty target_region.")
    elif stage == "voxel":
        properties["retry_stage"] = {"type": "string", "enum": ["none", "voxel", "anchor"]}
        properties["target_region"] = {"type": "string"}
        extra_instruction = (" On acceptance use retry_stage=none. If the red point itself is clearly "
                             "on the wrong surface and must move before a box can work, return "
                             "retry_stage=anchor and name the desired contact region relative to a "
                             "visible landmark in target_region. If the point is usable or its location "
                             "is ambiguous and only the volume is wrong, use retry_stage=voxel. Leave "
                             "target_region empty for none or voxel.")
    elif stage == "scale":
        properties["size_feedback"] = {"type": "string",
                                       "enum": ["too_small", "too_large", "unclear"]}
        extra_instruction = (" Also return size_feedback as too_small or too_large only when you "
                             "reject for that clear size mismatch. Otherwise return unclear.")
    response = timed_chat(
        ollama.Client(host=OLLAMA_HOST, timeout=VERIFICATION_TIMEOUT),
        label=f"{stage} verification", debug=debug,
        model=VERIFICATION_MODEL or FITTING_MODEL,
        messages=[
            {"role": "system", "content": (
                f"Verify one stage of a 3D insertion. {STAGE_CRITERIA[stage]} "
                "Accept plausible fits with minor imperfections. Reject only a clear, material problem "
                "within this stage. On rejection give one concrete "
                "correction for this stage. Return JSON with is_correct (boolean) and reason (string)."
                + extra_instruction
            )},
            {"role": "user", "content": f"{request}\nImages in order: {image_roles}", "images": images},
        ],
        format={"type": "object", "properties": properties, "required": list(properties)},
        think=False, options={"temperature": 0.0, "num_ctx": VERIFICATION_NUM_CTX,
                              "num_predict": TRANSFORM_NUM_PREDICT},
        **({"keep_alive": VERIFICATION_KEEP_ALIVE} if VERIFICATION_KEEP_ALIVE is not None else {}),
    )
    verdict = json.loads(response["message"]["content"])
    if not isinstance(verdict, dict) or type(verdict.get("is_correct")) is not bool \
            or not isinstance(verdict.get("reason"), str) \
            or not verdict["reason"].strip():
        raise ValueError(f"Invalid {stage} verification response: {verdict!r}")
    return verdict


def _verify_fitting_candidate(stage, request, candidate, before_views, scale_context=None):
    if stage == "scale":
        base, component, front, anchor, output_dir = scale_context
        part = _transform_object_mesh(component, candidate["scale"], np.asarray(candidate["rotation"]),
                                      np.asarray(candidate["translation"]))
        lower = np.minimum(base.bounds[0], part.bounds[0])
        upper = np.maximum(base.bounds[1], part.bounds[1])
        center = (lower + upper) / 2
        extent = float(np.linalg.norm(upper - lower))
        up = np.array([0., 1., 0.])
        side = np.cross(up, front)
        if np.dot(anchor - base.bounds.mean(axis=0), side) < 0:
            side = -side
        views = [{"eye_pos": center + extent * (front_weight * front + side_weight * side + 0.2 * up),
                  "up": up, "camera_frame": (center, extent)}
                 for front_weight, side_weight in ((1.0, 0.45), (0.45, 1.0))]
        images = _render_scene_views_with_object(base, part, views, output_dir,
                                                 image_size=FITTING_IMAGE_SIZE, frame_scale=1.05)
        return _verify_insertion_stage(stage, request, images,
                                      "two full-scene views of the same candidate")
    labels = ", ".join(f"view {index + 1}" for index, _ in before_views)
    references = [path for _, path in before_views]
    roles = "candidate collage"
    if references:
        roles += f", then original-mesh reference images matching {labels}"
    return _verify_insertion_stage(stage, request, [candidate["collage_path"], *references], roles)


def _search_fitting_stage(stage, search_options, candidate, request, out, *, anchor_normal,
                          object_front, extent, scale_bounds=None):
    args = dict(
        **search_options, base_rotation=np.asarray(candidate["rotation"]),
        base_translation=np.asarray(candidate["translation"]), user_prompt=request, output_root=str(out),
    )
    if stage == "scale":
        history = _run_scale_search(
            **args, init_scale=candidate["scale"], n_iterations=1 if scale_bounds else N_SCALE_ITERATIONS,
            n_candidates=N_SCALE_CANDIDATES, initial_radius=INITIAL_SCALE_RADIUS,
            scale_bounds=scale_bounds,
        )
    elif stage == "rotation":
        history = _run_rotation_search(
            **args, best_scale=candidate["scale"], n_iterations=N_ROTATION_ITERATIONS,
            initial_angle_step=INITIAL_ANGLE_STEP,
        )
    else:
        history = _run_translation_search(
            **args, best_scale=candidate["scale"], anchor_normal=anchor_normal, object_front=object_front,
            n_iterations=N_TRANSLATION_ITERATIONS, initial_step=extent * INITIAL_TRANSLATION_RATIO,
        )
    _write_stage_json(out / "history.json", history)
    return history[-1]["selected_candidate"]


def get_cached_front_view(mesh_path: str, decision_server: str | None = None) -> int | None:
    """Return the front view chosen for this base mesh, including failed insertions."""
    return _FRONT_VIEW_CACHE.get((str(Path(mesh_path).expanduser().resolve()), decision_server, camera_profile()))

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
        feedback: dict[str, str] | str | None = None,
        reference_model_path: str | None = None,
        removed_part_name: str | None = None,
        removed_part_bounds: list[list[float]] | None = None,
        checkpoint_path: str | None = None,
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
        feedback: Verifier corrections keyed by stage. A legacy string applies to translation.
        reference_model_path: Original input mesh for matched reference views.
        removed_part_name: Name of the part being replaced.
        removed_part_bounds: World-space bounds of the deleted selection.
        checkpoint_path: Existing run directory for retrying from the earliest rejected stage.

    Returns:
        Absolute path to the exported combined GLB scene.
    """
    initial_path = Path(initial_model_path).expanduser().resolve()
    component_path = Path(object_to_add_path).expanduser().resolve()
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
    if isinstance(feedback, str):
        feedback = {"translation": feedback.strip()} if feedback.strip() else {}
    feedback = feedback or {}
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
        "decision_server_url": DECISION_SERVER_URL,
        "decision_server_model": DECISION_SERVER_MODEL if DECISION_SERVER_URL else None,
        "camera_profile": camera_profile(),
        "front_view": front_view,
        "reference_model_path": reference_model_path,
        "removed_part_name": removed_part_name,
        "removed_part_bounds": removed_part_bounds,
        "feedback": feedback,
    }
    if checkpoint_path:
        run_dir = Path(checkpoint_path).resolve()
        saved = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        identity = ("initial_model_path", "object_to_add_path", "directions", "placement_prompt",
                    "component_name", "reference_model_path", "removed_part_name", "removed_part_bounds")
        if any(saved[key] != config_snapshot[key] for key in identity):
            raise ValueError("Insertion checkpoint belongs to a different edit")
        if saved.get("camera_profile", "fibonacci") != config_snapshot["camera_profile"]:
            raise ValueError("Insertion checkpoint uses a different camera profile")
        if front_view is None:
            front_view = saved.get("front_view")
            config_snapshot["front_view"] = front_view
        first_failed = next((stage for stage in INSERTION_STAGES if feedback.get(stage)), None)
        if first_failed:
            _invalidate_insertion_stages(run_dir, first_failed)
    else:
        run_dir = (OUTPUT_ROOT / f"{initial_path.stem}_{datetime.now():%Y%m%d_%H%M%S_%f}").resolve()
        run_dir.mkdir(parents=True, exist_ok=False)
    _write_stage_json(run_dir / "config.json", config_snapshot)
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

    reference_scene = None
    if reference_model_path:
        reference_path = Path(reference_model_path).expanduser().resolve()
        reference_scene = base_scene if reference_path == initial_path else _load_scene(reference_path)
    prepared_path = run_dir / "prepared_views.json"
    if prepared_path.is_file():
        prepared = json.loads(prepared_path.read_text(encoding="utf-8"))
        rendered_info = [(np.asarray(eye), path) for eye, path in prepared["base"]]
        rendered_new_object_info = [(np.asarray(eye), path) for eye, path in prepared["component"]]
        reference_views = dict(enumerate(prepared["reference"]))
        reference_grid_path = Path(prepared["reference_grid"])
    else:
        rendered_info = timed_render(
            render_n_views, base_o3d, label="Current mesh views", debug=debug, n_views=N_BASE_VIEWS, output_dir=str(run_dir / "base_views"),
            width=BASE_IMAGE_SIZE, height=BASE_IMAGE_SIZE, frame_scale=FRAME_SCALE,
            is_objaverse_model=False
        )
        rendered_new_object_info = timed_render(
            render_n_views, part_o3d, label="Component views", debug=debug, n_views=N_PART_VIEWS, output_dir=str(run_dir / "component_views"),
            width=BASE_IMAGE_SIZE, height=BASE_IMAGE_SIZE, frame_scale=PART_FRAME_SCALE,
            is_objaverse_model=False
        )
        views_grid_path = run_dir / "base_views_grid.png"
        reference_grid_path = views_grid_path
        reference_views = {}
        if reference_model_path:
            if reference_path == initial_path and not REMOVE_BASE_PLATFORM:
                before = rendered_info
            else:
                camera_views = _rendered_info_to_views(base_o3d, rendered_info)
                before = timed_render(
                    render_n_views, reference_scene, label="Original mesh views", debug=debug, views=camera_views, output_dir=str(run_dir / "before_views"),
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

        _write_stage_json(prepared_path, {
            "base": rendered_info, "component": rendered_new_object_info,
            "reference": list(reference_views.values()), "reference_grid": str(reference_grid_path),
        })

    # 2. Semantic front, object-centric axes, relevant cameras.
    _log_stage("2 / 8 | Semantic orientation and relevant views")
    if front_view is None:
        front_view = get_cached_front_view(str(initial_path), DECISION_SERVER_URL)
    orientation = _estimate_object_orientation(
        base_mesh_fit, rendered_info,
        grid_path=str(reference_grid_path),
        ollama_host=OLLAMA_HOST, model_name=MODEL_NAME, front_view=front_view
    )
    front_view = orientation["front_view_idx"] + 1
    _FRONT_VIEW_CACHE[(str(initial_path), DECISION_SERVER_URL, camera_profile())] = front_view
    config_snapshot["front_view"] = front_view
    _write_stage_json(run_dir / "config.json", config_snapshot)
    classified_views = _classify_views(rendered_info, orientation)
    selected_views = _select_relevant_views(classified_views, directions,
                                            threshold=VIEW_THRESHOLD, max_views=MAX_ANCHOR_VIEWS)
    _debug_print("Front view:", orientation["front_view_idx"] + 1)
    _debug_print("Relevant views:", [i + 1 for i in selected_views])
    if not selected_views:
        raise ValueError("No surface anchor found: no relevant camera views for attachment")

    # 3. Predict attachment points; select a real surface sample from the largest cluster.
    _log_stage("3 / 8 | Attachment point prediction")
    def grounding_evidence(out, point, normal, voxels=None):
        camera_directions = [_normalize(np.asarray(eye) - point) for eye, _ in rendered_info]
        facing = [float(np.dot(direction, normal)) for direction in camera_directions]
        first = int(np.argmax(facing))
        visible = [i for i, score in enumerate(facing) if i != first and score > 0.3]
        indices = [first]
        if visible:
            indices.append(min(visible, key=lambda i: np.dot(camera_directions[first], camera_directions[i])))
        relevant_primary = False
        if voxels is None:
            indices, relevant_primary = _anchor_review_views(
                base_o3d, point, rendered_info, selected_views, base_center, base_extent, first,
            )
        else:
            outward = [_normalize(np.asarray(eye) - base_center) for eye, _ in rendered_info]
            side = orientation["left"]
            if np.dot(point - base_center, side) < 0:
                side = -side
            profile = int(np.argmax(np.asarray(outward) @ side))
            indices = list(dict.fromkeys((profile, orientation["front_view_idx"], *indices)))
        images, roles = [], []
        for i in indices:
            eye = rendered_info[i][0]
            preview = _render_grounding_diagnostic(
                base_mesh_fit, point, eye, _auto_camera_up(base_center, eye),
                out / f"view_{i + 1:02d}.png", anchor_normal=normal, voxel_points=voxels,
                image_size=DIAGNOSTIC_SIZE, frame_scale=FRAME_SCALE, marker_radius_ratio=MARKER_RADIUS_RATIO,
            )
            images.append(preview)
            camera_label = f"camera {i + 1}"
            if voxels is None and i == indices[0] and relevant_primary:
                camera_label += " (primary relevant view)"
            if voxels is not None:
                if i == profile:
                    camera_label += " (profile on the marker's side)"
                elif i == orientation["front_view_idx"]:
                    camera_label += " (front view)"
            roles.append(f"current mesh with markers, {camera_label}")
            if i in reference_views and (voxels is not None or reference_scene is not base_scene):
                images.append(reference_views[i])
                roles.append(f"original mesh, {camera_label}")
        if voxels is not None:
            images.append(rendered_new_object_info[0][1])
            roles.append("standalone component")
        if debug and SHOW_PREVIEWS:
            _show_image(images[0], PREVIEW_SIZE)
        return images, ", ".join(roles)

    def verify_grounding(stage, candidate, stage_request):
        verification_request = stage_request
        if stage == "anchor":
            half = _anchor_lateral_half(candidate["point"], base_center, orientation["left"], base_extent)
            side_verdict = _anchor_side_verdict(half, directions)
            if side_verdict is not None:
                return side_verdict
            verification_request = _anchor_verification_request(request, half)
            front_alignment = float(np.dot(candidate["normal"], orientation["front"]))
            side_alignment = abs(float(np.dot(candidate["normal"], orientation["left"])))
            if front_alignment > max(0.65, side_alignment):
                verification_request += ("\nThe local surface at the marker faces predominantly "
                                         "forward. Use the images to check that this surface matches "
                                         "the requested attachment region.")
        return _verify_insertion_stage(stage, verification_request, candidate["images"], candidate["image_roles"])

    def propose_anchor(stage_request, out, previous):
        if len({"left", "right"}.intersection(directions)) == 1:
            stage_request += (
                "\nImage 1 already shows the intended attachment side facing the camera. "
                "Place the contact point on the visible surface of that flank. Use visible "
                "landmarks to locate the requested position on the flank, including how far "
                "forward or back and how high or low it should be."
            )
        _debug_print(f"Anchor request ({out.name}):\n{stage_request}")
        anchor_points, anchor_normals = [], []
        for i in selected_views:
            eye_pos, view_path = rendered_info[i]
            point_2d = _generate_attachment_point(
                ollama_host=OLLAMA_HOST, image_path=view_path,
                rendered_new_object_info=rendered_new_object_info,
                user_prompt=stage_request, model_name=MODEL_NAME, before_image=reference_views.get(i),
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
        rejected_paths = [
            *sorted((run_dir / "anchor").glob("attempt_*/rejected_point.json")),
            *sorted((run_dir / "voxel").glob("attempt_*/rejected_anchor.json")),
        ]
        if len(anchor_points) and rejected_paths:
            rejected = np.asarray([json.loads(path.read_text(encoding="utf-8")) for path in rejected_paths])
            distances = np.linalg.norm(anchor_points[:, None] - rejected[None, :], axis=2)
            keep = (distances >= 0.06 * base_extent).all(axis=1)
            if not keep.any():
                correction = stage_request.partition("\nVerifier correction for anchor only: ")[2]
                raise InsertionStageError(
                    "anchor", correction or "Choose a new contact point on the requested side.", run_dir,
                )
            _debug_print(f"Anchors outside rejected areas: {keep.sum()}/{len(keep)}")
            anchor_points, anchor_normals = anchor_points[keep], anchor_normals[keep]
        if removed_part_bounds is not None and len(anchor_points):
            bounds = np.asarray(removed_part_bounds, dtype=float)
            if bounds.shape != (2, 3) or not np.isfinite(bounds).all() or np.any(bounds[0] > bounds[1]):
                raise ValueError("Invalid bounds for the removed part")
            margin = base_extent * 0.06
            nearby = np.all((anchor_points >= bounds[0] - margin)
                            & (anchor_points <= bounds[1] + margin), axis=1)
            if not nearby.any():
                raise InsertionStageError("anchor", "All predictions missed the removed part's region", run_dir)
            _debug_print(f"Anchors near removed part: {nearby.sum()}/{len(nearby)}")
            anchor_points, anchor_normals = anchor_points[nearby], anchor_normals[nearby]
        try:
            anchor_point, anchor_normal = _select_anchor_cluster(
                anchor_points, anchor_normals, base_extent, ANCHOR_CLUSTER_RADIUS, ANCHOR_MIN_SAMPLES
            )
        except ValueError as exc:
            if not str(exc).startswith("No surface anchor found:"):
                raise
            raise InsertionStageError("anchor", str(exc), run_dir) from exc
        if np.linalg.norm(anchor_normal) < 1e-8:
            raise InsertionStageError("anchor", "Choose a point on a valid mesh surface", run_dir)
        _debug_print("Anchor:", anchor_point, "Normal:", anchor_normal)
        images, roles = grounding_evidence(out, anchor_point, anchor_normal)
        return {"point": anchor_point, "normal": anchor_normal, "images": images, "image_roles": roles}

    anchor = _run_checked_stage(
        "anchor", run_dir, request, feedback.get("anchor"), propose_anchor,
        lambda candidate, prompt: verify_grounding("anchor", candidate, prompt),
    )
    anchor_point, anchor_normal = np.asarray(anchor["point"]), np.asarray(anchor["normal"])

    # 4–5. Predict view boxes, vote in 3D, and verify the resulting volume.
    _log_stage("4–5 / 8 | Bounding boxes and voxel voting")
    def propose_voxel(stage_request, out, previous):
        anchor_rendered_info = timed_render(
            _rerender_scene_with_anchor, label="Anchor-marked views", debug=debug,
            mesh=base_mesh_fit, anchor_point=anchor_point, anchor_normal=anchor_normal,
            rendered_info=rendered_info,
            output_dir=str(out / "anchor_views"), width=BASE_IMAGE_SIZE, height=BASE_IMAGE_SIZE,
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
                anchor_2d=anchor_2d, user_prompt=stage_request, model_name=MODEL_NAME,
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
        if not any(result["is_found"] and result["bbox_2d"] is not None for result in relative_bbox_results):
            raise InsertionStageError("voxel", "No usable view box. Bound the intended volume around the visible anchor.", run_dir)
        relative_voxel_scores = _vote_for_voxels(
            voxel_points, relative_bbox_results, render_center, render_extent,
            width=BASE_IMAGE_SIZE, height=BASE_IMAGE_SIZE, frame_scale=FRAME_SCALE
        )
        selected_voxels = voxel_points[relative_voxel_scores >= VOXEL_THRESHOLD]
        if len(selected_voxels) == 0:
            raise InsertionStageError("voxel", "The view boxes disagree. Draw consistent bounds around the intended volume.", run_dir)
        _debug_print(f"Selected voxels: {len(selected_voxels)} / {len(voxel_points)}")
        fitting_views = _select_fitting_views(
            relative_bbox_results, selected_views, rendered_info, base_center, orientation["front"],
            n_views=N_FITTING_VIEWS
        )
        if not fitting_views:
            raise InsertionStageError("voxel", "No relevant view has a usable insertion bounding box", run_dir)
        voxel_margin = voxel_size / 2.0
        bounds = np.array([selected_voxels.min(axis=0) - voxel_margin,
                           selected_voxels.max(axis=0) + voxel_margin])
        np.savez_compressed(out / "grounding.npz", anchor_point=anchor_point, anchor_normal=anchor_normal,
                            selected_voxels=selected_voxels, voxel_size=voxel_size)
        images, roles = grounding_evidence(out, anchor_point, anchor_normal, selected_voxels)
        return {"bounds": bounds, "fitting_views": fitting_views, "images": images, "image_roles": roles,
                "grounding_path": str(out / "grounding.npz")}

    voxel = _run_checked_stage(
        "voxel", run_dir, request, feedback.get("voxel"), propose_voxel,
        lambda candidate, prompt: verify_grounding("voxel", candidate, prompt),
    )
    fitting_views = voxel["fitting_views"]
    voxel_bounds = np.asarray(voxel["bounds"])
    _debug_print(f"Fitting primary view: {fitting_views[0]['view_idx'] + 1}; "
                 f"side azimuths (degrees): {[v['azimuth_deg'] for v in fitting_views[1:]]}")
    init_scale, base_rotation, base_translation = _initialize_scale_transform(
        base_mesh_fit, new_object_mesh_fit, voxel_bounds, anchor_point, anchor_normal,
        penetration_ratio=PENETRATION_RATIO
    )
    _debug_print("Initial scale (unrotated voxel fit):", init_scale)

    _frame_fitting_closeups(fitting_views, base_center, base_extent, anchor_point, voxel_bounds)

    # Render before/candidate pairs using the fitting cameras and projection.
    comparison_before_views, comparison_indices = [], []
    if reference_scene is not None:
        comparison_indices = list(range(1, len(fitting_views)))[:2] or [0]
        comparison_cameras = {
            f"view_{index + 1:02d}": (fitting_views[index]["eye_pos"], fitting_views[index]["up"])
            for index in comparison_indices
        }
        reference_frame = fitting_views[comparison_indices[0]].get("camera_frame", (base_center, base_extent))
        comparison_file = Path(voxel["grounding_path"]).with_name("comparison_views.json")
        if comparison_file.is_file():
            comparison_before_views = json.loads(comparison_file.read_text(encoding="utf-8"))
        else:
            comparison_before_views = [path for _, path in timed_render(
                render_n_views, reference_scene, label="Matched original views", debug=debug, views=comparison_cameras,
                output_dir=str(comparison_file.parent / "before_fitting_views"),
                width=FITTING_IMAGE_SIZE, height=FITTING_IMAGE_SIZE, frame_scale=FITTING_FRAME_SCALE,
                is_objaverse_model=False, camera_frame=reference_frame,
            )]
            _write_stage_json(comparison_file, comparison_before_views)
    comparison_images = list(zip(comparison_indices, comparison_before_views))

    # Shared fitting settings: all stages see the same cameras and image layout.
    search_options = dict(ollama_host=OLLAMA_HOST, model_name=FITTING_MODEL, mode=SELECTION_MODE,
                          image_size=FITTING_IMAGE_SIZE, frame_scale=FITTING_FRAME_SCALE,
                          show_intermediate=debug and SHOW_PREVIEWS, preview_size=PREVIEW_SIZE,
                          save_candidate_grids=debug, before_views=comparison_images)

    search_base = dict(base_mesh=base_mesh_fit, new_object_mesh=new_object_mesh_fit,
                       fitting_views=fitting_views, anchor_point=anchor_point, **search_options)
    initial = {"scale": init_scale, "rotation": base_rotation, "translation": base_translation}

    # 6–8. Each accepted transform becomes the fixed input to the next stage.
    selected = initial
    for stage in INSERTION_STAGES[2:]:
        _log_stage(f"{INSERTION_STAGES.index(stage) + 4} / 8 | {stage.capitalize()} search")
        def propose_fit(stage_request, out, previous, *, scale_bounds=None):
            return _search_fitting_stage(
                stage, search_base, selected if scale_bounds else previous or selected, stage_request, out,
                anchor_normal=anchor_normal, object_front=orientation["front"], extent=base_extent,
                scale_bounds=scale_bounds,
            )

        selected = _run_checked_stage(
            stage, run_dir, request, feedback.get(stage), propose_fit,
            lambda candidate, _: _verify_fitting_candidate(
                stage, request, candidate, comparison_images,
                scale_context=(base_mesh_fit, new_object_mesh_fit, orientation["front"], anchor_point,
                               Path(candidate["collage_path"]).parent / "scale_verifier_views"),
            ),
        )
    final_scale = selected["scale"]
    final_rotation = np.asarray(selected["rotation"])
    final_translation = np.asarray(selected["translation"])
    final_inserted_mesh = _transform_object_mesh(new_object_mesh_fit, final_scale, final_rotation, final_translation)
    expected_vertices = new_object_mesh_fit.vertices @ final_rotation.T * final_scale + final_translation
    assert np.allclose(final_inserted_mesh.vertices, expected_vertices), "Final transform differs from VLM selection"
    del expected_vertices
    final_transform = np.eye(4)
    final_transform[:3, :3] = final_scale * final_rotation
    final_transform[:3, 3] = final_translation
    final_scene = _assemble_scene(base_scene, component_scene, final_transform,
                                  base_fallback=base_mesh_fit if REMOVE_BASE_PLATFORM else None)

    (run_dir / "final_transform.json").write_text(json.dumps({
        "scale": float(final_scale), "rotation": final_rotation.tolist(),
        "translation": final_translation.tolist(), "matrix": final_transform.tolist()
    }, indent=2), encoding="utf-8")
    final_scene.export(str(run_dir / "final_edited_object.glb"))
    final_view_paths = selected["view_paths"]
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
                                   "checkpoint_path": str(run_dir),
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

Predict the center of the contact area on the base object's surface in Image 1.
Image 1 was selected from cameras that face the requested object-relative
directions. For a left-side request the camera is on the object's left side;
for a right-side request it is on the object's right side. Combined directions
can give an oblique view. Use this camera context to identify the relevant
visible surface and use landmarks to locate the specific attachment region.
The requested side is relative to the object; its location within the image
can vary by camera. Choose a surface point that satisfies all requested
directions.

On a retry, apply the verifier's correction before choosing the point. If it
names a landmark, locate it in Image 1 and use the specified region near it.
If it says the previous point was on the opposite side, use the requested-side
camera context and the object's visible landmarks to locate the correct surface.
A relevant camera can still show adjacent surfaces or miss the exact attachment
region. If the intended surface is hidden or ambiguous, return is_found=false
and point_2d=null.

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
Ignore orientation, position, gaps and overlap when comparing candidates.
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
judge the rotation. Ignore relative size, position, gaps and overlap.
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
        messages = [{"role": "system", "content": FRONT_VIEW_SELECTION_SYSTEM_PROMPT},
                    {"role": "user", "content": "Identify the most frontal view.",
                     "images": [str(grid_path)]}]
        for attempt in range(2):
            response = _decision_chat(
                ollama_host, label="Front view", model=model_name, messages=messages, format="json", think=False,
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
    if debug and not DECISION_SERVER_URL:
        _debug_print("3 / 8 | Attachment point | Ollama request:",
                     json.dumps(request, ensure_ascii=False, indent=2), flush=True)
    response = _decision_chat(ollama_host, label="Anchor", **request)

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


def _anchor_review_views(mesh, point, rendered_info, relevant, center, extent, fallback):
    """Choose one task-relevant camera and up to two distinct, visible views."""
    eyes = np.asarray([eye for eye, _ in rendered_info])
    camera_axes = eyes - center
    camera_axes /= np.linalg.norm(camera_axes, axis=1, keepdims=True)
    depths = np.einsum("ij,ij->i", eyes - point, camera_axes)
    origins = point + depths[:, None] * camera_axes
    rays = o3d.core.Tensor(np.column_stack((origins, -camera_axes)), dtype=o3d.core.Dtype.Float32)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    hit_depths = scene.cast_rays(rays)["t_hit"].numpy()
    visible = np.flatnonzero((depths > 0) & (np.abs(hit_depths - depths) <= 0.005 * extent))
    primary = next((index for index in relevant if index in visible), None)
    relevant_primary = primary is not None
    if primary is None:
        primary = max(visible, key=lambda index: np.dot(camera_axes[index], camera_axes[fallback]),
                      default=fallback)
    selected = [primary]
    remaining = [index for index in visible if index != primary]
    while remaining and len(selected) < 3:
        similarities = camera_axes[remaining] @ camera_axes[selected].T
        best = int(np.argmin(similarities.max(axis=1)))
        # Skip redundant views within 20 degrees of a camera already selected.
        if similarities[best].max() > np.cos(np.deg2rad(20)):
            break
        selected.append(remaining.pop(best))
    return selected, relevant_primary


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
    if debug and not DECISION_SERVER_URL:
        _debug_print("4 / 8 | Insertion bounding box | Ollama request:",
                     json.dumps(request, ensure_ascii=False, indent=2), flush=True)
    response = _decision_chat(ollama_host, label="Bounding box", **request)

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
    """Keep the first grounded view and add front/profile or wider azimuth coverage."""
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
    # With a three-view budget keep a true profile alongside the front close-up.
    azimuths = [0.0, 90.0] if n_views == 3 else np.linspace(0.0, 360.0, n_views - 1, endpoint=False)
    for azimuth_deg in azimuths:
        azimuth = np.deg2rad(azimuth_deg)
        horizontal = np.cos(azimuth) * object_front + np.sin(azimuth) * side
        direction = np.cos(elevation) * horizontal + np.sin(elevation) * up
        views.append({"azimuth_deg": float(azimuth_deg),
                      "eye_pos": center + radius * direction, "up": up})
    return views


def _frame_fitting_closeups(views, base_center, base_extent, anchor_point, voxel_bounds):
    """Keep the overview and lock the remaining cameras to the attachment region."""
    lower = np.minimum(voxel_bounds[0], anchor_point)
    upper = np.maximum(voxel_bounds[1], anchor_point)
    focus_center = (lower + upper) / 2.0
    focus_extent = float(np.clip((upper - lower).max(), base_extent * 0.30, base_extent))
    for view in views[1:]:
        # Preserve its direction while moving the orthographic frame onto the edit.
        view["eye_pos"] = focus_center + (view["eye_pos"] - base_center)
        view["camera_frame"] = (focus_center, focus_extent)


def _initialize_scale_transform(
        base_mesh,
        new_object_mesh,
        voxel_bounds,
        anchor_point,
        anchor_normal,
        penetration_ratio=0.08
):
    """Fit the unrotated component uniformly to the voxel bounds and seat it at the anchor."""
    base_mesh = _ensure_trimesh(base_mesh)
    obj_mesh = _ensure_trimesh(new_object_mesh)
    voxel_extent = voxel_bounds[1] - voxel_bounds[0]
    voxel_center = voxel_bounds.mean(axis=0)

    obj_extent = obj_mesh.extents
    nonzero_axes = obj_extent > 0.0
    init_scale = float(np.min(voxel_extent[nonzero_axes] / obj_extent[nonzero_axes]))
    base_rotation = np.eye(3)
    verts = obj_mesh.vertices * init_scale
    obj_center = obj_mesh.bounds.mean(axis=0) * init_scale

    normal = _normalize(anchor_normal)
    penetration = base_mesh.extents.max() * penetration_ratio
    delta_n = np.dot(anchor_point, normal) - penetration - np.min(verts @ normal)

    delta_tangent = voxel_center - obj_center
    delta_tangent -= np.dot(delta_tangent, normal) * normal
    base_translation = delta_tangent + delta_n * normal

    return init_scale, base_rotation, base_translation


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

            target, frame_extent = view.get("camera_frame", (center, extent))
            half_size = frame_extent * frame_scale / 2.0
            renderer.scene.camera.look_at(target, eye, up)
            renderer.scene.camera.set_projection(
                o3d.visualization.rendering.Camera.Projection.Ortho,
                -half_size, half_size,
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


def _bounded_scale_candidates(bounds, radius, count):
    lower, upper = bounds["lower"], bounds["upper"]
    if lower is None:
        lower = upper / (1.0 + radius)
    if upper is None:
        upper = lower * (1.0 + radius)
    return np.linspace(lower, upper, count + 2)[1:-1].tolist()


def _rotate_candidate(candidate, delta_rotation, anchor_point):
    return {
        "rotation": delta_rotation @ candidate["rotation"],
        "translation": anchor_point + delta_rotation @ (candidate["translation"] - anchor_point),
        "scale": candidate["scale"],
    }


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
    response = _decision_chat(
        ollama_host, label=f"{transformation} candidate selection", model=model_name,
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
        preview_size=480, save_candidate_grids=False, before_views=(), scale_bounds=None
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

        if scale_bounds:
            candidate_scales = _bounded_scale_candidates(scale_bounds, current_radius, n_candidates)
        else:
            candidate_scales = _generate_scale_candidates(current_scale, current_radius, n_candidates)
            if iteration == 0:
                candidate_scales.pop(n_candidates // 2)
        random.shuffle(candidate_scales)
        if iteration == 0 and not scale_bounds:
            candidate_scales.insert(0, init_scale)
        _debug_print("Scale candidates:", candidate_scales)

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

        if iteration == 0 and show_intermediate and not scale_bounds:
            _debug_print("Scale candidate 1: unrotated voxel fit")
            _show_image(collage_paths[0], preview_size)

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
        initial_angle_step=15,
        image_size=512,
        *, ollama_host, model_name, mode="selection", frame_scale=1.8, show_intermediate=True,
        preview_size=480, save_candidate_grids=False, before_views=()
):
    """Compare independent SO(3) samples, then refine the winner locally."""
    history = []
    rng = np.random.default_rng(SEED)
    initial = {"rotation": base_rotation, "translation": base_translation, "scale": best_scale}

    def choose_round(name, candidates, **round_info):
        _debug_print(f"\n=== Rotation {name} ===")
        round_dir = Path(output_root) / name
        round_dir.mkdir(parents=True, exist_ok=True)
        candidates = [dict(candidate, candidate_idx=i)
                      for i, candidate in enumerate(candidates, start=1)]
        for candidate in candidates:
            if "collage_path" in candidate:
                continue
            index = candidate["candidate_idx"]
            transformed = _transform_object_mesh(
                new_object_mesh, candidate["scale"], candidate["rotation"], candidate["translation"]
            )
            view_paths = _render_scene_views_with_object(
                base_mesh, transformed, fitting_views, str(round_dir / f"candidate_{index:02d}"),
                image_size=image_size, frame_scale=frame_scale
            )
            collage_path = str(round_dir / f"candidate_{index:02d}.png")
            _build_candidate_collage(view_paths, collage_path)
            candidate.update(collage_path=collage_path, view_paths=view_paths)

        collage_paths = [candidate["collage_path"] for candidate in candidates]
        grid_path = None
        if save_candidate_grids:
            grid_path = str(round_dir / "all_candidates_grid.png")
            _build_candidates_grid(collage_paths, grid_path, columns=1)
        result = _select_best_transformation_candidate(
            candidate_collage_paths=collage_paths,
            user_prompt=user_prompt, transformation="rotation",
            ollama_host=ollama_host, model_name=model_name, mode=mode, before_views=before_views
        )
        best_index = result["best_candidate"] - 1
        best_candidate = candidates[best_index]
        if debug and show_intermediate:
            alternative = next(i for i in range(len(candidates)) if i != best_index)
            for index in (best_index, alternative):
                label = "selected" if index == best_index else "alternative"
                _debug_print(f"Rotation candidate {index + 1} ({label})")
                _show_image(collage_paths[index], preview_size)

        history.append({
            "phase": name, **round_info, "grid_path": grid_path, "vlm_result": result,
            "candidate_infos": candidates, "selected_candidate": best_candidate,
        })
        return best_candidate

    finalists = [initial]
    for iteration in range(1, n_iterations + 1):
        candidates = []
        for _ in range(4):
            delta = trimesh.transformations.random_rotation_matrix(rand=rng.random(3))[:3, :3]
            candidates.append(_rotate_candidate(initial, delta, anchor_point))
        finalists.append(choose_round(f"random_{iteration:02d}", candidates, iteration=iteration))

    rng.shuffle(finalists)
    best = choose_round("finalists", finalists)
    angle_step = initial_angle_step
    axes = np.eye(3)
    for iteration in range(1, 3):
        for axis_name, axis in zip(("X", "Y", "Z"), axes):
            candidates = [best]
            for angle in (-angle_step, angle_step):
                delta = trimesh.transformations.rotation_matrix(np.deg2rad(angle), axis)[:3, :3]
                candidate = _rotate_candidate(best, delta, anchor_point)
                candidates.append(dict(candidate, angle=angle))
            rng.shuffle(candidates)
            best = choose_round(f"refine_{iteration:02d}_{axis_name}", candidates,
                                iteration=iteration, axis=axis_name, angle_step=angle_step)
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
