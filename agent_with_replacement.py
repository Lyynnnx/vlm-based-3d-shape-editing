"""Experimental agent with an explicit, geometry-seeded REPLACE branch."""

from __future__ import annotations

import json
from copy import deepcopy
from importlib import import_module
from pathlib import Path
from uuid import uuid4

import numpy as np
import open3d as o3d
import trimesh
from langgraph.graph import END, START, StateGraph

import agent as base
from tools.render_profiles import render_survey_views as render_n_views

fitting = import_module("tools.insertion_tool")


class ReplacementState(base.AgentState):
    replacement_job: dict | None
    replacement_fit: dict | None
    replacement_parts: list[dict]


def make_initial_state(mesh_path: str, user_prompt: str) -> ReplacementState:
    return {**base.make_initial_state(mesh_path, user_prompt),
            "replacement_job": None, "replacement_fit": None, "replacement_parts": []}


PLAN_PROMPT = """Plan edits to the 3D object in the images.
Return a JSON object with a steps array in execution order.
Use DELETE for removal, INSERT for addition, and a single REPLACE for exchanging
an existing part for a new one. Keep target names short and standalone.
Every step has action, target, instruction, and directions.
DELETE: target is the part to remove; directions is [].
INSERT: target is the part to add; give one or more object-relative directions.
REPLACE: target is the old part and replacement is the standalone name of the
new part. Include placement and orientation in instruction. Give one or more
directions describing where the replacement belongs. Never split a replacement
into a DELETE and an INSERT.
Allowed directions are front, back, left, right, up, and down.
For INSERT, directions select the camera angles used to find the attachment
surface. Encode the side or end of the object in directions. Keep local placement
details such as low on the side or high on the front in instruction.
Use down or up when the requested attachment is on an underside or top surface,
respectively. A low position on a side still calls for a camera viewing that side.
Give identical or mirrored INSERT parts the same target name, such as wheel.
Put their side in directions instead of adding it to the target name.
Use a separate step for each requested part or side. Return at least one step
for an edit request."""


def create_plan_node(state: ReplacementState) -> dict:
    request = state["initial_user_prompt"]
    if state.get("reason_for_plan_remake"):
        request += f"\nReplan for the current model. Previous attempt: {state['reason_for_plan_remake']}"
    messages = [{"role": "system", "content": PLAN_PROMPT},
                {"role": "user", "content": request, "images": state["rendered_views_pathes"]}]
    client = base.ollama.Client(host=base.OLLAMA_HOST)
    last_error = "invalid plan"
    for _ in range(3):
        response = client.chat(
            model=base.PLAN_MODEL_NAME, messages=messages, format="json",
            options={"temperature": 0.1, "num_ctx": base.PLAN_NUM_CTX, "num_predict": 2048},
        )
        content = response["message"]["content"]
        if base.DEBUG:
            print(f"Replacement planner response: {content}")
        try:
            result = json.loads(content)
            steps = result.get("steps") if isinstance(result, dict) else None
            if not isinstance(steps, list) or not steps:
                raise ValueError("Expected a non-empty steps array for the edit request")
            for step in steps:
                _validate_step(step)
        except (ValueError, TypeError) as exc:
            last_error = str(exc)
            messages.extend([{"role": "assistant", "content": content or ""},
                             {"role": "user", "content": f"Correct the plan JSON: {exc}"}])
            continue
        return {"plan": steps, "current_step": steps[0] if steps else None,
                "reason_for_plan_remake": None}
    raise ValueError(f"Replacement planner failed after three attempts: {last_error}")


def _validate_step(step):
    if not isinstance(step, dict) or step.get("action") not in ("DELETE", "INSERT", "REPLACE"):
        raise ValueError(f"Invalid edit action: {step!r}")
    action = step["action"]
    fields = {"action", "target", "instruction", "directions"}
    text_fields = ["target", "instruction"]
    if action == "REPLACE":
        fields.add("replacement")
        text_fields.append("replacement")
    directions = step.get("directions")
    if (set(step) != fields
            or any(not isinstance(step[key], str) or not step[key].strip() for key in text_fields)
            or not isinstance(directions, list)
            or any(not isinstance(item, str) or item not in base.ALLOWED_INSERTION_DIRECTIONS
                   for item in directions)
            or (bool(directions) != (action != "DELETE"))):
        raise ValueError(f"Invalid {action} step: {step!r}")


def begin_replacement_node(state: ReplacementState) -> dict:
    step = state["plan"][0]
    delete = {"action": "DELETE", "target": step["target"], "directions": [],
              "instruction": f"Remove the {step['target']} for replacement."}
    job = {"step": step, "source_mesh_path": state["current_mesh_path"],
           "source_views": state["rendered_info"], "source_front_view": state.get("front_view")}
    return {"replacement_job": job, "plan": [delete, *state["plan"][1:]],
            "current_step": delete}


def _finish_deletion_node(state: ReplacementState) -> dict:
    if state.get("replacement_job") is None:
        return base.finish_deletion_cleanup_node(state)
    context = state["deletion_cleanup_context"]
    job = {**state["replacement_job"], "selection_bounds": context["removed_bounds"]}
    # Let the shared cleanup finish its DELETE, but keep later edits out of its
    # ordinary DELETE-to-INSERT association logic for an explicit replacement.
    updates = base.finish_deletion_cleanup_node({**state, "plan": state["plan"][:1]})
    remaining = state["plan"][1:]
    return {**updates, "replacement_job": job, "plan": remaining,
            "current_step": remaining[0] if remaining else None}


def _removed_surface(source_path: str, cleaned_path: str, selection_bounds) -> trimesh.Trimesh:
    """Extract original surface triangles missing after deletion and cleanup."""
    source = trimesh.load(source_path, force="mesh").subdivide()
    cleaned = trimesh.load(cleaned_path, force="mesh")
    bounds = np.asarray(selection_bounds)
    points = source.triangles_center
    indices = np.flatnonzero(np.all((points >= bounds[0]) & (points <= bounds[1]), axis=1))
    if not len(indices):
        raise ValueError("Replacement selection contains no original faces")

    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(cleaned.vertices.astype(np.float32)),
                        o3d.core.Tensor(cleaned.faces.astype(np.uint32)))
    distances = scene.compute_distance(o3d.core.Tensor(points[indices].astype(np.float32))).numpy()
    # Ignore shallow resurfacing from sealing and smoothing.
    threshold = max(source.extents.max() * 0.01, float(np.quantile(distances, 0.98)) * 0.20)
    removed_indices = indices[distances > threshold]
    if not len(removed_indices):
        raise ValueError("No removed surface found after deletion cleanup")
    return source.submesh([removed_indices], append=True)


def save_removed_part_node(state: ReplacementState) -> dict:
    job = state["replacement_job"]
    step = job["step"]
    removed = _removed_surface(job["source_mesh_path"], state["current_mesh_path"], job["selection_bounds"])
    output_dir = Path(state["current_mesh_path"]).parent / f"replacement_{uuid4().hex[:8]}"
    output_dir.mkdir(parents=True, exist_ok=False)
    path = output_dir / "removed_part.glb"
    removed.export(path)
    bounds = removed.bounds
    artifact = {"part": step["target"], "mesh_path": str(path.resolve()),
                "bounds": bounds.tolist(), "center": bounds.mean(axis=0).tolist()}
    if base.DEBUG:
        print(f"Saved removed {step['target']}: {path}, center: {artifact['center']}")
    insert = {"action": "INSERT", "target": step["replacement"], "replaces": step["target"],
              "instruction": step["instruction"], "directions": step["directions"]}
    return {"replacement_job": {**job, "removed": artifact},
            "replacement_parts": [*state["replacement_parts"], artifact],
            "replacement_context": {"target": step["target"], "bounds": artifact["bounds"],
                                    "insertion_step": insert},
            "plan": [insert, *state["plan"]], "current_step": insert}


def _restore_after_failed_replacement(node):
    def run(state: ReplacementState) -> dict:
        updates = node(state)
        job = state.get("replacement_job")
        if job is None:
            return updates
        views = job["source_views"]
        return {**updates, "replacement_job": None, "replacement_fit": None,
                "replacement_context": None, "new_mesh_path": "",
                "current_mesh_path": job["source_mesh_path"], "front_view": job["source_front_view"],
                "rendered_info": views, "rendered_views_pathes": [path for _, path in views],
                "selection_tool_limit": 0, "selection_feedback": None, "selection_verdict": None,
                "deletion_tool_limit": 0, "deletion_cleanup_context": None,
                "insert_tool_limit": 0, "insertion_feedback": None, "insertion_verdict": None,
                "insertion_checkpoint": None, "insertion_candidate_metadata": None,
                "current_generated_object_path": None}
    return run


def _surface_normal(mesh, target_center):
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(mesh.vertices.astype(np.float32)),
                        o3d.core.Tensor(mesh.faces.astype(np.uint32)))
    points = o3d.core.Tensor(np.asarray([target_center], dtype=np.float32))
    closest = scene.compute_closest_points(points)
    outward = target_center - closest["points"].numpy()[0]
    if np.linalg.norm(outward) <= 1e-8:
        outward = closest["primitive_normals"].numpy()[0]
    return fitting._normalize(outward)


def _pack_candidate(scale, rotation, translation):
    return {"scale": float(scale), "rotation": np.asarray(rotation).tolist(),
            "translation": np.asarray(translation).tolist()}


def _prepare_replacement_fit(state: ReplacementState) -> dict:
    job = state["replacement_job"]
    replacement = job["removed"]
    target_center = np.asarray(replacement["center"])
    bounds = np.asarray(replacement["bounds"])
    model = fitting._load_scene(Path(state["current_mesh_path"]))
    component = fitting._load_scene(Path(state["current_generated_object_path"]))
    body = fitting._ensure_trimesh(model)
    part = fitting._ensure_trimesh(component)
    center = body.bounds.mean(axis=0)
    extent = body.extents.max()
    positive = part.extents > 0
    if extent <= 0 or not positive.any() or not np.any(bounds[1] > bounds[0]):
        raise ValueError("Replacement fitting requires non-degenerate geometry")
    # Use uniform scale and keep the original component orientation.
    target_size = np.maximum(bounds[1] - bounds[0], extent * 0.01)
    scale = np.min(target_size[positive] / part.extents[positive])
    translation = target_center - scale * part.bounds.mean(axis=0)
    output = Path(replacement["mesh_path"]).parent / f"fit_{uuid4().hex[:8]}"
    output.mkdir()
    original = fitting._load_scene(Path(state.get("original_mesh_path") or job["source_mesh_path"]))
    before = render_n_views(
        original, n_views=fitting.N_BASE_VIEWS, output_dir=str(output / "front_reference"),
        width=fitting.BASE_IMAGE_SIZE, height=fitting.BASE_IMAGE_SIZE,
        frame_scale=fitting.FRAME_SCALE, is_objaverse_model=False, camera_frame=(center, extent),
    )
    grid = output / "front_reference.png"
    with fitting._create_views_grid(before) as image:
        image.save(grid)
    orientation = fitting._estimate_object_orientation(
        body, before, grid_path=str(grid), ollama_host=fitting.OLLAMA_HOST,
        model_name=fitting.MODEL_NAME, front_view=state.get("front_view"),
    )
    # Use the known replacement area; this branch skips VLM anchor and voxel estimation.
    primary = orientation["front_view_idx"]
    views = fitting._select_fitting_views(
        [{"view_idx": primary, "is_found": True}], [primary], before, center,
        orientation["front"], n_views=fitting.N_FITTING_VIEWS,
    )
    fitting._frame_fitting_closeups(views, center, extent, target_center, bounds)
    before_indices = list(range(1, len(views)))[:2] or [0]
    cameras = {f"view_{i + 1:02d}": (views[i]["eye_pos"], views[i]["up"]) for i in before_indices}
    frame = views[before_indices[0]].get("camera_frame", (center, extent))
    before_paths = [path for _, path in render_n_views(
        original, views=cameras, output_dir=str(output / "before_fitting_views"),
        width=fitting.FITTING_IMAGE_SIZE, height=fitting.FITTING_IMAGE_SIZE,
        frame_scale=fitting.FITTING_FRAME_SCALE, is_objaverse_model=False, camera_frame=frame,
    )]
    step = state["plan"][0]
    prompt = (f"Replace the former {step['replaces']} with {step['target']} in the same region. "
              f"Directions: {', '.join(step['directions'])}. {step['instruction']}")
    candidate = _pack_candidate(scale, np.eye(3), translation)
    pose = fitting._transform_object_mesh(part, scale, np.eye(3), translation)
    paths = fitting._render_scene_views_with_object(
        body, pose, views, str(output / "initial_views"),
        image_size=fitting.FITTING_IMAGE_SIZE, frame_scale=fitting.FITTING_FRAME_SCALE,
    )
    fitting._build_candidate_collage(paths, str(output / "initial_placement.png"))
    base._show_preview_grid("Replacement centered on the removed part", paths)
    (output / "initial_placement.json").write_text(json.dumps(candidate, indent=2), encoding="utf-8")
    return {"replacement_fit": {
        "output": str(output), "candidate": candidate, "initial_candidate": candidate, "prompt": prompt,
        "views": views, "before_indices": before_indices, "before_paths": before_paths,
        "anchor": target_center, "normal": _surface_normal(body, target_center),
        "extent": extent, **orientation,
    }, "front_view": primary + 1}


def prepare_replacement_fit_node(state: ReplacementState) -> dict:
    with base.temporary_tool_settings("insertion"):
        return _prepare_replacement_fit(state)


def _fit_replacement(state: ReplacementState, stage: str) -> dict:
    fit = state["replacement_fit"]
    run_dir = Path(fit["output"])
    stages = fitting.INSERTION_STAGES[2:]
    index = stages.index(stage)
    candidate = fit["initial_candidate"]
    if index:
        previous_checkpoint = run_dir / f"accepted_{stages[index - 1]}.json"
        candidate = json.loads(previous_checkpoint.read_text(encoding="utf-8"))
    before_views = list(zip(fit["before_indices"], fit["before_paths"]))
    with base.temporary_tool_settings("insertion"):
        body = fitting._ensure_trimesh(fitting._load_scene(Path(state["current_mesh_path"])))
        part = fitting._ensure_trimesh(fitting._load_scene(Path(state["current_generated_object_path"])))
        args = dict(
            base_mesh=body, new_object_mesh=part, fitting_views=fit["views"], anchor_point=fit["anchor"],
            image_size=fitting.FITTING_IMAGE_SIZE, frame_scale=fitting.FITTING_FRAME_SCALE,
            ollama_host=fitting.OLLAMA_HOST, model_name=fitting.FITTING_MODEL, mode=fitting.SELECTION_MODE,
            show_intermediate=base.DEBUG and base.SHOW_PREVIEWS, preview_size=fitting.PREVIEW_SIZE,
            save_candidate_grids=base.DEBUG, before_views=before_views,
        )

        def propose(prompt, out, previous, *, scale_bounds=None):
            return fitting._search_fitting_stage(
                stage, args, candidate if scale_bounds else previous or candidate, prompt, out,
                anchor_normal=fit["normal"], object_front=fit["front"], extent=fit["extent"],
                scale_bounds=scale_bounds,
            )

        try:
            winner = fitting._run_checked_stage(
                stage, run_dir, fit["prompt"], (state.get("insertion_feedback") or {}).get(stage), propose,
                lambda chosen, _: fitting._verify_fitting_candidate(
                    stage, fit["prompt"], chosen, before_views,
                    scale_context=(body, part, np.asarray(fit["front"]), np.asarray(fit["anchor"]),
                                   Path(chosen["collage_path"]).parent / "scale_verifier_views"),
                ),
            )
        except fitting.InsertionStageError as exc:
            return {"new_mesh_path": "", "insertion_candidate_metadata": None,
                    "insertion_verdict": exc.verdict(state.get("insertion_feedback"))}

    return {"replacement_fit": {**fit,
                                "candidate": _pack_candidate(winner["scale"], winner["rotation"],
                                                             winner["translation"]),
                                "final_views": winner["view_paths"]},
            "insertion_verdict": None}


def fit_replacement_scale_node(state: ReplacementState) -> dict:
    return _fit_replacement(state, "scale")


def fit_replacement_rotation_node(state: ReplacementState) -> dict:
    return _fit_replacement(state, "rotation")


def fit_replacement_translation_node(state: ReplacementState) -> dict:
    return _fit_replacement(state, "translation")


def export_replacement_node(state: ReplacementState) -> dict:
    fit = state["replacement_fit"]
    candidate = fit["candidate"]
    transform = np.eye(4)
    transform[:3, :3] = candidate["scale"] * np.asarray(candidate["rotation"])
    transform[:3, 3] = candidate["translation"]
    current = fitting._load_scene(Path(state["current_mesh_path"]))
    replacement = fitting._load_scene(Path(state["current_generated_object_path"]))
    path = Path(fit["output"]) / "replacement_candidate.glb"
    fitting._assemble_scene(current, replacement, transform).export(path)
    step = state["plan"][0]
    metadata = {
        **candidate, "transform_matrix": transform.tolist(), "component_name": step["target"],
        "component_path": state["current_generated_object_path"], "directions": step["directions"],
        "base_center": fit["center"].tolist(), "front_axis": fit["front"].tolist(),
        "left_axis": fit["left"].tolist(), "up_axis": fit["up"].tolist(),
        "anchor_point": fit["anchor"].tolist(),
        "geometry_seeded_replacement": True,
        "comparison_before_views": fit["before_paths"],
        "comparison_after_views": [fit["final_views"][i] for i in fit["before_indices"]],
    }
    return {"new_mesh_path": str(path.resolve()), "insertion_candidate_metadata": metadata}


def _apply_insertion_node(state: ReplacementState) -> dict:
    updates = base.apply_insertion_tool_result(state)
    if state.get("replacement_job"):
        updates.update(replacement_job=None, replacement_fit=None)
    return updates


def _insertion_route(state: ReplacementState) -> str:
    return "STANDARD" if state.get("replacement_job") else base.insertion_route_decision(state)


def _after_deletion(state: ReplacementState) -> str:
    return "REPLACE" if state.get("replacement_job") else "CONTINUE"


def _fit_route(state: ReplacementState) -> str:
    if not state.get("replacement_job"):
        return "INSERT"
    if not state.get("replacement_fit"):
        return "REPLACE"
    feedback = state.get("insertion_feedback") or {}
    return next(stage for stage in fitting.INSERTION_STAGES[2:] if stage in feedback)


def _replacement_stage_route(state: ReplacementState) -> str:
    return "RETRY" if state.get("insertion_verdict") else "NEXT"


def _increment_insertion_limit(state: ReplacementState) -> dict:
    updates = base.insertion_limit_node(state)
    if state.get("replacement_fit"):
        feedback = updates["insertion_feedback"]
        if any(stage in feedback for stage in ("anchor", "voxel")):
            # The replacement center is defined by the removed geometry.
            updates["insert_tool_limit"] = base.MAX_INSERTION_ATTEMPTS
        elif stage := next((name for name in fitting.INSERTION_STAGES[2:] if name in feedback), None):
            fitting._invalidate_insertion_stages(Path(state["replacement_fit"]["output"]), stage)
    return updates


def build_graph():
    """Compile the shared edit stages with an explicit replacement path."""
    graph = StateGraph(ReplacementState)
    def add_traced_node(name, node_function):
        def run(state):
            if base.DEBUG:
                print(f"Entering node: {name}")
                previous_plan = deepcopy(state.get("plan"))
            result = node_function(state)
            if base.DEBUG:
                new_plan = result.get("plan", state.get("plan")) if isinstance(result, dict) else state.get("plan")
                if new_plan != previous_plan:
                    print("Updated plan:")
                    print(json.dumps(new_plan, ensure_ascii=False, indent=2))
            return result
        graph.add_node(name, run)

    add_traced_node("Preprocess model", base.preprocess_model_node)
    add_traced_node("Create plan", create_plan_node)
    add_traced_node("Decision", lambda state: state)
    add_traced_node("Deletion limit exceeded", lambda state: state)
    add_traced_node("Reset deletion limit for plan", _restore_after_failed_replacement(base.deletion_limit_reset_for_plan_node))
    add_traced_node("Selection tool", base.selection_tool_node)
    add_traced_node("Selection verification", base.selection_verification_node)
    add_traced_node("Reset selection limit for plan", _restore_after_failed_replacement(base.selection_limit_reset_for_plan_node))
    add_traced_node("Increment selection limit", base.increment_selection_tool_limit)
    add_traced_node("Restart selection limit", base.restart_selection_tool_limit_node)
    add_traced_node("Deletion tool", base.deletion_tool_node)
    add_traced_node("Deletion verification", base.deletion_tool_verification_node)
    add_traced_node("Increment deletion limit", base.increment_delition_tool_limit_node)
    add_traced_node("Remember deletion area", base.remember_deletion_area_node)
    add_traced_node("Apply deletion tool", base.apply_deletion_tool_changes_node)
    add_traced_node("Hold deletion step", base.hold_deletion_step_node)
    add_traced_node("Remove tiny floating residue", base.remove_tiny_floating_residue_node)
    add_traced_node("Review deletion residue", base.review_deletion_residue_node)
    add_traced_node("Vote deletion residue", base.vote_deletion_residue_node)
    add_traced_node("Remove deletion residue", base.remove_deletion_residue_node)
    add_traced_node("Apply deletion residue", base.apply_deletion_residue_node)
    add_traced_node("Retry deletion residue", base.retry_deletion_residue_node)
    add_traced_node("Finish deletion cleanup", _finish_deletion_node)

    add_traced_node("Insertion limit exceeded", lambda state: state)
    add_traced_node("Insertion route", lambda state: state)
    add_traced_node("Reset insertion limit for plan", _restore_after_failed_replacement(base.insertion_limit_reset_for_plan_node))
    add_traced_node("Does generated object exist", base.choose_generated_object_node)
    add_traced_node("Generation tool", base.generation_tool_node)
    add_traced_node("Generation verification", base.generation_tool_verification_node)
    add_traced_node("Reset generation limit for plan", _restore_after_failed_replacement(base.generation_limit_reset_for_plan_node))
    add_traced_node("Increment generation limit", base.generation_limit_increment_node)
    add_traced_node("Restart generation limit", base.restart_generation_tool_limit_node)
    add_traced_node("Insertion tool", base.insertion_tool_node)
    add_traced_node("Mirrored insertion tool", base.mirrored_insertion_tool_node)
    add_traced_node("Insertion verification", base.insertion_tool_verification_node)
    add_traced_node("Increment insertion limit", _increment_insertion_limit)
    add_traced_node("Apply insertion tool", _apply_insertion_node)
    add_traced_node("Begin replacement", begin_replacement_node)
    add_traced_node("Save removed part", save_removed_part_node)
    add_traced_node("Fit route", lambda state: state)
    add_traced_node("Center replacement", prepare_replacement_fit_node)
    add_traced_node("Fit and verify replacement scale", fit_replacement_scale_node)
    add_traced_node("Fit and verify replacement rotation", fit_replacement_rotation_node)
    add_traced_node("Fit and verify replacement translation", fit_replacement_translation_node)
    add_traced_node("Export replacement candidate", export_replacement_node)
    graph.add_edge(START, "Preprocess model")
    graph.add_edge("Preprocess model", "Create plan")
    graph.add_edge("Create plan", "Decision")
    graph.add_conditional_edges("Decision", base.deletion_selection_decision, {
        "DELETE": "Deletion limit exceeded",
        "INSERT": "Insertion limit exceeded",
        "REPLACE": "Begin replacement",
        "END": END
    })
    graph.add_edge("Begin replacement", "Deletion limit exceeded")
    graph.add_conditional_edges("Deletion limit exceeded", base.deletion_limit_exceeded_decision, {
        "SELECT": "Selection tool",
        "PLAN": "Reset deletion limit for plan"
    })
    graph.add_edge("Reset deletion limit for plan", "Create plan")
    graph.add_edge("Selection tool", "Selection verification")
    graph.add_conditional_edges("Selection verification", base.selection_verification_decision, {
        "YES": "Restart selection limit",
        "NO": "Increment selection limit",
        "PLAN": "Reset selection limit for plan"
    })
    graph.add_edge("Reset selection limit for plan", "Create plan")
    graph.add_edge("Increment selection limit", "Selection tool")
    graph.add_edge("Restart selection limit", "Deletion tool")
    graph.add_edge("Deletion tool", "Deletion verification")
    graph.add_conditional_edges("Deletion verification", base.deletion_tool_verification_decision, {
        "NO": "Increment deletion limit",
        "YES": "Remember deletion area"
    })
    graph.add_edge("Remember deletion area", "Apply deletion tool")
    graph.add_edge("Increment deletion limit", "Deletion limit exceeded")
    graph.add_edge("Apply deletion tool", "Hold deletion step")
    graph.add_edge("Hold deletion step", "Remove tiny floating residue")
    graph.add_edge("Remove tiny floating residue", "Review deletion residue")
    graph.add_edge("Review deletion residue", "Vote deletion residue")
    graph.add_conditional_edges("Vote deletion residue", base.deletion_cleanup_route, {
        "DONE": "Finish deletion cleanup", "CLEANUP": "Remove deletion residue"
    })
    graph.add_conditional_edges("Remove deletion residue", base.verify_deletion_residue_result, {
        "YES": "Apply deletion residue", "NO": "Retry deletion residue"
    })
    graph.add_edge("Apply deletion residue", "Remove tiny floating residue")
    graph.add_edge("Retry deletion residue", "Review deletion residue")
    graph.add_conditional_edges("Finish deletion cleanup", _after_deletion, {
        "CONTINUE": "Decision", "REPLACE": "Save removed part"
    })
    graph.add_edge("Save removed part", "Insertion limit exceeded")

    graph.add_conditional_edges("Insertion limit exceeded", base.insertion_limit_exceeded_decision, {
        "YES": "Reset insertion limit for plan",
        "NO": "Insertion route"
    })
    graph.add_edge("Reset insertion limit for plan", "Create plan")
    graph.add_conditional_edges("Insertion route", _insertion_route, {
        "STANDARD": "Does generated object exist",
        "MIRROR": "Mirrored insertion tool",
    })
    graph.add_conditional_edges("Does generated object exist", base.is_needed_object_already_generated_decision, {
        "NO": "Generation tool",
        "YES": "Fit route"
    })

    graph.add_edge("Generation tool", "Generation verification")
    graph.add_conditional_edges("Generation verification", base.generation_tool_verification_decision, {
        "NO": "Increment generation limit",
        "YES": "Restart generation limit",
        "PLAN": "Reset generation limit for plan"
    })
    graph.add_edge("Reset generation limit for plan", "Create plan")
    graph.add_edge("Increment generation limit", "Generation tool")
    graph.add_edge("Restart generation limit", "Fit route")
    graph.add_conditional_edges("Fit route", _fit_route, {
        "INSERT": "Insertion tool", "REPLACE": "Center replacement",
        "scale": "Fit and verify replacement scale",
        "rotation": "Fit and verify replacement rotation",
        "translation": "Fit and verify replacement translation",
    })
    graph.add_edge("Center replacement", "Fit and verify replacement scale")
    for current, following in (
        ("Fit and verify replacement scale", "Fit and verify replacement rotation"),
        ("Fit and verify replacement rotation", "Fit and verify replacement translation"),
        ("Fit and verify replacement translation", "Export replacement candidate"),
    ):
        graph.add_conditional_edges(current, _replacement_stage_route, {
            "NEXT": following, "RETRY": "Increment insertion limit",
        })
    graph.add_edge("Export replacement candidate", "Insertion verification")

    graph.add_edge("Insertion tool", "Insertion verification")
    graph.add_edge("Mirrored insertion tool", "Insertion verification")
    graph.add_conditional_edges("Insertion verification", base.insertion_tool_verification_decision, {
        "NO": "Increment insertion limit",
        "YES": "Apply insertion tool"
    })
    graph.add_edge("Increment insertion limit", "Insertion limit exceeded")
    graph.add_edge("Apply insertion tool", "Decision")

    return graph.compile()

app = build_graph()
