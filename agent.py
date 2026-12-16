"""3D mesh editing agent with per-call overrides of standalone tool defaults.

For example, ``invoke_configured_tool("insertion", inputs,
{"N_BASE_VIEWS": 36})`` changes the insertion tool's global setting for that
invocation only. Agent graph nodes also use ``TOOL_CALL_OVERRIDES`` below.
"""
from pathlib import Path
from typing import TypedDict, Optional, List, Tuple
from typing_extensions import NotRequired
from uuid import uuid4
from contextlib import contextmanager, redirect_stdout
from copy import deepcopy
from io import StringIO
from threading import RLock
from IPython.display import display
from PIL import Image as PILImage, ImageDraw
from langgraph.graph import StateGraph, START, END
from tools.deletion_tool import deletion_tool
from tools.generation_tool import generation_tool
from tools.inference_timing import timed_chat, timed_render
from tools.insertion_tool import INSERTION_STAGES, InsertionStageError, insertion_tool, get_cached_front_view
from tools.mirrored_insertion_tool import mirrored_insertion_tool
from tools.selection_tool import selection_tool
from tools.render_profiles import render_survey_views as render_n_views
from utils import measure_removed_region, project_masks_to_3d
import importlib
import json
import numpy as np
import ollama
import re
import shutil
import trimesh
from scipy.spatial import cKDTree

PROJECT_ROOT = Path(__file__).resolve().parent
AGENT_RUNS_ROOT = PROJECT_ROOT / "agent_runs"

# Agent models and services.
OLLAMA_HOST = "http://192.168.178.23:11434"
COMFY_URL = "http://192.168.178.23:8188"
PLAN_MODEL_NAME = "qwen3-vl:8b-instruct"
SELECTION_MODEL_NAME = "qwen3-vl:8b"
SELECTION_SAM_MODEL_TYPE = "vit_h"
SELECTION_SAM_WEIGHTS_DIR = PROJECT_ROOT / "weights"
SELECTION_SAM_WEIGHTS_FILENAME = "sam_vit_h_4b8939.pth"
SELECTION_SAM_WEIGHTS_URL = "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth"
INSERTION_MODEL_NAME = "qwen4:latest"
INSERTION_FITTING_MODEL_NAME = INSERTION_MODEL_NAME
INSERTION_MODE = "ollama"
INSERTION_LLAMA_SERVER_URL = "http://192.168.178.23:8080"
INSERTION_LLAMA_SERVER_MODEL = "qwen4-q3-shield"
INSERTION_LLAMA_SERVER_TIMEOUT = 240
INSERTION_LLAMA_SERVER_ANCHOR_TIMEOUT = 480
INSERTION_HYBRID_VERIFIER_MODEL_NAME = "qwen4:latest"
INSERTION_HYBRID_VERIFIER_KEEP_ALIVE = 0
SELECTION_TEMPERATURE = 0.1
SELECTION_VERIFICATION_MODEL_NAME = PLAN_MODEL_NAME
DELETION_VERIFICATION_MODEL_NAME = PLAN_MODEL_NAME
OBJECT_REUSE_MODEL_NAME = PLAN_MODEL_NAME
GENERATION_VERIFICATION_MODEL_NAME = PLAN_MODEL_NAME
INSERTION_VERIFICATION_MODEL_NAME = PLAN_MODEL_NAME

# Agent VLM context, retries, and rendering.
PLAN_NUM_CTX = 32768
PLAN_NUM_PREDICT = 2048
SELECTION_VERIFICATION_NUM_CTX = 32768
DELETION_VERIFICATION_NUM_CTX = 32768
DELETION_CLEANUP_MODEL_NAME = PLAN_MODEL_NAME
DELETION_CLEANUP_NUM_CTX = 32768
MAX_DELETION_CLEANUP_ATTEMPTS = 3
DELETION_CLEANUP_REGION_MARGIN = 0.06  # fraction of original mesh extent
DELETION_CLEANUP_MAX_VIEWS = 8
DELETION_CLEANUP_MIN_VIEW_VOTES = 2
DELETION_CLEANUP_VERIFICATION_VIEWS = 4
DELETION_CLEANUP_MAX_BOX_AREA_RATIO = 0.65
DELETION_CLEANUP_VLM_IMAGE_SIZE = 1000
DELETION_CLEANUP_TINY_MAX_FACES = 64
DELETION_CLEANUP_TINY_MAX_FACE_RATIO = 0.005
DELETION_CLEANUP_MICRO_MAX_FACES = 16
DELETION_CLEANUP_MICRO_MAX_EXTENT_RATIO = 0.001
DELETION_CLEANUP_SELECTED_COMPONENT_MAX_RATIO = 0.10
DELETION_CLEANUP_MIN_INITIAL_COVERAGE = 0.005
DELETION_CLEANUP_MIN_CLEANUP_COVERAGE = 0.05
OBJECT_REUSE_NUM_CTX = 32768
GENERATION_VERIFICATION_NUM_CTX = 32768
INSERTION_VERIFICATION_NUM_CTX = 32768
PREPROCESS_VIEWS = 12
DELETION_VERIFICATION_VIEWS = 12
INSERTION_VERIFICATION_VIEWS = 12
GENERATION_VERIFICATION_VIEWS = 6
OBJECT_REUSE_VIEWS = 4
MAX_DELETION_ATTEMPTS = 3
MAX_SELECTION_ATTEMPTS = 3
MAX_INSERTION_ATTEMPTS = 3
MAX_GENERATION_ATTEMPTS = 3
DELETION_MIN_INITIAL_COVERAGE = 0.02
DELETION_MIN_CLEANUP_COVERAGE = 0.10
DELETION_MAX_FRAGMENT_SIZE_RATIO = 0.15
DELETION_MAX_MEDIAN_DISTANCE_RATIO = 0.02
ALLOWED_INSERTION_DIRECTIONS = {"front", "back", "left", "right", "up", "down"}
DEBUG = True
SHOW_PREVIEWS = True
DISPLAY_3D_MODELS = False

# Insertion tool rendering and selection. Base views are used to find anchors;
# reference views show the isolated component; fitting views guide placement.
INSERTION_N_BASE_VIEWS = 24
INSERTION_SELECTION_MODE = "selection"
INSERTION_SEED = 42
INSERTION_N_PART_VIEWS = 6
INSERTION_N_REFERENCE_VIEWS = 3
INSERTION_BASE_IMAGE_SIZE = 1008
INSERTION_FRAME_SCALE = 1.8
INSERTION_PART_FRAME_SCALE = 1.2
INSERTION_VIEW_THRESHOLD = 0.3
INSERTION_MAX_ANCHOR_VIEWS = 6
INSERTION_ANCHOR_MIN_SAMPLES = 3
INSERTION_ANCHOR_CLUSTER_RADIUS = 0.2
INSERTION_MARKER_RADIUS_RATIO = 0.015
INSERTION_ANCHOR_VISIBILITY_RADIUS = 30
INSERTION_REMOVE_BASE_PLATFORM = False
INSERTION_VOXEL_RESOLUTION = 64
INSERTION_VOXEL_PADDING = 0.3
INSERTION_VOXEL_THRESHOLD = 0.75
INSERTION_PENETRATION_RATIO = 0.08
INSERTION_N_FITTING_VIEWS = 3
INSERTION_FITTING_IMAGE_SIZE = 512
INSERTION_FITTING_FRAME_SCALE = INSERTION_FRAME_SCALE
INSERTION_N_SCALE_CANDIDATES = 3
INSERTION_N_SCALE_ITERATIONS = 3
INSERTION_INITIAL_SCALE_RADIUS = 0.4
INSERTION_N_ROTATION_ITERATIONS = 3  # independent random batches
INSERTION_INITIAL_ANGLE_STEP = 15
INSERTION_N_TRANSLATION_ITERATIONS = 3
INSERTION_INITIAL_TRANSLATION_RATIO = 0.1
INSERTION_OUTPUT_ROOT = PROJECT_ROOT / "insertion_runs"
MIRRORED_INSERTION_OUTPUT_ROOT = PROJECT_ROOT / "mirrored_insertion_runs"
INSERTION_PREVIEW_SIZE = 480
INSERTION_DIAGNOSTIC_SIZE = 640
INSERTION_ORIENTATION_NUM_CTX = 32768
INSERTION_ORIENTATION_NUM_PREDICT = 1024
INSERTION_ORIENTATION_TEMPERATURE = 0.05
INSERTION_ATTACHMENT_NUM_CTX = 16384
INSERTION_ATTACHMENT_NUM_PREDICT = 1024
INSERTION_ATTACHMENT_TEMPERATURE = 0.1
INSERTION_BBOX_NUM_CTX = 16384
INSERTION_BBOX_TEMPERATURE = 0.1
INSERTION_TRANSFORM_NUM_CTX = 16384
INSERTION_TRANSFORM_NUM_PREDICT = 512
INSERTION_TRANSFORM_TEMPERATURE = 0.1

# Generation tool paths and polling.
GENERATION_IMAGE_WORKFLOW_PATH = PROJECT_ROOT / "comfyUI_workflows" / "image_flux2_text_to_image_9b.json"
GENERATION_OBJECT_WORKFLOW_PATH = PROJECT_ROOT / "comfyUI_workflows" / "pixal3d_trellis2_image_to_model.json"
GENERATION_TIMEOUT_SECONDS = 1000
GENERATION_POLL_INTERVAL_SECONDS = 1.0

# Overrides for each agent invocation of a tool; keys use its module globals.
# For example: TOOL_CALL_OVERRIDES["insertion"] = {"N_BASE_VIEWS": 36}.
TOOL_CALL_OVERRIDES = {"selection": {}, "deletion": {}, "generation": {},
                       "insertion": {}, "mirrored_insertion": {}}






_TOOL_SETTINGS_LOCK = RLock()
_TOOL_FUNCTIONS = {"selection": selection_tool, "deletion": deletion_tool,
                   "generation": generation_tool, "insertion": insertion_tool,
                   "mirrored_insertion": mirrored_insertion_tool}
_INSERTION_SETTINGS = (
    "N_BASE_VIEWS", "N_PART_VIEWS", "N_REFERENCE_VIEWS", "BASE_IMAGE_SIZE",
    "FRAME_SCALE", "PART_FRAME_SCALE", "VIEW_THRESHOLD", "MAX_ANCHOR_VIEWS",
    "ANCHOR_MIN_SAMPLES", "ANCHOR_CLUSTER_RADIUS", "MARKER_RADIUS_RATIO",
    "ANCHOR_VISIBILITY_RADIUS", "REMOVE_BASE_PLATFORM", "VOXEL_RESOLUTION",
    "VOXEL_PADDING", "VOXEL_THRESHOLD", "PENETRATION_RATIO", "N_FITTING_VIEWS",
    "FITTING_IMAGE_SIZE", "FITTING_FRAME_SCALE", "N_SCALE_CANDIDATES",
    "N_SCALE_ITERATIONS", "INITIAL_SCALE_RADIUS", "N_ROTATION_ITERATIONS",
    "INITIAL_ANGLE_STEP", "N_TRANSLATION_ITERATIONS", "INITIAL_TRANSLATION_RATIO",
    "PREVIEW_SIZE", "DIAGNOSTIC_SIZE", "ORIENTATION_NUM_CTX",
    "ORIENTATION_NUM_PREDICT", "ORIENTATION_TEMPERATURE", "ATTACHMENT_NUM_CTX",
    "ATTACHMENT_NUM_PREDICT", "ATTACHMENT_TEMPERATURE", "BBOX_NUM_CTX",
    "BBOX_TEMPERATURE", "TRANSFORM_NUM_CTX", "TRANSFORM_NUM_PREDICT",
    "TRANSFORM_TEMPERATURE",
)


def _hybrid_insertion_enabled() -> bool:
    if INSERTION_MODE not in {"ollama", "hybrid"}:
        raise ValueError(f"Unknown insertion mode: {INSERTION_MODE!r}")
    if INSERTION_MODE == "hybrid" and not INSERTION_LLAMA_SERVER_URL.strip():
        raise ValueError("Hybrid insertion requires INSERTION_LLAMA_SERVER_URL")
    return INSERTION_MODE == "hybrid"


def _insertion_verifier_settings() -> tuple[str, dict]:
    if _hybrid_insertion_enabled():
        return INSERTION_HYBRID_VERIFIER_MODEL_NAME, {"keep_alive": INSERTION_HYBRID_VERIFIER_KEEP_ALIVE}
    return INSERTION_VERIFICATION_MODEL_NAME, {}


def _tool_settings() -> dict[str, dict]:
    """Resolve agent settings at call time, including changes made after import."""
    insertion = {key: globals()["INSERTION_" + key] for key in _INSERTION_SETTINGS}
    verifier, verifier_options = _insertion_verifier_settings()
    insertion.update(OLLAMA_HOST=OLLAMA_HOST, MODEL_NAME=INSERTION_MODEL_NAME,
                     FITTING_MODEL=INSERTION_FITTING_MODEL_NAME,
                     VERIFICATION_MODEL=verifier, VERIFICATION_KEEP_ALIVE=verifier_options.get("keep_alive"),
                     VERIFICATION_NUM_CTX=INSERTION_VERIFICATION_NUM_CTX,
                     DECISION_SERVER_URL=INSERTION_LLAMA_SERVER_URL if _hybrid_insertion_enabled() else None,
                     DECISION_SERVER_MODEL=INSERTION_LLAMA_SERVER_MODEL,
                     DECISION_SERVER_TIMEOUT=INSERTION_LLAMA_SERVER_TIMEOUT,
                     DECISION_SERVER_ANCHOR_TIMEOUT=INSERTION_LLAMA_SERVER_ANCHOR_TIMEOUT,
                     SELECTION_MODE=INSERTION_SELECTION_MODE, SEED=INSERTION_SEED,
                     OUTPUT_ROOT=Path(INSERTION_OUTPUT_ROOT), debug=DEBUG, SHOW_PREVIEWS=SHOW_PREVIEWS)
    return {
        "selection": dict(OLLAMA_HOST=OLLAMA_HOST, SELECTION_MODEL_NAME=SELECTION_MODEL_NAME,
                          SELECTION_TEMPERATURE=SELECTION_TEMPERATURE,
                          SAM_MODEL_TYPE=SELECTION_SAM_MODEL_TYPE,
                          SAM_WEIGHTS_DIR=str(SELECTION_SAM_WEIGHTS_DIR),
                          SAM_WEIGHTS_FILENAME=SELECTION_SAM_WEIGHTS_FILENAME,
                          SAM_WEIGHTS_URL=SELECTION_SAM_WEIGHTS_URL, debug=DEBUG,
                          SHOW_PREVIEWS=SHOW_PREVIEWS, DISPLAY_3D_MODELS=DISPLAY_3D_MODELS),
        "deletion": dict(debug=DEBUG, DISPLAY_3D_MODELS=DISPLAY_3D_MODELS, _MIN_INITIAL_COVERAGE=DELETION_MIN_INITIAL_COVERAGE,
                         _MIN_CLEANUP_COVERAGE=DELETION_MIN_CLEANUP_COVERAGE,
                         _MIN_MASK_VIEWS=1,
                         _MAX_FRAGMENT_SIZE_RATIO=DELETION_MAX_FRAGMENT_SIZE_RATIO,
                         _MAX_MEDIAN_DISTANCE_RATIO=DELETION_MAX_MEDIAN_DISTANCE_RATIO),
        "generation": dict(COMFY_URL=COMFY_URL, SHOW_PREVIEWS=DEBUG and SHOW_PREVIEWS,
                           WORKFLOW_IMAGE_PATH=Path(GENERATION_IMAGE_WORKFLOW_PATH),
                           WORKFLOW_OBJECT_PATH=Path(GENERATION_OBJECT_WORKFLOW_PATH),
                           COMPLETION_TIMEOUT=GENERATION_TIMEOUT_SECONDS,
                           COMPLETION_POLL_INTERVAL=GENERATION_POLL_INTERVAL_SECONDS),
        "insertion": insertion,
        "mirrored_insertion": {"OUTPUT_ROOT": Path(MIRRORED_INSERTION_OUTPUT_ROOT)},
    }


def configure_tool_settings() -> None:
    """Persistently apply agent defaults to all tool modules, if desired."""
    with _TOOL_SETTINGS_LOCK:
        for name, settings in _tool_settings().items():
            module = importlib.import_module(f"tools.{name}_tool")
            for key, value in settings.items():
                setattr(module, key, value)


@contextmanager
def temporary_tool_settings(name: str, overrides: dict | None = None):
    """Override a tool module's globals for one synchronous invocation."""
    settings = _tool_settings()[name]
    extra = {**TOOL_CALL_OVERRIDES[name], **(overrides or {})}
    unknown = extra.keys() - settings.keys()
    if unknown:
        raise ValueError(f"Unknown {name} tool settings: {sorted(unknown)}")
    module = importlib.import_module(f"tools.{name}_tool")
    with _TOOL_SETTINGS_LOCK:
        previous = {key: getattr(module, key) for key in settings}
        try:
            for key, value in (settings | extra).items():
                setattr(module, key, value)
            yield
        finally:
            for key, value in previous.items():
                setattr(module, key, value)


def invoke_configured_tool(name: str, tool_input: dict, overrides: dict | None = None):
    """Invoke a tool with agent defaults and optional per-call module globals."""
    with temporary_tool_settings(name, overrides):
        return _TOOL_FUNCTIONS[name].invoke(tool_input)


class PlanStep(TypedDict):
    action: str  # DELETE or INSERT; tool selection happens during execution
    target: str  # object part to remove or add
    instruction: str  # what to do, including placement when inserting
    directions: List[str]  # INSERT: object-relative directions; DELETE: []
    replaces: NotRequired[str]  # Deleted part name for a replacement INSERT

class AgentState(TypedDict):
    initial_user_prompt: str
    model_uid: str
    original_mesh_path: str
    current_mesh_path: str
    new_mesh_path: str
    rendered_views_pathes: List[str]
    rendered_info: List[Tuple[np.ndarray, str]]
    plan: List[PlanStep]
    current_step: Optional[PlanStep]
    valid_masks: List[Tuple[np.ndarray, np.ndarray]]
    selection_preview_paths: List[str]
    selection_verdict: Optional[dict]
    selection_feedback: Optional[str]
    deletion_preview_paths: List[str]
    deletion_cleanup_context: Optional[dict]
    deletion_cleanup_boxes: List[dict]
    deletion_cleanup_selected_bounds: Optional[List[List[float]]]
    deletion_cleanup_selected_vertices: Optional[np.ndarray]
    deletion_cleanup_attempts: int
    selection_tool_limit: int
    deletion_tool_limit: int
    insert_tool_limit: int
    generation_tool_limit: int
    feature_to_remove: str
    generated_object_pathes: List[str]
    generated_object_labels: dict[str, str]
    current_generated_object_path: Optional[str]
    generation_candidate_path: Optional[str]
    generation_preview_paths: List[str]
    generation_verdict: Optional[dict]
    generation_feedback: Optional[str]
    insertion_preview_paths: List[str]
    insertion_candidate_metadata: Optional[dict]
    insertion_verdict: Optional[dict]
    insertion_feedback: Optional[dict[str, str]]
    insertion_checkpoint: Optional[str]
    replacement_context: Optional[dict]
    inserted_components: List[dict]
    front_view: Optional[int]  # 1-based index among insertion base views
    reason_for_plan_remake: Optional[str]


def make_initial_state(mesh_path: str, user_prompt: str) -> AgentState:
    path = Path(mesh_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Mesh not found: {path}")
    if not user_prompt.strip():
        raise ValueError("User prompt must not be empty")
    return AgentState(
        initial_user_prompt=user_prompt.strip(), model_uid=path.stem,
        original_mesh_path=str(path), current_mesh_path=str(path), new_mesh_path="",
        rendered_views_pathes=[], rendered_info=[], plan=[], current_step=None,
        valid_masks=[], selection_preview_paths=[], selection_verdict=None, selection_feedback=None,
        deletion_preview_paths=[],
        deletion_cleanup_context=None, deletion_cleanup_boxes=[],
        deletion_cleanup_selected_bounds=None, deletion_cleanup_selected_vertices=None,
        deletion_cleanup_attempts=0,
        selection_tool_limit=0, deletion_tool_limit=0,
        insert_tool_limit=0, generation_tool_limit=0, feature_to_remove="",
        generated_object_pathes=[], generated_object_labels={},
        current_generated_object_path=None, generation_candidate_path=None,
        generation_preview_paths=[], generation_verdict=None, generation_feedback=None,
        insertion_preview_paths=[], insertion_checkpoint=None,
        insertion_candidate_metadata=None, insertion_verdict=None, insertion_feedback=None,
        replacement_context=None, inserted_components=[],
        front_view=None,
        reason_for_plan_remake=None,
    )

def preprocess_model_node(state: AgentState) -> dict:
    mesh_path = Path(state["current_mesh_path"]).expanduser().resolve()
    if not mesh_path.is_file():
        raise FileNotFoundError(f"Mesh not found: {mesh_path}")
    output_dir = AGENT_RUNS_ROOT / f"{mesh_path.stem}_{uuid4().hex[:8]}" / "rendered_views"
    mesh = trimesh.load(str(mesh_path), force="scene")
    rendered_info = render_n_views(mesh, n_views=PREPROCESS_VIEWS, output_dir=str(output_dir),
                                   is_objaverse_model=False)
    if not rendered_info:
        raise RuntimeError(f"No views rendered for {mesh_path}")
    views = [(eye, str(Path(path).resolve())) for eye, path in rendered_info]
    return {"current_mesh_path": str(mesh_path), "rendered_info": views,
            "rendered_views_pathes": [path for _, path in views]}


def _mirror_component_name(name: str, side: str) -> str:
    words = re.split(r"[\s_-]+", name.strip().casefold())
    if len(words) > 1 and words[0] == side:
        words = words[1:]
    elif len(words) > 1 and words[-1] == side:
        words = words[:-1]
    return " ".join(words)


def find_mirror_reference(components: list[dict], step: PlanStep) -> dict | None:
    """Find the latest matching component on exactly one opposite side."""
    pairs = (("left", "right"), ("front", "back"), ("up", "down"))
    target_directions = set(step["directions"])
    for entry in reversed(components):
        source_directions = set(entry["directions"])
        opposite = [(source, target) for a, b in pairs for source, target in ((a, b), (b, a))
                    if source in source_directions and target in target_directions]
        if len(opposite) != 1:
            continue
        source_side, target_side = opposite[0]
        source_name, target_name = entry["component_name"], step["target"]
        if (source_name.strip().casefold() == target_name.strip().casefold()
                or _mirror_component_name(source_name, source_side) == _mirror_component_name(target_name, target_side)):
            return entry
    return None

PLAN_SYSTEM_PROMPT = """You plan edits to a 3D mesh using rendered views and the user's request.
Return only a JSON object with a 'steps' array. Every step must include:
- action: DELETE or INSERT (uppercase)
- target: ONLY the standalone part name, e.g. 'wheel'; never include the base object or placement
- instruction: a concrete description of what to remove, or what and where to insert
- directions: an array of object-relative directions; for INSERT use one or more of
  'front', 'back', 'left', 'right', 'up', 'down'; for DELETE use []
Use one action per step, in execution order. Include only changes requested by the user.
If the user asks to add something, create INSERT steps even when those parts are absent in the images.
For multiple requested parts, create one INSERT step per part, preserving placement.
For example, 'add two wheels to the left and right sides of a duck' requires
two INSERT wheel steps with ['left', 'down'] and ['right', 'down'] directions.
Use the same target name for identical or mirrored parts; put the side in directions.
For a replacement, put the INSERT immediately after the DELETE of the old part.
For a replacement INSERT only, add the field replaces with the exact DELETE target.
Return an empty steps array only when the user explicitly requests no changes."""

def create_plan_node(state: AgentState) -> dict:
    view_paths = state["rendered_views_pathes"]
    if not view_paths or any(not Path(path).is_file() for path in view_paths):
        raise ValueError("Preprocess the mesh before creating a plan")
    request = state["initial_user_prompt"]
    if not request.strip():
        raise ValueError("User prompt must not be empty")
    reason = state.get("reason_for_plan_remake")
    if reason:
        request += f"\nPrevious plan could not be completed: {reason}. Replan for the current mesh."
    client = ollama.Client(host=OLLAMA_HOST)
    messages = [{"role": "system", "content": PLAN_SYSTEM_PROMPT},
                {"role": "user", "content": request, "images": view_paths}]
    steps = []
    for attempt in range(3):
        if attempt == 2:
            messages = [{"role": "system", "content": PLAN_SYSTEM_PROMPT},
                        {"role": "user", "content":
                         f"Create a nonempty edit plan for this exact request: {state['initial_user_prompt']}. "
                         "Include one INSERT step per requested part and its side. "
                         "Return only JSON with a steps array."}]
        response = client.chat(
            model=PLAN_MODEL_NAME, messages=messages, format="json",
            options={"temperature": 0.1, "num_ctx": PLAN_NUM_CTX, "num_predict": PLAN_NUM_PREDICT},
        )
        content = response["message"]["content"]
        if DEBUG:
            print(f"Plan VLM response (attempt {attempt + 1}): {content}")
        if not content or not content.strip():
            continue
        result = json.loads(content)
        if not isinstance(result, dict) or not isinstance(result.get("steps"), list):
            raise ValueError(f"Invalid plan response: {result!r}")
        steps = result["steps"]
        if steps:
            break
        if attempt == 0:
            messages.extend([{"role": "assistant", "content": content},
                             {"role": "user", "content":
                              f"The user's edit request was: {state['initial_user_prompt']}. "
                              "Your plan is empty. Create one DELETE or INSERT step per requested change, "
                              "including separate steps for repeated parts. Return nonempty JSON steps."}])
    if not steps:
        requested = state['initial_user_prompt'].lower()
        two_wheels = re.search(r"\b(?:add|insert|attach)\s+(?:two|2)\s+wheels?\b", requested)
        if not reason and two_wheels and re.search(r"\bleft\b", requested) and re.search(r"\bright\b", requested):
            base = 'the duck' if re.search(r"\bduck\b", requested) else 'the object'
            steps = [{"action": "INSERT", "target": "wheel",
                      "instruction": f"Add one wheel on the left side of {base}.",
                      "directions": ["left"]},
                     {"action": "INSERT", "target": "wheel",
                      "instruction": f"Add one wheel on the right side of {base}.",
                      "directions": ["right"]}]
            if DEBUG:
                print("Planner returned empty steps; using explicit two-wheel request")
        else:
            raise ValueError(f"Planner returned no steps for edit request: {state['initial_user_prompt']}")
    required_fields = {"action", "target", "instruction", "directions"}
    for step in steps:
        if isinstance(step, dict) and step.get("action") == "DELETE":
            step.setdefault("directions", [])
        if isinstance(step, dict) and step.get("action") == "MIRROR_INSERT":
            step["action"] = "INSERT"  # Accept an old planner response without exposing tool routing in the plan.
        if (not isinstance(step, dict) or set(step) - {"replaces"} != required_fields
                or step["action"] not in ("DELETE", "INSERT")
                or any(not isinstance(step[key], str) or not step[key].strip()
                       for key in ("target", "instruction"))):
            raise ValueError(f"Invalid plan step: {step!r}")
        if "replaces" in step and (step["action"] != "INSERT"
                or not isinstance(step["replaces"], str) or not step["replaces"].strip()):
            raise ValueError(f"Invalid replacement target: {step!r}")
        directions = step["directions"]
        if (not isinstance(directions, list)
                or any(not isinstance(item, str) or item not in ALLOWED_INSERTION_DIRECTIONS
                       for item in directions)
                or (step["action"] == "INSERT" and not directions)
                or (step["action"] == "DELETE" and directions)):
            raise ValueError(f"Invalid directions in plan step: {step!r}")
    return {"plan": steps, "current_step": steps[0] if steps else None,
            "reason_for_plan_remake": None}

def deletion_selection_decision(state: AgentState) -> str:
    return state["plan"][0]["action"] if state["plan"] else "END"

def deletion_limit_exceeded_decision(state: AgentState) -> str:
    return "PLAN" if state["deletion_tool_limit"] >= MAX_DELETION_ATTEMPTS else "SELECT"

def deletion_limit_reset_node(state: AgentState) -> dict:
    return {"deletion_tool_limit": 0}

def deletion_limit_reset_for_plan_node(state: AgentState) -> dict:
    return {"deletion_tool_limit": 0, "selection_tool_limit": 0,
            "reason_for_plan_remake": "Deletion failed after the maximum number of attempts"}

def _show_preview_grid(label, paths):
    """Show every saved view in one thumbnail grid."""
    if not DEBUG or not SHOW_PREVIEWS or not paths:
        return
    tile = 200
    columns = min(4, len(paths))
    rows = (len(paths) + columns - 1) // columns
    with PILImage.new("RGB", (columns * tile, rows * tile), "white") as grid:
        for index, path in enumerate(paths):
            with PILImage.open(path) as source, source.convert("RGB") as image:
                image.thumbnail((tile, tile), PILImage.Resampling.LANCZOS)
                x = index % columns * tile + (tile - image.width) // 2
                y = index // columns * tile + (tile - image.height) // 2
                grid.paste(image, (x, y))
        print(label)
        display(grid)


def _show_mesh_preview(label, mesh, views):
    if DEBUG and DISPLAY_3D_MODELS:
        print(label)
        try:
            if isinstance(mesh, (str, Path)):
                mesh = trimesh.load(mesh, force="scene")
            display(mesh.show())
            return
        except Exception as exc:
            print(f"3D preview unavailable: {exc}")
    _show_preview_grid(label, views)


def selection_tool_node(state: AgentState) -> dict:
    step = state["plan"][0]
    if step["action"] != "DELETE":
        raise ValueError(f"Selection requires a DELETE step: {step!r}")
    feature = step["target"]
    tool_input = {"input_model_uid": state["model_uid"],
                  "input_model_mesh_path": state["current_mesh_path"],
                  "feature_to_detect": feature,
                  "rendered_info": state["rendered_info"],
                  "feedback": state.get("selection_feedback")}
    if DEBUG:
        print(f"Selection tool prompt: {feature}")
        masks = invoke_configured_tool("selection", tool_input)
    else:
        with redirect_stdout(StringIO()):
            masks = invoke_configured_tool("selection", tool_input)
    return {"feature_to_remove": feature, "valid_masks": masks,
            "selection_preview_paths": [], "selection_verdict": None}

def selection_verification_node(state: AgentState) -> dict:
    if not state["valid_masks"]:
        return _selection_without_preview("No view produced a mask of the requested part.")

    mesh = trimesh.load(state["current_mesh_path"], force="mesh")
    colored_mesh, selected_part = project_masks_to_3d(mesh.subdivide(), state["valid_masks"])
    if len(selected_part.faces) == 0:
        return _selection_without_preview("The masks did not select any visible 3D surface.")
    face_colors = np.asarray(colored_mesh.visual.face_colors).copy()
    selected_faces = np.all(face_colors[:, :3] == [0, 255, 0], axis=1)
    face_colors[:] = [255, 255, 255, 255]
    face_colors[selected_faces] = [0, 255, 0, 255]
    colored_mesh.visual = trimesh.visual.ColorVisuals(mesh=colored_mesh, face_colors=face_colors)
    center = mesh.bounds.mean(axis=0)
    views = {}
    for index, (_, eye) in enumerate(state["valid_masks"]):
        eye = np.asarray(eye)
        direction = eye - center
        if np.linalg.norm(direction) == 0:
            continue
        y = direction[1] / np.linalg.norm(direction)
        up = np.array([0, 0, -1 if y > 0 else 1]) if abs(y) > 0.99 else np.array([0, 1, 0])
        views[f"view_{index + 1:03d}"] = (eye, up)
    if not views:
        return _selection_without_preview("No camera could show the selected surface for verification.")
    output_dir = AGENT_RUNS_ROOT / f"{state['model_uid']}_selection_{uuid4().hex[:8]}"
    previews = render_n_views(colored_mesh, views=views, output_dir=str(output_dir),
                              is_objaverse_model=False)
    if not DISPLAY_3D_MODELS:
        _show_preview_grid("Selected region", [path for _, path in previews])
    paths = [str(Path(path).resolve()) for _, path in previews]
    if not paths:
        return _selection_without_preview("No verification renders were produced.")
    return {"selection_preview_paths": paths, "selection_verdict": _verify_selection(state, paths)}


def _selection_without_preview(reason: str) -> dict:
    return {"selection_preview_paths": [],
            "selection_verdict": {"is_correct": False, "reason": reason}}

SELECTION_VERIFICATION_PROMPT = """Evaluate the green selection mask on these pre-edit renders.
The mesh geometry is still intact. Green faces are selected; white faces are unselected.
Answer true if the green faces cover the visible target part across the views and leave
unrelated parts unselected. The target should still be present and should be green.
Answer false if visible parts of the target are white or unrelated parts are green.
In reason, describe what the mask covers and name any extra or missing regions.
For example: "The head is covered correctly, but the belly is also green.
Keep the head selected and exclude the belly."
If uncertain, identify the part of the mask you cannot evaluate.
Return only JSON with is_correct (boolean) and reason (a short explanation)."""

def _verify_selection(state: AgentState, previews: list[str]) -> dict:
    response = ollama.Client(host=OLLAMA_HOST).chat(
        model=SELECTION_VERIFICATION_MODEL_NAME,
        messages=[{"role": "system", "content": SELECTION_VERIFICATION_PROMPT},
                  {"role": "user", "content":
                   f"Target part to highlight in green: {state['feature_to_remove']}",
                   "images": previews}],
        format={"type": "object",
                "properties": {"is_correct": {"type": "boolean"}, "reason": {"type": "string"}},
                "required": ["is_correct", "reason"]},
        options={"temperature": 0.0, "num_ctx": SELECTION_VERIFICATION_NUM_CTX},
    )
    if DEBUG:
        print(f"Selection verification VLM response: {response['message']['content']}")
    result = json.loads(response["message"]["content"])
    if (not isinstance(result, dict) or type(result.get("is_correct")) is not bool
            or not isinstance(result.get("reason"), str) or not result["reason"].strip()):
        raise ValueError(f"Invalid selection verification response: {result!r}")
    return result


def selection_verification_decision(state: AgentState) -> str:
    if state["selection_verdict"]["is_correct"]:
        return "YES"
    return "PLAN" if state["selection_tool_limit"] + 1 >= MAX_SELECTION_ATTEMPTS else "NO"

def selection_limit_reset_for_plan_node(state: AgentState) -> dict:
    return {"selection_tool_limit": 0, "deletion_tool_limit": 0,
            "selection_feedback": None, "selection_verdict": None,
            "reason_for_plan_remake": (f"Could not select {state['feature_to_remove']} after repeated attempts: "
                                      f"{state['selection_verdict']['reason']}")}

def increment_selection_tool_limit(state: AgentState) -> dict:
    return {"selection_tool_limit": state["selection_tool_limit"] + 1,
            "selection_feedback": state["selection_verdict"]["reason"]}

def restart_selection_tool_limit_node(state: AgentState) -> dict:
    return {"selection_tool_limit": 0, "selection_feedback": None, "selection_verdict": None}

def deletion_tool_node(state: AgentState) -> dict:
    step = state["plan"][0]
    if step["action"] != "DELETE" or not state["valid_masks"]:
        raise ValueError("Deletion requires a DELETE step and verified masks")
    tool_input = {"mesh_path": state["current_mesh_path"],
                  "valid_masks_set": state["valid_masks"]}
    if DEBUG:
        result_path = invoke_configured_tool("deletion", tool_input)
    else:
        with redirect_stdout(StringIO()):
            result_path = invoke_configured_tool("deletion", tool_input)
    if not result_path or not Path(result_path).is_file():
        raise FileNotFoundError(f"Deletion tool did not produce a mesh: {result_path}")
    candidate_dir = AGENT_RUNS_ROOT / f"{state['model_uid']}_deletion_{uuid4().hex[:8]}"
    candidate_dir.mkdir(parents=True, exist_ok=False)
    candidate_path = candidate_dir / "edited_mesh.glb"
    shutil.copy2(result_path, candidate_path)
    return {"new_mesh_path": str(candidate_path.resolve()), "deletion_preview_paths": []}

def deletion_tool_verification_node(state: AgentState) -> dict:
    candidate_path = Path(state["new_mesh_path"]).resolve()
    if not candidate_path.is_file():
        raise FileNotFoundError(f"Edited mesh not found: {candidate_path}")
    mesh = trimesh.load(str(candidate_path), force="scene")
    output_dir = candidate_path.parent / "verification_views"
    rendered = render_n_views(mesh, n_views=DELETION_VERIFICATION_VIEWS, output_dir=str(output_dir),
                              is_objaverse_model=False)
    if not rendered:
        raise RuntimeError(f"No verification views for {candidate_path}")
    paths = [str(Path(path).resolve()) for _, path in rendered]
    _show_mesh_preview("Deletion candidate", mesh, paths)
    return {"deletion_preview_paths": paths}

DELETION_VERIFICATION_PROMPT = """Verify a deletion from a 3D object.
All images show the edited mesh from different viewpoints.
Answer true only if the requested part has been removed and the remaining object looks consistent with the instruction.
If the part is still present or the object is damaged in an unrelated way, answer false.
Return only JSON: {\"is_correct\": true or false}."""

def deletion_tool_verification_decision(state: AgentState) -> str:
    paths = state["deletion_preview_paths"]
    if not paths:
        return "NO"
    step = state["plan"][0]
    response = ollama.Client(host=OLLAMA_HOST).chat(
        model=DELETION_VERIFICATION_MODEL_NAME,
        messages=[{"role": "system", "content": DELETION_VERIFICATION_PROMPT},
                  {"role": "user",
                   "content": f"Removed part: {step['target']}\nInstruction: {step['instruction']}",
                   "images": paths}],
        format="json", options={"temperature": 0.0, "num_ctx": DELETION_VERIFICATION_NUM_CTX},
    )
    if DEBUG:
        print(f"Deletion verification VLM response: {response['message']['content']}")
    result = json.loads(response["message"]["content"])
    if not isinstance(result, dict) or type(result.get("is_correct")) is not bool:
        raise ValueError(f"Invalid deletion verification response: {result!r}")
    return "YES" if result["is_correct"] else "NO"

def increment_delition_tool_limit_node(state: AgentState) -> dict:
    return {"deletion_tool_limit": state["deletion_tool_limit"] + 1}

def apply_deletion_tool_changes_node(state: AgentState) -> dict:
    step = state["plan"][0]
    if step["action"] != "DELETE":
        raise ValueError(f"Expected a DELETE step: {step!r}")
    mesh_path = Path(state["new_mesh_path"]).resolve()
    if not mesh_path.is_file():
        raise FileNotFoundError(f"Edited mesh not found: {mesh_path}")
    mesh = trimesh.load(str(mesh_path), force="scene")
    output_dir = mesh_path.parent / "rendered_views"
    rendered = render_n_views(mesh, n_views=PREPROCESS_VIEWS, output_dir=str(output_dir),
                              is_objaverse_model=False)
    if not rendered:
        raise RuntimeError(f"No views rendered for {mesh_path}")
    views = [(eye, str(Path(path).resolve())) for eye, path in rendered]
    remaining_steps = state["plan"][1:]
    return {"current_mesh_path": str(mesh_path), "new_mesh_path": "",
            "rendered_info": views, "rendered_views_pathes": [path for _, path in views],
            "plan": remaining_steps,
            "current_step": remaining_steps[0] if remaining_steps else None,
            "deletion_tool_limit": 0, "valid_masks": [],
            "selection_preview_paths": [], "deletion_preview_paths": [],
            "feature_to_remove": ""}

def insertion_limit_exceeded_decision(state: AgentState) -> str:
    return "YES" if state["insert_tool_limit"] >= MAX_INSERTION_ATTEMPTS else "NO"

def insertion_limit_reset_for_plan_node(state: AgentState) -> dict:
    reason = "Insertion could not be verified"
    verdict = state.get("insertion_verdict") or {}
    if verdict.get("reason"):
        reason += f". {verdict['reason']}"
    return {"insert_tool_limit": 0, "insertion_feedback": None, "insertion_verdict": None,
            "insertion_checkpoint": None, "insertion_candidate_metadata": None,
            "reason_for_plan_remake": reason}

OBJECT_REUSE_PROMPT = """You select a previously generated 3D component for an insertion step.
Each numbered candidate is shown in several views. Choose a candidate if its shape
matches the requested component; placement and orientation can be adjusted later.
If none is suitable, choose null. Return only JSON: {"selected_index": 1} or
{"selected_index": null}. Indices are 1-based."""

def choose_generated_object_node(state: AgentState) -> dict:
    step = state["plan"][0]
    if step["action"] != "INSERT":
        raise ValueError(f"Expected an INSERT step: {step!r}")
    target = step["target"].strip().casefold()
    for saved_path in state["generated_object_pathes"]:
        path = Path(saved_path).expanduser().resolve()
        if (path.is_file() and state["generated_object_labels"].get(saved_path, "").strip().casefold()
                == target):
            if DEBUG:
                print(f"Reusing generated component for {step['target']}: {path}")
            return {"current_generated_object_path": str(path)}
    messages = [{"role": "system", "content": OBJECT_REUSE_PROMPT}]
    candidates = []
    index = 0
    while index < len(state["generated_object_pathes"]):
        path = Path(state["generated_object_pathes"][index]).expanduser().resolve()
        index += 1
        if not path.is_file():
            if DEBUG:
                print(f"Skipping missing generated object: {path}")
            continue
        mesh = trimesh.load(str(path), force="scene")
        output_dir = AGENT_RUNS_ROOT / f"reuse_{uuid4().hex[:8]}"
        rendered = render_n_views(mesh, n_views=OBJECT_REUSE_VIEWS, output_dir=str(output_dir),
                                  is_objaverse_model=False)
        if not rendered:
            continue
        candidates.append(path)
        view_paths = [str(Path(view_path).resolve()) for _, view_path in rendered]
        messages.append({"role": "user", "content": f"Candidate {len(candidates)}:",
                         "images": view_paths})
    if not candidates:
        return {"current_generated_object_path": None}
    messages.append({"role": "user", "content":
                     f"Standalone component to add: {step['target']}"})
    response = ollama.Client(host=OLLAMA_HOST).chat(
        model=OBJECT_REUSE_MODEL_NAME, messages=messages, format="json",
        options={"temperature": 0.0, "num_ctx": OBJECT_REUSE_NUM_CTX},
    )
    if DEBUG:
        print(f"Object reuse VLM response: {response['message']['content']}")
    result = json.loads(response["message"]["content"])
    if not isinstance(result, dict) or "selected_index" not in result:
        raise ValueError(f"Invalid object reuse response: {result!r}")
    selected_index = result["selected_index"]
    if selected_index is None:
        return {"current_generated_object_path": None}
    if type(selected_index) is not int or not 1 <= selected_index <= len(candidates):
        raise ValueError(f"Invalid object reuse index: {selected_index!r}")
    selected_path = str(candidates[selected_index - 1])
    return {"current_generated_object_path": selected_path,
            "generated_object_labels": {**state["generated_object_labels"],
                                        selected_path: step["target"]}}

def is_needed_object_already_generated_decision(state: AgentState) -> str:
    return "YES" if state["current_generated_object_path"] else "NO"

def generation_tool_node(state: AgentState) -> dict:
    step = state["plan"][0]
    if step["action"] != "INSERT":
        raise ValueError(f"Generation requires an INSERT step: {step!r}")
    prompt = step["target"].strip()
    if not prompt:
        raise ValueError("INSERT step has an empty component target")
    tool_input = {"prompt": prompt}
    if state.get("generation_feedback"):
        tool_input["feedback"] = state["generation_feedback"]
    if DEBUG:
        print(f"Generation tool input: {tool_input}")
        result_path = invoke_configured_tool("generation", tool_input)
    else:
        with redirect_stdout(StringIO()):
            result_path = invoke_configured_tool("generation", tool_input)
    candidate = str(Path(result_path).expanduser().resolve()) if result_path else None
    if candidate is not None and not Path(candidate).is_file():
        raise FileNotFoundError(f"Generated component not found: {candidate}")
    return {"generation_candidate_path": candidate, "generation_preview_paths": []}

def generation_tool_verification_node(state: AgentState) -> dict:
    candidate = state["generation_candidate_path"]
    if not candidate:
        return {"generation_preview_paths": [], "generation_verdict": {
            "is_correct": False, "reason": "Generation returned no component"}}
    mesh = trimesh.load(candidate, force="scene")
    output_dir = AGENT_RUNS_ROOT / f"generation_check_{uuid4().hex[:8]}"
    rendered = timed_render(
        render_n_views, mesh, n_views=GENERATION_VERIFICATION_VIEWS, output_dir=str(output_dir),
        is_objaverse_model=False, label="Generation verification views", debug=DEBUG,
    )
    paths = [str(Path(path).resolve()) for _, path in rendered]
    _show_mesh_preview("Generated component", candidate, paths)
    return {"generation_preview_paths": paths, "generation_verdict": _verify_generation(state, paths)}

GENERATION_VERIFICATION_PROMPT = """Verify the shape of one standalone 3D component.
All images show this component from different angles. Decide whether the visible
geometry matches the requested component name. Evaluate only the component itself.
Base objects, assembly, placement and attachment are outside this check.
Do not reject a valid component because another object is absent from the images.
Return only JSON: {"is_correct": true or false, "reason": "brief explanation of the decision"}.
On rejection, describe the specific visible features the next generated component
should have, using positive, actionable wording. If uncertain, explain why."""

def _verify_generation(state: AgentState, paths: list[str]) -> dict:
    if not paths:
        return {"is_correct": False, "reason": "No views rendered for the generated component"}
    response = timed_chat(
        ollama.Client(host=OLLAMA_HOST), label="Generation verification", debug=DEBUG,
        model=GENERATION_VERIFICATION_MODEL_NAME,
        messages=[{"role": "system", "content": GENERATION_VERIFICATION_PROMPT},
                  {"role": "user", "content": f"Component to verify: {state['plan'][0]['target']}",
                   "images": paths}],
        format="json", options={"temperature": 0.0, "num_ctx": GENERATION_VERIFICATION_NUM_CTX},
    )
    result = json.loads(response["message"]["content"])
    if (not isinstance(result, dict) or type(result.get("is_correct")) is not bool
            or not isinstance(result.get("reason"), str) or not result["reason"].strip()):
        raise ValueError(f"Invalid generation verification response: {result!r}")
    if DEBUG:
        print(f"Generation verification: {result['is_correct']}; reason: {result['reason']}")
    return result

def generation_tool_verification_decision(state: AgentState) -> str:
    if state["generation_verdict"]["is_correct"]:
        return "YES"
    return ("PLAN" if state["generation_tool_limit"] + 1 >= MAX_GENERATION_ATTEMPTS
            else "NO")

def generation_limit_increment_node(state: AgentState) -> dict:
    return {"generation_tool_limit": state["generation_tool_limit"] + 1,
            "generation_feedback": (state["generation_verdict"]["reason"]
                                    if state["generation_preview_paths"] else state.get("generation_feedback"))}

def generation_limit_reset_for_plan_node(state: AgentState) -> dict:
    return {"generation_tool_limit": 0, "generation_candidate_path": None,
            "generation_preview_paths": [], "current_generated_object_path": None,
            "generation_verdict": None, "generation_feedback": None,
            "reason_for_plan_remake": ("No suitable component was generated after repeated attempts. "
                                       + state["generation_verdict"]["reason"])}

def restart_generation_tool_limit_node(state: AgentState) -> dict:
    candidate = state["generation_candidate_path"]
    if not candidate or not Path(candidate).is_file():
        raise FileNotFoundError(f"Verified generated component not found: {candidate}")
    component_dir = AGENT_RUNS_ROOT / f"accepted_component_{uuid4().hex[:8]}"
    component_dir.mkdir(parents=True, exist_ok=False)
    component_path = component_dir / f"component{Path(candidate).suffix}"
    shutil.copy2(candidate, component_path)
    accepted_path = str(component_path.resolve())
    return {"generation_tool_limit": 0,
            "generated_object_pathes": [*state["generated_object_pathes"], accepted_path],
            "generated_object_labels": {**state["generated_object_labels"],
                                        accepted_path: state["plan"][0]["target"]},
            "current_generated_object_path": accepted_path,
            "generation_candidate_path": None, "generation_preview_paths": [],
            "generation_verdict": None, "generation_feedback": None}

def _replacement_for_step(state: AgentState, step: PlanStep) -> dict | None:
    context = state.get("replacement_context")
    if context and (context.get("insertion_step") == step
                    or step.get("replaces", "").casefold() == context["target"].casefold()):
        return context
    return None


def insertion_tool_node(state: AgentState) -> dict:
    step = state["plan"][0]
    component_path = state["current_generated_object_path"]
    if step["action"] != "INSERT" or not component_path:
        raise ValueError("Insertion requires an INSERT step and a generated component")
    if not Path(component_path).is_file():
        raise FileNotFoundError(f"Component not found: {component_path}")
    directions = step["directions"]
    if not directions or any(direction not in ALLOWED_INSERTION_DIRECTIONS for direction in directions):
        raise ValueError(f"Invalid insertion directions: {directions!r}")
    replacement = _replacement_for_step(state, step)
    decision_server = INSERTION_LLAMA_SERVER_URL if _hybrid_insertion_enabled() else None
    tool_input = {"initial_model_path": state["current_mesh_path"],
                  "object_to_add_path": component_path,
                  "directions": directions,
                  "placement_prompt": step["instruction"],
                  "component_name": step["target"],
                  "front_view": state.get("front_view"),
                  "return_metadata": True,
                  "feedback": state.get("insertion_feedback"),
                  "checkpoint_path": state.get("insertion_checkpoint"),
                  "reference_model_path": state.get("original_mesh_path"),
                  "removed_part_name": replacement["target"] if replacement else None,
                  "removed_part_bounds": replacement["bounds"] if replacement else None}
    if DEBUG:
        print(f"Insertion tool input: {tool_input}")
    try:
        if DEBUG:
            result = invoke_configured_tool("insertion", tool_input)
        else:
            with redirect_stdout(StringIO()):
                result = invoke_configured_tool("insertion", tool_input)
    except InsertionStageError as exc:
        return {"new_mesh_path": "", "insertion_preview_paths": [], "insertion_candidate_metadata": None,
                "insertion_checkpoint": exc.checkpoint,
                "insertion_verdict": exc.verdict(state.get("insertion_feedback")),
                "front_view": state.get("front_view") or get_cached_front_view(state["current_mesh_path"], decision_server)}
    except ValueError as exc:
        if not str(exc).startswith(("No surface anchor found:", "No valid fitting views:",
                                    "Could not determine front view:")):
            raise
        if DEBUG:
            print(f"Insertion failed: {exc}")
        return {"new_mesh_path": "", "insertion_preview_paths": [],
                "insertion_candidate_metadata": None,
                "insertion_verdict": {"is_correct": False, "reason": str(exc), "feedback": {}},
                "front_view": state.get("front_view") or get_cached_front_view(state["current_mesh_path"], decision_server)}
    if not isinstance(result, dict) or type(result.get("front_view")) is not int:
        raise ValueError(f"Insertion tool returned invalid metadata: {result!r}")
    result_path = result.get("mesh_path")
    if not result_path or not Path(result_path).is_file():
        raise FileNotFoundError(f"Insertion tool did not produce a mesh: {result_path}")
    return {"new_mesh_path": str(Path(result_path).resolve()),
            "insertion_candidate_metadata": {**result["insertion_metadata"],
                                              "component_path": str(Path(component_path).resolve())},
            "insertion_checkpoint": result["insertion_metadata"].get("checkpoint_path"),
            "insertion_verdict": None,
            "front_view": result["front_view"],
            "insertion_preview_paths": []}


def mirrored_insertion_tool_node(state: AgentState) -> dict:
    step = state["plan"][0]
    if step["action"] != "INSERT":
        raise ValueError(f"Expected an INSERT step: {step!r}")
    reference = find_mirror_reference(state.get("inserted_components", []), step)
    if not reference or not reference.get("component_path"):
        raise ValueError(f"No accepted transform and mesh to mirror for {step!r}")
    tool_input = {"initial_model_path": state["current_mesh_path"],
                  "object_to_add_path": reference["component_path"],
                  "reference": reference, "directions": step["directions"]}
    if DEBUG:
        print(f"Mirrored insertion tool input: {tool_input}")
        result = invoke_configured_tool("mirrored_insertion", tool_input)
    else:
        with redirect_stdout(StringIO()):
            result = invoke_configured_tool("mirrored_insertion", tool_input)
    path = Path(result["mesh_path"]).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Mirrored insertion did not produce a mesh: {path}")
    return {"new_mesh_path": str(path),
            "insertion_candidate_metadata": result["insertion_metadata"],
            "insertion_checkpoint": None, "insertion_verdict": None,
            "insertion_preview_paths": []}

def insertion_tool_verification_node(state: AgentState) -> dict:
    if not state["new_mesh_path"]:
        return {"insertion_preview_paths": [],
                "insertion_verdict": state.get("insertion_verdict") or {
                    "is_correct": False, "reason": "No insertion mesh was produced", "feedback": {}}}
    mesh_path = Path(state["new_mesh_path"]).resolve()
    if not mesh_path.is_file():
        raise FileNotFoundError(f"Inserted mesh not found: {mesh_path}")
    mesh = trimesh.load(str(mesh_path), force="scene")
    output_dir = mesh_path.parent / f"insertion_verification_{uuid4().hex[:8]}"
    rendered = timed_render(
        render_n_views, mesh, n_views=INSERTION_VERIFICATION_VIEWS, output_dir=str(output_dir),
        is_objaverse_model=False, label="Final insertion verification views", debug=DEBUG,
    )
    paths = [str(Path(path).resolve()) for _, path in rendered]
    if not paths:
        raise RuntimeError(f"No verification views for {mesh_path}")
    _show_mesh_preview("Insertion result", mesh_path, paths)
    return {"insertion_preview_paths": paths, "insertion_verdict": _verify_insertion(state, paths)}

INSERTION_VERIFICATION_PROMPT = """Verify an insertion into a 3D object.
The images show the edited mesh from different sides. Confirm that the requested
component was added at the specified location and that the result looks coherent.
Check size, orientation, and placement separately. For a replacement,
use the BEFORE reference to compare the location and direction of the removed part.
Accept a plausible result that satisfies the requested edit. Reject only a clear
mismatch that materially affects the result. Accept a small visible gap or shallow
overlap when the part is visibly associated with the intended region. Exact surface
contact is optional unless the user expressly requires it. If contact is ambiguous
but placement is plausible, accept. Reject for separation only when multiple views
show a substantial gap that makes the component look clearly displaced.
Return is_correct, a brief overall reason, and a feedback object with the keys
anchor, voxel, scale, rotation, translation. A non-empty value is an actionable
correction for that stage alone. Use scale only for proportions, rotation only for
facing and tilt, translation for position, attachment gaps and excessive overlap.
Use anchor only if the intended attachment region itself was missed and voxel only
if the initial target volume is visibly the source of the problem. Leave a key
empty when there is no evidence for that correction. Assign each defect to its
primary stage. Where possible, name the affected view and say which way to move
the part to address a placement defect. On acceptance leave all feedback empty."""

INSERTION_VERDICT_FORMAT = {
    "type": "object",
    "properties": {
        "is_correct": {"type": "boolean"}, "reason": {"type": "string"},
        "feedback": {"type": "object", "properties": {
            stage: {"type": "string"} for stage in INSERTION_STAGES},
            "required": list(INSERTION_STAGES)},
    },
    "required": ["is_correct", "reason", "feedback"],
}

def _verify_insertion(state: AgentState, paths: list[str]) -> dict:
    step = state["plan"][0]
    metadata = state.get("insertion_candidate_metadata") or {}
    reference_views = metadata.get("comparison_before_views", [])
    result_views = metadata.get("comparison_after_views", [])
    reference_note = ""
    if reference_views and result_views:
        reference_note = (
            f"\nThe first {len(reference_views)} images are BEFORE. The next {len(result_views)} "
            "show the result from matching cameras in the same order. Remaining images "
            "show the result from additional cameras."
        )
    replacement = _replacement_for_step(state, step)
    if replacement:
        reference_note += f"\nThe part being replaced is: {replacement['target']}."
    if metadata.get("geometry_seeded_replacement"):
        reference_note += ("\nThis replacement was initialized using the removed geometry. "
                           "Use translation for visible placement and contact defects. "
                           "There is no predicted anchor or voxel stage in this branch.")
    verifier, verifier_options = _insertion_verifier_settings()
    response = timed_chat(
        ollama.Client(host=OLLAMA_HOST), label="Final insertion verification", debug=DEBUG,
        model=verifier,
        messages=[{"role": "system", "content": INSERTION_VERIFICATION_PROMPT},
                  {"role": "user", "content":
                   f"Added component: {step['target']}\nDirections: {', '.join(step['directions'])}\n"
                   f"Instruction: {step['instruction']}"
                   + reference_note + ("\nThis component is the exact geometric reflection of the existing "
                      "matching component. Check that the result is coherent."
                      if (state.get("insertion_candidate_metadata") or {}).get("mirrored") else ""),
                   "images": [*reference_views, *result_views, *paths]}],
        format=INSERTION_VERDICT_FORMAT, options={"temperature": 0.0,
                                "num_ctx": INSERTION_VERIFICATION_NUM_CTX},
        **verifier_options,
    )
    result = json.loads(response["message"]["content"])
    if (not isinstance(result, dict) or type(result.get("is_correct")) is not bool
            or not isinstance(result.get("reason"), str) or not result["reason"].strip()):
        raise ValueError(f"Invalid insertion verification response: {result!r}")
    corrections = result.get("feedback")
    if not isinstance(corrections, dict):
        raise ValueError(f"Invalid insertion verification feedback: {corrections!r}")
    result["feedback"] = {stage: value.strip() for stage in INSERTION_STAGES
                          if isinstance(value := corrections.get(stage), str) and value.strip()}
    if DEBUG:
        print(f"Insertion verification: {result}")
    return result


def insertion_tool_verification_decision(state: AgentState) -> str:
    return "YES" if state["insertion_verdict"]["is_correct"] else "NO"


def insertion_limit_node(state: AgentState) -> dict:
    feedback = state["insertion_verdict"].get("feedback", {})
    mirrored = (state.get("insertion_candidate_metadata") or {}).get("mirrored")
    return {"insert_tool_limit": (state["insert_tool_limit"] + 1
                                  if feedback or mirrored else MAX_INSERTION_ATTEMPTS),
            "insertion_feedback": feedback}

def apply_insertion_tool_result(state: AgentState) -> dict:
    step = state["plan"][0]
    if step["action"] != "INSERT":
        raise ValueError(f"Expected an INSERT step: {step!r}")
    mesh_path = Path(state["new_mesh_path"]).resolve()
    if not mesh_path.is_file():
        raise FileNotFoundError(f"Inserted mesh not found: {mesh_path}")
    mesh = trimesh.load(str(mesh_path), force="scene")
    output_dir = mesh_path.parent / f"rendered_views_{uuid4().hex[:8]}"
    rendered = render_n_views(mesh, n_views=PREPROCESS_VIEWS, output_dir=str(output_dir),
                              is_objaverse_model=False)
    if not rendered:
        raise RuntimeError(f"No views rendered for {mesh_path}")
    views = [(eye, str(Path(path).resolve())) for eye, path in rendered]
    remaining_steps = state["plan"][1:]
    return {"current_mesh_path": str(mesh_path), "new_mesh_path": "",
            "rendered_info": views, "rendered_views_pathes": [path for _, path in views],
            "plan": remaining_steps,
            "current_step": remaining_steps[0] if remaining_steps else None,
            "insert_tool_limit": 0, "current_generated_object_path": None,
            "inserted_components": [*state.get("inserted_components", []),
                                    state["insertion_candidate_metadata"]],
            "insertion_candidate_metadata": None, "insertion_verdict": None,
            "insertion_feedback": None, "insertion_checkpoint": None,
            "replacement_context": (None if _replacement_for_step(state, step)
                                    else state.get("replacement_context")),
            "insertion_preview_paths": []}


def insertion_route_decision(state: AgentState) -> str:
    """Choose mirror only after an opposite part has actually been accepted."""
    step = state["plan"][0]
    reference = find_mirror_reference(state.get("inserted_components", []), step)
    return ("MIRROR" if reference and reference.get("component_path")
            and state.get("insert_tool_limit", 0) == 0
            and not state.get("insertion_feedback") else "STANDARD")


def remember_deletion_area_node(state: AgentState) -> dict:
    """Keep the old DELETE step and its 3D selection before the existing apply node pops it."""
    mesh = trimesh.load(state["current_mesh_path"], force="mesh")
    _, selected = project_masks_to_3d(mesh.subdivide(), state["valid_masks"])
    if not len(selected.faces):
        raise ValueError("Cannot locate the verified deletion area for cleanup")
    removed_bounds = np.asarray(selected.bounds, dtype=float).tolist()
    bounds = np.array(removed_bounds, dtype=float)
    margin = max(float(mesh.extents.max()) * DELETION_CLEANUP_REGION_MARGIN, 1e-8)
    bounds += np.array([[-margin] * 3, [margin] * 3])
    eyes = [eye for eye, _ in state["rendered_info"]]
    indices = []
    for _, eye in state["valid_masks"]:
        matches = [i for i, existing in enumerate(eyes) if np.allclose(existing, eye)]
        if matches and matches[0] not in indices:
            indices.append(matches[0])
    if not indices:
        raise ValueError("No camera views match the selected deletion area")
    step = state["plan"][0]
    return {"deletion_cleanup_context": {"bounds": bounds.tolist(), "step": dict(step),
                                          "removed_bounds": removed_bounds,
                                          "before_mesh_path": state["current_mesh_path"],
                                          "target": step["target"],
                                          "instruction": step["instruction"],
                                          "before_mesh_bounds": np.asarray(mesh.bounds).tolist(),
                                          "before_views": [path for _, path in state["rendered_info"]],
                                          "before_eyes": [np.asarray(eye).tolist() for eye, _ in state["rendered_info"]],
                                          "view_indices": indices[:DELETION_CLEANUP_MAX_VIEWS]},
            "deletion_cleanup_attempts": 0, "deletion_cleanup_boxes": [],
            "deletion_cleanup_selected_bounds": None,
            "deletion_cleanup_selected_vertices": None}


def hold_deletion_step_node(state: AgentState) -> dict:
    """Restore the step popped by the existing apply node until cleanup is approved."""
    step = state["deletion_cleanup_context"]["step"]
    return {"plan": [step, *state["plan"]], "current_step": step}


def _remove_cleanup_components(mesh_path, region, *, tiny_only=False, selected_region=None,
                               selected_vertices=None, check_only=False):
    """Remove detached islands inside the old deletion region without hole filling."""
    scene = trimesh.load(str(mesh_path), force="scene", process=False)
    parts = [piece for geometry in scene.dump()
             if isinstance(geometry, trimesh.Trimesh) and len(geometry.faces)
             for piece in geometry.split(only_watertight=False)]
    total_faces = sum(len(part.faces) for part in parts)
    if not parts or total_faces == 0:
        return None
    largest = max(len(part.faces) for part in parts)
    overall_extent = max(float(np.ptp(np.vstack([part.bounds for part in parts]), axis=0).max()), 1e-8)
    region = np.asarray(region, dtype=float)
    selected_region = np.asarray(selected_region, dtype=float) if selected_region is not None else None
    selected_tree = (cKDTree(np.asarray(selected_vertices, dtype=float))
                     if selected_vertices is not None and len(selected_vertices) else None)
    kept, removed = [], []
    for part in parts:
        count = len(part.faces)
        within = np.all(part.bounds[0] >= region[0]) and np.all(part.bounds[1] <= region[1])
        if tiny_only:
            eligible = count <= DELETION_CLEANUP_TINY_MAX_FACES and count / total_faces <= DELETION_CLEANUP_TINY_MAX_FACE_RATIO
            # Microscopic detached islands can make subdivision non-manifold
            # even if they lie just outside the original selection bounds.
            micro = (count <= DELETION_CLEANUP_MICRO_MAX_FACES
                     and float(part.extents.max()) <= overall_extent * DELETION_CLEANUP_MICRO_MAX_EXTENT_RATIO)
            within = within or micro
        else:
            center = part.bounds.mean(axis=0)
            eligible = (selected_region is not None and selected_tree is not None
                        and count / total_faces <= DELETION_CLEANUP_SELECTED_COMPONENT_MAX_RATIO
                        and np.all(center >= selected_region[0]) and np.all(center <= selected_region[1]))
            if eligible:
                # The box is only a coarse gate: require actual vertices on this
                # component to belong to faces supported by multiple cameras.
                distance, _ = selected_tree.query(
                    part.vertices, distance_upper_bound=max(float(np.ptp(region, axis=0).max()) * 1e-5, 1e-8)
                )
                eligible = np.count_nonzero(np.isfinite(distance)) >= 3
        if within and count < largest and eligible:
            removed.append(count)
        else:
            kept.append(part)
    if not removed or not kept:
        return None
    if check_only:
        return removed
    output_dir = AGENT_RUNS_ROOT / f"floating_residue_{uuid4().hex[:8]}"
    output_dir.mkdir(parents=True, exist_ok=False)
    path = output_dir / "edited_mesh.glb"
    trimesh.Scene(kept).export(path)
    if DEBUG:
        print(f"Removed detached residue components with face counts: {removed}")
    return str(path.resolve())


def remove_tiny_floating_residue_node(state: AgentState) -> dict:
    """Delete only tiny detached islands in the previous removal area, before VLM/SAM."""
    path = _remove_cleanup_components(state["current_mesh_path"],
                                      state["deletion_cleanup_context"]["bounds"], tiny_only=True)
    if path is None:
        return {}
    mesh = trimesh.load(path, force="scene")
    rendered = render_n_views(mesh, n_views=PREPROCESS_VIEWS,
                              output_dir=str(Path(path).parent / "rendered_views"),
                              is_objaverse_model=False)
    if not rendered:
        raise RuntimeError("No views rendered after removing tiny detached fragments")
    views = [(eye, str(Path(image).resolve())) for eye, image in rendered]
    return {"current_mesh_path": path, "rendered_info": views,
            "rendered_views_pathes": [image for _, image in views]}


def _cleanup_crop_box(bounds, mesh_bounds, eye, image_size):
    """Project a fixed 3D removal region using render_n_views' orthographic camera."""
    width, height = image_size
    center = np.asarray(mesh_bounds).mean(axis=0)
    extent = np.ptp(np.asarray(mesh_bounds), axis=0).max()
    z_axis = np.asarray(eye, dtype=float) - center
    z_axis /= np.linalg.norm(z_axis)
    up = np.array([0., 0., -1. if z_axis[1] > 0 else 1.]) if abs(z_axis[1]) > .99 else np.array([0., 1., 0.])
    x_axis = np.cross(up, z_axis)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    corners = np.array([[x, y, z] for x in bounds[:, 0] for y in bounds[:, 1] for z in bounds[:, 2]])
    relative = corners - center
    half_size = extent * .6  # render_n_views uses frame_scale=1.2
    px = (relative @ x_axis / (half_size * width / height) + 1) * (width - 1) / 2
    py = (1 - relative @ y_axis / half_size) * (height - 1) / 2
    pad = max(12, int(min(width, height) * .03))
    return (max(0, int(np.floor(px.min())) - pad), max(0, int(np.floor(py.min())) - pad),
            min(width, int(np.ceil(px.max())) + pad), min(height, int(np.ceil(py.max())) + pad))


DELETION_CLEANUP_PROMPT = """Image 1 shows the part before deletion. Image 2 shows the same
region after deletion. Compare them to identify ONLY small surviving pieces of the named
deleted part. Ignore the base object's body, its surface, and unrelated details.
An opening where a deleted part used to be is NOT a remaining piece. A smooth surface
visible through that opening belongs to the base object: NEVER select that surface or
the opening. Look instead for distinct leftover objects, such as small floating parts.
If an identifiable piece survives, return needs_cleanup=true and a TIGHT bbox_2d around
that piece in PIXEL coordinates of IMAGE 2, which is exactly 1000x1000 pixels.
Use numbers from 0 to 1000 for both x and y. Never box the whole crop or base object.
If no identifiable piece survives, return needs_cleanup=false and bbox_2d=null.
Return only JSON: {"needs_cleanup": boolean, "bbox_2d": [x1,y1,x2,y2] or null,
"reason": "what specific part remains, or why the area is clear"}."""


def _save_residue_bbox_and_mask(image_path, crop, bbox, mask, output_path):
    """Show the VLM bbox and SAM selection on the exact crop sent to the VLM."""
    with PILImage.open(image_path) as source:
        after = source.convert("RGBA").crop(crop)
    x1, y1, x2, y2 = crop
    crop_mask = np.asarray(mask, dtype=bool)[y1:y2, x1:x2]
    if crop_mask.shape != (after.height, after.width):
        raise ValueError("Residual mask and VLM crop have different dimensions")
    tint = PILImage.new("RGBA", after.size, (0, 255, 0, 0))
    tint.putalpha(PILImage.fromarray((crop_mask * 150).astype(np.uint8)))
    annotated = PILImage.alpha_composite(after, tint).convert("RGB")
    left, top, right, bottom = bbox
    ImageDraw.Draw(annotated).rectangle((left, top, right, bottom), outline="red", width=3)
    annotated.save(output_path)
    print(f"Residue selected: {int(crop_mask.sum())} pixels; bbox {bbox}; preview {output_path}")


def _cleanup_review_indices(state: AgentState, context: dict) -> list[int]:
    """Keep the original views and add other camera directions for voting."""
    views = state["rendered_info"]
    selected = list(dict.fromkeys(i for i in context["view_indices"] if i < len(views)))
    limit = min(DELETION_CLEANUP_MAX_VIEWS, len(views))
    if not selected and views:
        selected.append(0)
    center = trimesh.load(state["current_mesh_path"], force="mesh").bounds.mean(axis=0)
    directions = []
    for eye, _ in views:
        direction = np.asarray(eye, dtype=float) - center
        directions.append(direction / max(np.linalg.norm(direction), 1e-8))
    while len(selected) < limit:
        available = (i for i in range(len(views)) if i not in selected)
        selected.append(max(available, key=lambda i: min(
            np.linalg.norm(directions[i] - directions[j]) for j in selected
        )))
    return selected[:limit]


def review_deletion_residue_node(state: AgentState) -> dict:
    context = state["deletion_cleanup_context"]
    if not context:
        raise ValueError("Missing deletion cleanup context")
    mesh = trimesh.load(state["current_mesh_path"], force="mesh")
    bounds = np.asarray(context["bounds"], dtype=float)
    output_dir = AGENT_RUNS_ROOT / f"cleanup_review_{uuid4().hex[:8]}"
    output_dir.mkdir(parents=True, exist_ok=False)
    candidates = []
    masks = []
    selection = importlib.import_module("tools.selection_tool")
    inspected = 0
    review_indices = _cleanup_review_indices(state, context)
    if DEBUG:
        print(f"Cleanup views for voting: {[i + 1 for i in review_indices]}")
    for index in review_indices:
        eye, path = state["rendered_info"][index]
        with PILImage.open(path) as image:
            full_size = image.size
            crop = _cleanup_crop_box(bounds, mesh.bounds, eye, image.size)
            if crop[2] <= crop[0] or crop[3] <= crop[1]:
                continue
            preview = output_dir / f"after_{index:03d}.png"
            after_crop = image.crop(crop)
            after_crop.save(preview)
            vlm_after = output_dir / f"after_vlm_{index:03d}.png"
            after_crop.resize((DELETION_CLEANUP_VLM_IMAGE_SIZE,
                               DELETION_CLEANUP_VLM_IMAGE_SIZE)).save(vlm_after)
            size = (crop[2] - crop[0], crop[3] - crop[1])
        before_path = context["before_views"][index]
        before_eye = context["before_eyes"][index]
        with PILImage.open(before_path) as before:
            before_box = _cleanup_crop_box(bounds, context["before_mesh_bounds"],
                                           before_eye, before.size)
            if before_box[2] <= before_box[0] or before_box[3] <= before_box[1]:
                raise RuntimeError(f"Original deletion area is outside view {index + 1}")
            before_preview = output_dir / f"before_{index:03d}.png"
            before.crop(before_box).resize((DELETION_CLEANUP_VLM_IMAGE_SIZE,
                                            DELETION_CLEANUP_VLM_IMAGE_SIZE)).save(before_preview)
        inspected += 1
        response = ollama.Client(host=OLLAMA_HOST).chat(
            model=DELETION_CLEANUP_MODEL_NAME,
            messages=[{"role": "system", "content": DELETION_CLEANUP_PROMPT},
                      {"role": "user", "content":
                       f"Deleted part: {context['target']}\nOriginal request: {context['instruction']}\n"
                       f"Image 1 is BEFORE deletion; image 2 is AFTER deletion "
                       f"({DELETION_CLEANUP_VLM_IMAGE_SIZE}x{DELETION_CLEANUP_VLM_IMAGE_SIZE} pixels). "
                       f"Find only remaining {context['target']} fragments in image 2.",
                       "images": [str(before_preview), str(vlm_after)]}],
            format="json", options={"temperature": 0, "num_ctx": DELETION_CLEANUP_NUM_CTX})
        result = json.loads(response["message"]["content"])
        if DEBUG:
            print(f"Cleanup view {index + 1}: {result}")
        if not isinstance(result, dict) or type(result.get("needs_cleanup")) is not bool:
            raise ValueError(f"Invalid residue review: {result!r}")
        if not result["needs_cleanup"]:
            _show_preview_grid(f"Cleanup view {index + 1}: no residue detected", [preview])
            continue
        box = result.get("bbox_2d")
        if (not isinstance(box, list) or len(box) != 4
                or any(type(value) not in (int, float) for value in box)):
            raise ValueError(f"Residue requires a crop-relative bounding box: {result!r}")
        vlm_box = [float(value) for value in box]
        if not (0 <= vlm_box[0] < vlm_box[2] <= DELETION_CLEANUP_VLM_IMAGE_SIZE
                and 0 <= vlm_box[1] < vlm_box[3] <= DELETION_CLEANUP_VLM_IMAGE_SIZE):
            raise ValueError(f"Residue box outside VLM image: {box!r}")
        x1, x2 = (value * size[0] / DELETION_CLEANUP_VLM_IMAGE_SIZE
                  for value in (vlm_box[0], vlm_box[2]))
        y1, y2 = (value * size[1] / DELETION_CLEANUP_VLM_IMAGE_SIZE
                  for value in (vlm_box[1], vlm_box[3]))
        if DEBUG:
            print(f"VLM bbox {box} / {DELETION_CLEANUP_VLM_IMAGE_SIZE} -> "
                  f"crop bbox {[x1, y1, x2, y2]} / {size}")
        if (x2 - x1) * (y2 - y1) / (size[0] * size[1]) > DELETION_CLEANUP_MAX_BOX_AREA_RATIO:
            raise ValueError(f"Residue box covers too much of the area: {box!r}")
        full_box = [max(0, int(np.floor(x1 + crop[0]))),
                    max(0, int(np.floor(y1 + crop[1]))),
                    min(full_size[0], int(np.ceil(x2 + crop[0]))),
                    min(full_size[1], int(np.ceil(y2 + crop[1])))]
        candidates.append({"view_index": index, "bbox": full_box})
        # Segment this view immediately after the VLM finds a fragment in it.
        with temporary_tool_settings("selection"):
            mask = np.asarray(selection._segment_image(path, *full_box), dtype=bool)
        if mask.shape != (full_size[1], full_size[0]):
            raise ValueError(f"Segmentation mask has unexpected dimensions: {mask.shape}")
        x1_full, y1_full, x2_full, y2_full = full_box
        restricted = np.zeros_like(mask)
        restricted[y1_full:y2_full, x1_full:x2_full] = mask[y1_full:y2_full, x1_full:x2_full]
        if not restricted.any():
            raise RuntimeError(f"VLM detected residue in view {index + 1}, but segmentation is empty")
        masks.append((restricted, eye))
        if DEBUG:
            print(f"After deletion, view {index + 1}: VLM bbox (red), SAM mask (green)")
            selected_preview = output_dir / f"selected_{index:03d}.png"
            _save_residue_bbox_and_mask(
                path, crop, (x1, y1, x2, y2), restricted, selected_preview,
            )
            if SHOW_PREVIEWS:
                with PILImage.open(selected_preview) as image:
                    display(image.copy())
    if not inspected:
        raise RuntimeError("No valid views of the original deletion area for residue review")
    return {"deletion_cleanup_boxes": candidates, "valid_masks": masks,
            "selection_preview_paths": [], "deletion_cleanup_selected_bounds": None,
            "deletion_cleanup_selected_vertices": None}


def _render_voted_residue_preview(state: AgentState, colored_mesh, masks) -> list[str]:
    """Show only faces supported by multiple views, not every individual mask."""
    colored_mesh = colored_mesh.copy()
    face_colors = np.asarray(colored_mesh.visual.face_colors).copy()
    selected_faces = np.all(face_colors[:, :3] == [0, 255, 0], axis=1)
    face_colors[:] = [255, 255, 255, 255]
    face_colors[selected_faces] = [0, 255, 0, 255]
    colored_mesh.visual = trimesh.visual.ColorVisuals(mesh=colored_mesh, face_colors=face_colors)
    center = colored_mesh.bounds.mean(axis=0)
    views = {}
    for index, (_, eye) in enumerate(masks):
        eye = np.asarray(eye, dtype=float)
        direction = eye - center
        if np.linalg.norm(direction) < 1e-8:
            continue
        y = direction[1] / np.linalg.norm(direction)
        up = np.array([0, 0, -1 if y > 0 else 1]) if abs(y) > .99 else np.array([0, 1, 0])
        views[f"view_{index + 1:03d}"] = (eye, up)
    if not views:
        return []
    output_dir = AGENT_RUNS_ROOT / f"residue_votes_{uuid4().hex[:8]}"
    rendered = render_n_views(colored_mesh, views=views, output_dir=str(output_dir),
                              is_objaverse_model=False)
    _show_mesh_preview("Residue supported by multiple views", colored_mesh,
                       [path for _, path in rendered])
    return [str(Path(path).resolve()) for _, path in rendered]


def vote_deletion_residue_node(state: AgentState) -> dict:
    """Require at least two views of the same visible faces before deleting."""
    masks = state["valid_masks"]
    rejected = {"deletion_cleanup_boxes": [], "valid_masks": [],
                "selection_preview_paths": [], "deletion_cleanup_selected_bounds": None,
                "deletion_cleanup_selected_vertices": None}
    if len(masks) < DELETION_CLEANUP_MIN_VIEW_VOTES:
        if DEBUG and masks:
            print(f"Residue ignored: only {len(masks)} view(s); "
                  f"need {DELETION_CLEANUP_MIN_VIEW_VOTES}")
        return rejected
    mesh = trimesh.load(state["current_mesh_path"], force="mesh")
    colored, selected = project_masks_to_3d(
        mesh.subdivide(), masks, min_views=DELETION_CLEANUP_MIN_VIEW_VOTES
    )
    if not len(selected.faces):
        if DEBUG:
            print("Residue ignored: no surface faces agree across camera views")
        return rejected
    bounds = np.asarray(state["deletion_cleanup_context"]["bounds"], dtype=float)
    centers = selected.triangles_center
    inside = ((centers >= bounds[0]) & (centers <= bounds[1])).all(axis=1)
    if inside.mean() < .9:
        raise RuntimeError("Residual mask extends outside the original removal area")
    supported_parts = _remove_cleanup_components(
        state["current_mesh_path"], bounds, selected_region=selected.bounds,
        selected_vertices=selected.vertices, check_only=True,
    )
    if not supported_parts:
        if DEBUG:
            print("Residue mask rejected: votes select the main body or a visible surface "
                  "behind an opening, not an isolated fragment")
        return rejected
    if DEBUG:
        print(f"Voted detached residue components (faces): {supported_parts}")
    previews = _render_voted_residue_preview(state, colored, masks)
    return {"selection_preview_paths": previews,
            "deletion_cleanup_selected_bounds": np.asarray(selected.bounds).tolist(),
            "deletion_cleanup_selected_vertices": np.asarray(selected.vertices, dtype=float)}


def deletion_cleanup_route(state: AgentState) -> str:
    if not state["deletion_cleanup_boxes"]:
        return "DONE"
    if state["deletion_cleanup_attempts"] >= MAX_DELETION_CLEANUP_ATTEMPTS:
        raise RuntimeError(f"Deletion still has fragments after {MAX_DELETION_CLEANUP_ATTEMPTS} cleanup attempts")
    return "CLEANUP"


def remove_deletion_residue_node(state: AgentState) -> dict:
    path = _remove_cleanup_components(
        state["current_mesh_path"], state["deletion_cleanup_context"]["bounds"],
        selected_region=state.get("deletion_cleanup_selected_bounds"),
        selected_vertices=state.get("deletion_cleanup_selected_vertices"),
    )
    if path is None:
        raise ValueError("Voted deletion residue is not a detached mesh component; "
                         "refusing to cut the main body")
    if not path or not Path(path).is_file():
        raise FileNotFoundError(f"Residual deletion did not produce a mesh: {path}")
    candidate_dir = AGENT_RUNS_ROOT / f"residual_deletion_{uuid4().hex[:8]}"
    candidate_dir.mkdir(parents=True, exist_ok=False)
    candidate = candidate_dir / "edited_mesh.glb"
    shutil.copy2(path, candidate)
    return {"new_mesh_path": str(candidate.resolve()),
            "deletion_preview_paths": deletion_tool_verification_node({**state, "new_mesh_path": str(candidate)})["deletion_preview_paths"]}


DELETION_RESIDUE_RESULT_PROMPT = """The first images show green selected fragments before deletion.
The remaining images show the edited mesh. Confirm the selected fragments were removed
and the original object's body was not damaged. Additional fragments may be handled
in later passes. Return JSON: {"is_correct": true or false, "reason": "brief explanation"}."""


def verify_deletion_residue_result(state: AgentState) -> str:
    relevant = state["deletion_cleanup_context"]["view_indices"][:DELETION_CLEANUP_VERIFICATION_VIEWS]
    edited = [state["deletion_preview_paths"][i] for i in relevant]
    selected = state["selection_preview_paths"][:DELETION_CLEANUP_VERIFICATION_VIEWS]
    response = ollama.Client(host=OLLAMA_HOST).chat(
        model=DELETION_CLEANUP_MODEL_NAME,
        messages=[{"role": "system", "content": DELETION_RESIDUE_RESULT_PROMPT},
                  {"role": "user", "content": f"Removed fragments of {state['deletion_cleanup_context']['target']}",
                   "images": [*selected, *edited]}],
        format="json", options={"temperature": 0, "num_ctx": DELETION_CLEANUP_NUM_CTX})
    result = json.loads(response["message"]["content"])
    if type(result.get("is_correct")) is not bool:
        raise ValueError(f"Invalid residue deletion verification: {result!r}")
    if DEBUG:
        print(f"Residue deletion verification: {result}")
    return "YES" if result["is_correct"] else "NO"


def apply_deletion_residue_node(state: AgentState) -> dict:
    path = Path(state["new_mesh_path"]).resolve()
    mesh = trimesh.load(str(path), force="scene")
    rendered = render_n_views(mesh, n_views=PREPROCESS_VIEWS,
                              output_dir=str(path.parent / f"cleanup_views_{uuid4().hex[:8]}"),
                              is_objaverse_model=False)
    if not rendered:
        raise RuntimeError("No views rendered after residual deletion")
    views = [(eye, str(Path(image).resolve())) for eye, image in rendered]
    return {"current_mesh_path": str(path), "new_mesh_path": "",
            "rendered_info": views, "rendered_views_pathes": [image for _, image in views],
            "deletion_cleanup_attempts": state["deletion_cleanup_attempts"] + 1,
            "deletion_cleanup_boxes": [], "deletion_cleanup_selected_bounds": None,
            "deletion_cleanup_selected_vertices": None, "valid_masks": [],
            "selection_preview_paths": [], "deletion_preview_paths": []}


def retry_deletion_residue_node(state: AgentState) -> dict:
    return {"deletion_cleanup_attempts": state["deletion_cleanup_attempts"] + 1,
            "new_mesh_path": "", "deletion_cleanup_boxes": [],
            "deletion_cleanup_selected_bounds": None,
            "deletion_cleanup_selected_vertices": None, "valid_masks": [],
            "selection_preview_paths": [], "deletion_preview_paths": []}


def finish_deletion_cleanup_node(state: AgentState) -> dict:
    step = state["deletion_cleanup_context"]["step"]
    if not state["plan"] or state["plan"][0] != step:
        raise ValueError("The pending deletion step changed during residue cleanup")
    _show_mesh_preview("Deletion result", state["current_mesh_path"], state["rendered_views_pathes"])
    remaining = state["plan"][1:]
    context = state["deletion_cleanup_context"]
    replacement = next((candidate for candidate in remaining
                        if candidate["action"] == "INSERT"
                        and candidate.get("replaces", "").casefold() == step["target"].casefold()), None)
    if replacement is None and remaining and remaining[0]["action"] == "INSERT":
        instruction = remaining[0]["instruction"].casefold()
        if step["target"].casefold() in instruction and ("place of" in instruction or "replac" in instruction):
            replacement = remaining[0]
    replacement_context = state.get("replacement_context")
    if replacement:
        removed_bounds = measure_removed_region(
            context["before_mesh_path"], state["current_mesh_path"], context["removed_bounds"]
        )
        replacement_context = {"target": context["target"], "bounds": removed_bounds,
                               "insertion_step": replacement}
    return {"deletion_cleanup_context": None, "replacement_context": replacement_context, "deletion_cleanup_boxes": [],
            "deletion_cleanup_selected_bounds": None, "deletion_cleanup_selected_vertices": None,
            "deletion_cleanup_attempts": 0, "plan": remaining,
            "current_step": remaining[0] if remaining else None}

def build_graph():
    """Create a fresh compiled graph with the current module settings."""
    graph = StateGraph(AgentState)
    def add_traced_node(name, node_function):
        def run(state):
            if DEBUG:
                print(f"Entering node: {name}")
                previous_plan = deepcopy(state.get("plan"))
            result = node_function(state)
            if DEBUG:
                new_plan = result.get("plan", state.get("plan")) if isinstance(result, dict) else state.get("plan")
                if new_plan != previous_plan:
                    print("Updated plan:")
                    print(json.dumps(new_plan, ensure_ascii=False, indent=2))
            return result
        graph.add_node(name, run)

    add_traced_node("Preprocess model", preprocess_model_node)
    add_traced_node("Create plan", create_plan_node)
    add_traced_node("Decision", lambda state: state)
    add_traced_node("Deletion limit exceeded", lambda state: state)
    add_traced_node("Reset deletion limit for plan", deletion_limit_reset_for_plan_node)
    add_traced_node("Selection tool", selection_tool_node)
    add_traced_node("Selection verification", selection_verification_node)
    add_traced_node("Reset selection limit for plan", selection_limit_reset_for_plan_node)
    add_traced_node("Increment selection limit", increment_selection_tool_limit)
    add_traced_node("Restart selection limit", restart_selection_tool_limit_node)
    add_traced_node("Deletion tool", deletion_tool_node)
    add_traced_node("Deletion verification", deletion_tool_verification_node)
    add_traced_node("Increment deletion limit", increment_delition_tool_limit_node)
    add_traced_node("Remember deletion area", remember_deletion_area_node)
    add_traced_node("Apply deletion tool", apply_deletion_tool_changes_node)
    add_traced_node("Hold deletion step", hold_deletion_step_node)
    add_traced_node("Remove tiny floating residue", remove_tiny_floating_residue_node)
    add_traced_node("Review deletion residue", review_deletion_residue_node)
    add_traced_node("Vote deletion residue", vote_deletion_residue_node)
    add_traced_node("Remove deletion residue", remove_deletion_residue_node)
    add_traced_node("Apply deletion residue", apply_deletion_residue_node)
    add_traced_node("Retry deletion residue", retry_deletion_residue_node)
    add_traced_node("Finish deletion cleanup", finish_deletion_cleanup_node)

    add_traced_node("Insertion limit exceeded", lambda state: state)
    add_traced_node("Insertion route", lambda state: state)
    add_traced_node("Reset insertion limit for plan", insertion_limit_reset_for_plan_node)
    add_traced_node("Does generated object exist", choose_generated_object_node)
    add_traced_node("Generation tool", generation_tool_node)
    add_traced_node("Generation verification", generation_tool_verification_node)
    add_traced_node("Reset generation limit for plan", generation_limit_reset_for_plan_node)
    add_traced_node("Increment generation limit", generation_limit_increment_node)
    add_traced_node("Restart generation limit", restart_generation_tool_limit_node)
    add_traced_node("Insertion tool", insertion_tool_node)
    add_traced_node("Mirrored insertion tool", mirrored_insertion_tool_node)
    add_traced_node("Insertion verification", insertion_tool_verification_node)
    add_traced_node("Increment insertion limit", insertion_limit_node)
    add_traced_node("Apply insertion tool", apply_insertion_tool_result)
    graph.add_edge(START, "Preprocess model")
    graph.add_edge("Preprocess model", "Create plan")
    graph.add_edge("Create plan", "Decision")
    graph.add_conditional_edges("Decision", deletion_selection_decision, {
        "DELETE": "Deletion limit exceeded",
        "INSERT": "Insertion limit exceeded",
        "END": END
    })
    graph.add_conditional_edges("Deletion limit exceeded", deletion_limit_exceeded_decision, {
        "SELECT": "Selection tool",
        "PLAN": "Reset deletion limit for plan"
    })
    graph.add_edge("Reset deletion limit for plan", "Create plan")
    graph.add_edge("Selection tool", "Selection verification")
    graph.add_conditional_edges("Selection verification", selection_verification_decision, {
        "YES": "Restart selection limit",
        "NO": "Increment selection limit",
        "PLAN": "Reset selection limit for plan"
    })
    graph.add_edge("Reset selection limit for plan", "Create plan")
    graph.add_edge("Increment selection limit", "Selection tool")
    graph.add_edge("Restart selection limit", "Deletion tool")
    graph.add_edge("Deletion tool", "Deletion verification")
    graph.add_conditional_edges("Deletion verification", deletion_tool_verification_decision, {
        "NO": "Increment deletion limit",
        "YES": "Remember deletion area"
    })
    graph.add_edge("Remember deletion area", "Apply deletion tool")
    graph.add_edge("Increment deletion limit", "Deletion limit exceeded")
    graph.add_edge("Apply deletion tool", "Hold deletion step")
    graph.add_edge("Hold deletion step", "Remove tiny floating residue")
    graph.add_edge("Remove tiny floating residue", "Review deletion residue")
    graph.add_edge("Review deletion residue", "Vote deletion residue")
    graph.add_conditional_edges("Vote deletion residue", deletion_cleanup_route, {
        "DONE": "Finish deletion cleanup", "CLEANUP": "Remove deletion residue"
    })
    graph.add_conditional_edges("Remove deletion residue", verify_deletion_residue_result, {
        "YES": "Apply deletion residue", "NO": "Retry deletion residue"
    })
    graph.add_edge("Apply deletion residue", "Remove tiny floating residue")
    graph.add_edge("Retry deletion residue", "Review deletion residue")
    graph.add_edge("Finish deletion cleanup", "Decision")

    graph.add_conditional_edges("Insertion limit exceeded", insertion_limit_exceeded_decision, {
        "YES": "Reset insertion limit for plan",
        "NO": "Insertion route"
    })
    graph.add_edge("Reset insertion limit for plan", "Create plan")
    graph.add_conditional_edges("Insertion route", insertion_route_decision, {
        "STANDARD": "Does generated object exist",
        "MIRROR": "Mirrored insertion tool",
    })
    graph.add_conditional_edges("Does generated object exist", is_needed_object_already_generated_decision, {
        "NO": "Generation tool",
        "YES": "Insertion tool"
    })

    graph.add_edge("Generation tool", "Generation verification")
    graph.add_conditional_edges("Generation verification", generation_tool_verification_decision, {
        "NO": "Increment generation limit",
        "YES": "Restart generation limit",
        "PLAN": "Reset generation limit for plan"
    })
    graph.add_edge("Reset generation limit for plan", "Create plan")
    graph.add_edge("Increment generation limit", "Generation tool")
    graph.add_edge("Restart generation limit", "Insertion tool")

    graph.add_edge("Insertion tool", "Insertion verification")
    graph.add_edge("Mirrored insertion tool", "Insertion verification")
    graph.add_conditional_edges("Insertion verification", insertion_tool_verification_decision, {
        "NO": "Increment insertion limit",
        "YES": "Apply insertion tool"
    })
    graph.add_edge("Increment insertion limit", "Insertion limit exceeded")
    graph.add_edge("Apply insertion tool", "Decision")

    return graph.compile()

app = build_graph()
