"""Mask-guided mesh deletion and CGAL hole filling.

Public interface (unchanged): deletion_tool(mesh_path, valid_masks_set).

The original notebook's exact surface editing stages are preserved:
1. Subdivide and project multiview masks onto faces.
2. Filter weak hits per original connected component and remove selected faces.
3. Clean small detached remnants from confidently selected components.
4. Identify deletion boundaries (diagnostic) and the true welded holes.
5. Triangulate/refine/fair all real holes using CGAL.
6. Smooth only the local patch and interpolate its vertex colors.
7. Check manifold topology and save a GLB.

Requires the project's utils.project_masks_to_3d, and CGAL, Eigen3 and CMake
for the external C++ hole-filling helper. CGAL is built once, then cached.
"""

from __future__ import annotations

import hashlib
from io import StringIO
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

import networkx as nx
import numpy as np
import trimesh
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix, lil_matrix
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve
from langchain_core.tools import tool

from utils import project_masks_to_3d


# Optional diagnostics (does not change the public tool inputs).
debug = True
DISPLAY_3D_MODELS = False

# Thresholds are taken from the working notebook.
_MIN_INITIAL_COVERAGE = 0.02
_MIN_MASK_VIEWS = 1
_MIN_CLEANUP_COVERAGE = 0.10
_MAX_FRAGMENT_SIZE_RATIO = 0.15
_MAX_MEDIAN_DISTANCE_RATIO = 0.02

@tool
def deletion_tool(mesh_path, valid_masks_set):
    """Remove a masked 3D region, fill holes, and save the edited GLB.

    Args:
        mesh_path: Path to the source 3D mesh, as in the original deletion tool.
        valid_masks_set: Original list of (2D mask, camera position) pairs.

    Returns:
        Absolute path to the saved mesh with locally smoothed, colored patches.
    """
    mesh_path = Path(mesh_path)
    mesh = _load_colored_mesh(mesh_path)
    dense_mesh, colored_mesh = _project_mask(mesh, valid_masks_set)
    edited_mesh, cut_midpoints = _remove_masked_faces(dense_mesh, colored_mesh)

    hole_source, original_triangles, original_face_count, boundary_loops, loop_specs = (
        _prepare_hole_source(edited_mesh)
    )
    target_loop_ids = _target_loops(
        hole_source, boundary_loops, cut_midpoints
    )
    if debug:
        print("All hole sizes:", [spec[2] for spec in loop_specs])
        print("Deletion hole IDs:", target_loop_ids)

    # The source GLB has unrelated open boundaries. CGAL should fill ONLY the
    # holes introduced by deletion, not every pre-existing gap in the scene.
    selected_specs = [loop_specs[i] for i in target_loop_ids]
    try:
        filled_mesh, patch_faces, selected_spans = _fill_holes_cgal(
            hole_source, selected_specs
        )
    except RuntimeError as exc:
        raise RuntimeError(
            f"CGAL failed on selected deletion contours {target_loop_ids}: {exc}"
        ) from exc

    # Smoothing expects spans indexed by the original boundary-loop IDs.
    patch_vertex_spans = [range(0) for _ in loop_specs]
    for loop_id, span in zip(target_loop_ids, selected_spans):
        patch_vertex_spans[loop_id] = span

    _validate_filled_mesh(
        filled_mesh, hole_source, original_triangles, original_face_count,
        boundary_loops, target_loop_ids
    )
    smoothed_mesh = _finish_local_patch(
        filled_mesh, hole_source, boundary_loops, patch_vertex_spans, target_loop_ids
    )

    result_dir = Path.cwd() / "output" / "hole_filling" / mesh_path.stem
    result_dir.mkdir(parents=True, exist_ok=True)
    output_path = result_dir / "local_patch_smoothed.glb"
    smoothed_mesh.export(output_path)
    reloaded = trimesh.load(str(output_path), force="mesh")
    if not reloaded.is_winding_consistent:
        raise RuntimeError("Exported smoothed mesh has inconsistent winding")
    if debug:
        print(f"Original faces preserved: {original_face_count}")
        print(f"Added faces: {len(patch_faces)}; "
              f"remaining pre-existing open edges: {len(_open_edges(smoothed_mesh))}")
        print(f"Saved: {output_path}")
        _show(smoothed_mesh, "Final smoothed result")
    return str(output_path.resolve())

def _show(mesh_or_scene, label):
    if not debug or not DISPLAY_3D_MODELS:
        return
    print(label)
    try:
        from IPython.display import display
        display(mesh_or_scene.show())
    except Exception as exc:
        print(f"[debug viewer unavailable: {exc}]")


def _face_component_labels(active_faces, face_adjacency, n_faces):
    """Connected face components, with IDs in the original face index space."""
    active_edges = face_adjacency[np.all(active_faces[face_adjacency], axis=1)]
    rows = np.r_[active_edges[:, 0], active_edges[:, 1]]
    cols = np.r_[active_edges[:, 1], active_edges[:, 0]]
    graph = coo_matrix(
        (np.ones(len(rows), dtype=bool), (rows, cols)),
        shape=(n_faces, n_faces),
    ).tocsr()
    return connected_components(graph, directed=False)[1]


def _load_colored_mesh(mesh_path):
    """Read an OBJ/GLB as a scene, keeping transforms and each part's colors.

    Flatten only AFTER baking each material separately. This avoids applying one
    material to every geometry when trimesh.load_mesh merges a scene.
    """
    scene = trimesh.load(str(mesh_path), force="scene", process=False)
    geometries = scene.dump()  # scene graph transforms are applied here
    parts = []

    for part in geometries:
        if not isinstance(part, trimesh.Trimesh) or len(part.faces) == 0:
            continue
        part = part.copy()
        rgba = _bake_texture_colors(part)
        if rgba.shape != (len(part.vertices), 4):
            raise ValueError("Invalid RGBA color array when loading GLB")
        part.visual = trimesh.visual.ColorVisuals(
            mesh=part, vertex_colors=rgba
        )
        parts.append(part)

    if not parts:
        raise ValueError(f"No meshes found in: {mesh_path}")

    combined = trimesh.util.concatenate(parts) if len(parts) > 1 else parts[0]
    if debug:
        print(f"[source] loaded {len(parts)} colored geometries from {mesh_path}")
        _color_report("loaded colored GLB", combined)
    return combined


def _color_report(label, mesh):
    """Print real RGB ranges, rather than relying on the GL viewer."""
    rgba = np.asarray(mesh.visual.vertex_colors, dtype=np.uint8)
    rgb = rgba[:, :3]
    print(
        f"[colors] {label}: kind={mesh.visual.kind}, "
        f"vertices={len(mesh.vertices)}, "
        f"RGB min={rgb.min(axis=0).tolist()}, "
        f"max={rgb.max(axis=0).tolist()}, "
        f"mean={rgb.mean(axis=0).round(1).tolist()}, "
        f"unique={len(np.unique(rgb, axis=0))}"
    )


def _bake_texture_colors(mesh):
    """Bake a texture atlas to per-vertex RGBA before mesh processing.

    Sampling UV vertices alone often samples the BLACK padding around texture
    islands. Sample triangle interiors instead and average contributions to
    connected vertices. This is intentionally a vertex-color approximation;
    it does not preserve the original texture resolution or sharp UV seams.
    """
    visual = mesh.visual
    if visual.kind != "texture":
        return np.asarray(visual.vertex_colors, dtype=np.uint8).copy()

    uv = getattr(visual, "uv", None)
    material = getattr(visual, "material", None)
    if uv is None or material is None or not hasattr(material, "to_color"):
        raise ValueError(
            "Textured input has no usable UV/material for baking. "
            "Check OBJ .mtl and texture image paths; do not save a gray GLB."
        )

    uv = np.asarray(uv, dtype=np.float64)
    if uv.shape != (len(mesh.vertices), 2):
        raise ValueError(f"Unexpected UV shape: {uv.shape}")

    # UV triangle centroids lie inside the UV island instead of on its edge.
    face_uv = uv[np.asarray(mesh.faces, dtype=np.int64)].mean(axis=1)
    face_rgba = material.to_color(face_uv)
    if face_rgba is None:
        raise ValueError(
            "Texture color sampling failed: material image may be missing "
            "from the OBJ/MTL."
        )
    face_rgba = np.asarray(face_rgba)
    if face_rgba.ndim != 2 or face_rgba.shape[0] != len(mesh.faces):
        raise ValueError("Texture material returned an invalid face-color array")
    if face_rgba.shape[1] == 3:
        face_rgba = np.column_stack([
            face_rgba, np.full(len(face_rgba), 255, dtype=np.uint8)
        ])
    if face_rgba.shape[1] != 4:
        raise ValueError("Texture material did not return RGBA")

    faces = np.asarray(mesh.faces, dtype=np.int64)
    color_sum = np.zeros((len(mesh.vertices), 4), dtype=np.float64)
    counts = np.zeros(len(mesh.vertices), dtype=np.int32)
    np.add.at(color_sum, faces.reshape(-1), np.repeat(face_rgba, 3, axis=0))
    np.add.at(counts, faces.reshape(-1), 1)

    # Meshes with unused vertices: sample those directly, if possible.
    vertex_rgba = visual.to_color().vertex_colors
    result = np.asarray(vertex_rgba, dtype=np.float64).copy()
    covered = counts > 0
    result[covered] = color_sum[covered] / counts[covered, None]
    result = np.rint(np.clip(result, 0, 255)).astype(np.uint8)
    result[:, 3] = 255
    return result


def _project_mask(mesh, valid_masks_set):
    """Bake colors, subdivide with color interpolation, then project masks."""
    prepared = mesh.copy()
    if debug:
        print(
            "[source] visual.kind=", prepared.visual.kind,
            "material=", type(getattr(prepared.visual, "material", None)).__name__,
        )

    rgba = _bake_texture_colors(prepared)
    prepared.visual = trimesh.visual.ColorVisuals(
        mesh=prepared, vertex_colors=rgba
    )
    if debug:
        _color_report("before subdivision", prepared)

    color_key = "_deletion_source_rgba"
    prepared.vertex_attributes[color_key] = rgba.astype(np.float64)
    dense_mesh = prepared.subdivide()
    dense_rgba = np.clip(
        np.rint(dense_mesh.vertex_attributes.pop(color_key)), 0, 255
    ).astype(np.uint8)
    dense_mesh.visual = trimesh.visual.ColorVisuals(
        mesh=dense_mesh, vertex_colors=dense_rgba
    )
    if debug:
        _color_report("after subdivision", dense_mesh)

    colored_mesh, mask_submesh = project_masks_to_3d(
        dense_mesh, valid_masks_set, min_views=_MIN_MASK_VIEWS
    )
    _show(mask_submesh, "Projected mask")
    _show(colored_mesh, "Projected face colors (debug overlay, NOT the output colors)")
    return dense_mesh, colored_mesh


def _select_initial_faces(dense_mesh, colored_mesh):
    """Ignore isolated hits on mostly unselected original components."""
    n_faces = len(dense_mesh.faces)
    adjacency = dense_mesh.face_adjacency
    original_labels = _face_component_labels(
        np.ones(n_faces, dtype=bool), adjacency, n_faces
    )
    component_size = np.bincount(original_labels)

    projected_mask = np.all(
        colored_mesh.visual.face_colors[:, :3] == [0, 255, 0], axis=1
    )
    if len(projected_mask) != n_faces:
        raise ValueError("The projected mask and dense mesh have different face counts")
    raw_hits = np.bincount(
        original_labels[projected_mask], minlength=len(component_size)
    )
    trusted = raw_hits / component_size >= _MIN_INITIAL_COVERAGE
    initial_mask = projected_mask & trusted[original_labels]
    if not initial_mask.any():
        raise ValueError("Projected masks did not select any trustworthy mesh faces")
    if initial_mask.all():
        raise ValueError("Projected masks selected every mesh face; nothing would remain")
    if debug:
        print(f"Projected faces: {projected_mask.sum()}")
        print(f"Ignored isolated projection hits: {projected_mask.sum() - initial_mask.sum()}")
        print(f"First deletion: {initial_mask.sum()} faces")
    return initial_mask, original_labels, component_size


def _cleanup_fragments(dense_mesh, initial_face_mask, original_labels, component_size):
    """Remove only small nearby remnants of confidently selected components."""
    n_faces = len(dense_mesh.faces)
    cleanup_mask = np.zeros(n_faces, dtype=bool)
    if not initial_face_mask.any() or initial_face_mask.all():
        return cleanup_mask

    extent = float(dense_mesh.extents.max())
    max_fragment_size = extent * _MAX_FRAGMENT_SIZE_RATIO
    max_median_distance = extent * _MAX_MEDIAN_DISTANCE_RATIO
    selected_hits = np.bincount(
        original_labels[initial_face_mask], minlength=len(component_size)
    )
    selected_coverage = selected_hits / component_size

    # Keep ORIGINAL face indices: submesh()/split() renumber faces.
    remaining_ids = np.flatnonzero(~initial_face_mask)
    remaining_labels = _face_component_labels(
        ~initial_face_mask, dense_mesh.face_adjacency, n_faces
    )
    order = np.argsort(remaining_labels[remaining_ids], kind="stable")
    sorted_faces = remaining_ids[order]
    _, group_starts = np.unique(
        remaining_labels[sorted_faces], return_index=True
    )
    removed_ids = np.unique(dense_mesh.faces[initial_face_mask].ravel())
    removed_tree = cKDTree(dense_mesh.vertices[removed_ids])
    removed_fragments = []

    for fragment_faces in np.split(sorted_faces, group_starts[1:]):
        parent = original_labels[fragment_faces[0]]
        if selected_coverage[parent] < _MIN_CLEANUP_COVERAGE:
            continue
        vertex_ids = np.unique(dense_mesh.faces[fragment_faces].ravel())
        positions = dense_mesh.vertices[vertex_ids]
        if np.ptp(positions, axis=0).max() >= max_fragment_size:
            continue
        distances, _ = removed_tree.query(positions)
        if np.median(distances) >= max_median_distance:
            continue
        cleanup_mask[fragment_faces] = True
        removed_fragments.append(len(fragment_faces))

    if debug:
        print(f"Cleaned {len(removed_fragments)} fragments / {cleanup_mask.sum()} faces")
    return cleanup_mask


def _remove_masked_faces(dense_mesh, colored_mesh):
    """Return the cut mesh and the geometric midpoints of deleted/preserved edges."""
    initial_mask, original_labels, sizes = _select_initial_faces(dense_mesh, colored_mesh)
    cleanup_mask = _cleanup_fragments(dense_mesh, initial_mask, original_labels, sizes)
    face_mask = initial_mask | cleanup_mask
    edited_mesh = dense_mesh.submesh([~face_mask], append=True)
    if debug:
        _color_report("after face deletion", edited_mesh)
    if debug:
        print(f"Total removed: {face_mask.sum()} faces")
    _show(edited_mesh, "Mesh after deletion and cleanup")

    # The following midpoints identify which holes were created by deletion.
    adjacency = dense_mesh.face_adjacency
    cut = face_mask[adjacency[:, 0]] != face_mask[adjacency[:, 1]]
    cut_edges = dense_mesh.face_adjacency_edges[cut]
    cut_midpoints = dense_mesh.vertices[cut_edges].mean(axis=1)
    if debug:
        open_edges = _open_edges(edited_mesh)
        open_midpoints = edited_mesh.vertices[open_edges].mean(axis=1)
        if len(cut_midpoints) and len(open_midpoints):
            distances, _ = cKDTree(cut_midpoints).query(open_midpoints)
            boundary_edges = open_edges[
                distances < max(1e-8, dense_mesh.extents.max() * 1e-6)
            ]
        else:
            boundary_edges = np.empty((0, 2), dtype=int)
        print(f"Cut edges in original mesh: {len(cut_edges)}")
        print(f"Open edges on cleaned mesh: {len(open_edges)}")
        print(f"Remaining cut-boundary edges: {len(boundary_edges)}")
        if DISPLAY_3D_MODELS and len(boundary_edges):
            boundary_lines = trimesh.load_path(edited_mesh.vertices[boundary_edges])
            _show(trimesh.Scene([edited_mesh, boundary_lines]), "Deletion boundary")
    return edited_mesh, cut_midpoints


def _open_edges(mesh):
    edges, counts = np.unique(mesh.edges_sorted, axis=0, return_counts=True)
    return edges[counts == 1]


def _split_touching_boundary_fans(mesh):
    """Separate disconnected face fans touching at one boundary vertex."""
    edges, multiplicity = np.unique(mesh.edges_sorted, axis=0, return_counts=True)
    if np.any(multiplicity > 2):
        raise RuntimeError("Input mesh has non-manifold edges; CGAL cannot safely fill it")
    boundary_degree = np.bincount(
        edges[multiplicity == 1].ravel(), minlength=len(mesh.vertices)
    )
    touching = np.flatnonzero(boundary_degree > 2)
    if not len(touching):
        return mesh, 0

    vertices = np.asarray(mesh.vertices).tolist()
    colors = np.asarray(mesh.visual.vertex_colors).tolist()
    faces = np.asarray(mesh.faces).copy()
    split_count = 0
    for vertex in touching:
        incident = np.flatnonzero(np.any(faces == vertex, axis=1))
        fan_graph = nx.Graph()
        fan_graph.add_nodes_from(map(int, incident))
        edge_faces = {}
        for face_id in incident:
            for neighbor in faces[face_id]:
                if neighbor != vertex:
                    edge_faces.setdefault(int(neighbor), []).append(int(face_id))
        for neighboring_faces in edge_faces.values():
            if len(neighboring_faces) == 2:
                fan_graph.add_edge(*neighboring_faces)
            elif len(neighboring_faces) > 2:
                raise RuntimeError("More than two faces share a mesh edge")
        fans = list(nx.connected_components(fan_graph))
        for fan in fans[1:]:
            duplicate = len(vertices)
            vertices.append(vertices[vertex].copy())
            colors.append(colors[vertex].copy())
            for face_id in fan:
                faces[face_id, faces[face_id] == vertex] = duplicate
            split_count += 1
    repaired = trimesh.Trimesh(
        vertices=np.asarray(vertices), faces=faces, process=False
    )
    repaired.visual.vertex_colors = np.asarray(colors, dtype=np.uint8)
    return repaired, split_count


def _prepare_hole_source(edited_mesh):
    """Weld seam vertices without moving existing triangles; find true holes."""
    original_triangles = np.asarray(edited_mesh.triangles).copy()
    original_face_count = len(edited_mesh.faces)
    source_colors = np.asarray(
        edited_mesh.visual.vertex_colors if edited_mesh.visual.kind == "vertex"
        else edited_mesh.visual.to_color().vertex_colors
    ).copy()
    hole_source = trimesh.Trimesh(
        vertices=np.asarray(edited_mesh.vertices).copy(),
        faces=np.asarray(edited_mesh.faces).copy(),
        process=False,
    )
    hole_source.visual.vertex_colors = source_colors
    if debug:
        _color_report("before welding", hole_source)
    hole_source.merge_vertices(merge_tex=True, merge_norm=True)
    if not np.allclose(hole_source.triangles, original_triangles, atol=1e-8, rtol=0):
        raise RuntimeError("Welding unexpectedly moved an original triangle")

    hole_source, split_count = _split_touching_boundary_fans(hole_source)
    if not np.allclose(hole_source.triangles, original_triangles, atol=1e-8, rtol=0):
        raise RuntimeError("Boundary repair moved an original triangle")
    edges, multiplicity = np.unique(
        hole_source.edges_sorted, axis=0, return_counts=True
    )
    boundary_graph = nx.Graph()
    boundary_graph.add_edges_from(edges[multiplicity == 1])
    if not boundary_graph.number_of_edges():
        raise RuntimeError("No open boundary found after welding")
    boundary_loops = []
    for nodes in nx.connected_components(boundary_graph):
        loop = boundary_graph.subgraph(nodes)
        if not all(degree == 2 for _, degree in loop.degree()):
            degrees = sorted(set(degree for _, degree in loop.degree()))
            raise RuntimeError(f"Boundary remains branched after fan split: degrees={degrees}")
        boundary_loops.append(loop)
    boundary_loops.sort(key=lambda loop: loop.number_of_edges(), reverse=True)
    loop_specs = []
    for loop in boundary_loops:
        a, b = next(iter(loop.edges()))
        loop_specs.append((int(a), int(b), loop.number_of_edges()))
    if debug:
        print(f"Original faces: {original_face_count}; split touching vertices: {split_count}; "
              f"true holes: {[loop.number_of_edges() for loop in boundary_loops]}")
    return hole_source, original_triangles, original_face_count, boundary_loops, loop_specs



_CPP_SOURCE = '#include <CGAL/Exact_predicates_inexact_constructions_kernel.h>\n#include <CGAL/Surface_mesh.h>\n#include <CGAL/Polygon_mesh_processing/triangulate_hole.h>\n#include <cstddef>\n#include <iomanip>\n#include <iostream>\n#include <iterator>\n#include <tuple>\n#include <vector>\nnamespace PMP = CGAL::Polygon_mesh_processing;\nusing Kernel = CGAL::Exact_predicates_inexact_constructions_kernel;\nusing Mesh = CGAL::Surface_mesh<Kernel::Point_3>;\nint main() {\n  std::size_t n_vertices, n_faces, n_loops;\n  if (!(std::cin >> n_vertices >> n_faces >> n_loops)) return 1;\n  Mesh mesh;\n  std::vector<Mesh::Vertex_index> vertices;\n  vertices.reserve(n_vertices);\n  for (std::size_t i = 0; i < n_vertices; ++i) {\n    double x, y, z;\n    if (!(std::cin >> x >> y >> z)) return 2;\n    vertices.push_back(mesh.add_vertex(Kernel::Point_3(x, y, z)));\n  }\n  for (std::size_t i = 0; i < n_faces; ++i) {\n    std::size_t a, b, c;\n    if (!(std::cin >> a >> b >> c) || a >= n_vertices || b >= n_vertices || c >= n_vertices) return 3;\n    if (mesh.add_face(vertices[a], vertices[b], vertices[c]) == Mesh::null_face()) {\n      std::cerr << "Cannot add face " << i << "; input mesh is not a valid manifold surface\\n";\n      return 4;\n    }\n  }\n  std::vector<Mesh::Face_index> all_patch_faces;\n  std::vector<Mesh::Vertex_index> all_patch_vertices;\n  for (std::size_t i = 0; i < n_loops; ++i) {\n    std::size_t a, b, expected_edges;\n    if (!(std::cin >> a >> b >> expected_edges) || a >= n_vertices || b >= n_vertices) return 5;\n    auto h_pair = halfedge(vertices[a], vertices[b], mesh);\n    if (!h_pair.second) { std::cerr << "Selected boundary edge not found\\n"; return 6; }\n    auto h = h_pair.first;\n    if (!is_border(h, mesh)) h = opposite(h, mesh);\n    if (!is_border(h, mesh)) { std::cerr << "Selected edge is not a boundary\\n"; return 7; }\n    std::size_t observed_edges = 0;\n    auto cursor = h;\n    do { ++observed_edges; cursor = next(cursor, mesh); }\n    while (cursor != h && observed_edges <= expected_edges);\n    if (observed_edges != expected_edges) {\n      std::cerr << "boundary " << i << ": expected " << expected_edges\n                << " edges, got " << observed_edges << \'\\n\';\n      return 8;\n    }\n    std::vector<Mesh::Face_index> patch_faces;\n    std::vector<Mesh::Vertex_index> patch_vertices;\n    bool fair = std::get<0>(PMP::triangulate_refine_and_fair_hole(\n        mesh, h,\n        CGAL::parameters::face_output_iterator(std::back_inserter(patch_faces))\n            .vertex_output_iterator(std::back_inserter(patch_vertices))));\n    if (patch_faces.empty()) { std::cerr << "CGAL could not triangulate boundary " << i << "\\n"; return 9; }\n    std::cerr << "boundary " << i << ": " << patch_faces.size()\n              << " faces, " << patch_vertices.size()\n              << " new vertices, fair=" << fair << \'\\n\';\n    all_patch_faces.insert(all_patch_faces.end(), patch_faces.begin(), patch_faces.end());\n    all_patch_vertices.insert(all_patch_vertices.end(), patch_vertices.begin(), patch_vertices.end());\n  }\n  std::cout << std::setprecision(17);\n  std::cout << all_patch_vertices.size() << \' \' << all_patch_faces.size() << \'\\n\';\n  for (auto v : all_patch_vertices) {\n    auto p = mesh.point(v);\n    std::cout << v.idx() << \' \' << p.x() << \' \' << p.y() << \' \' << p.z() << \'\\n\';\n  }\n  for (auto f : all_patch_faces) {\n    auto h = mesh.halfedge(f);\n    for (int i = 0; i < 3; ++i) {\n      if (i) std::cout << \' \';\n      std::cout << source(h, mesh).idx();\n      h = next(h, mesh);\n    }\n    std::cout << \'\\n\';\n  }\n}\n'
_CMAKE_SOURCE = 'cmake_minimum_required(VERSION 3.16)\nproject(cgal_fair_holes LANGUAGES CXX)\nfind_package(CGAL REQUIRED)\nfind_package(Eigen3 REQUIRED NO_MODULE)\ninclude(CGAL_Eigen3_support)\nadd_executable(cgal_fair_holes main.cpp)\ntarget_compile_features(cgal_fair_holes PRIVATE cxx_std_17)\ntarget_link_libraries(cgal_fair_holes PRIVATE CGAL::CGAL CGAL::Eigen3_support)\n'

def _ensure_cgal_binary():
    """Compile the notebook's C++ CGAL helper once and reuse the binary."""
    signature = hashlib.sha256(
        (_CPP_SOURCE + _CMAKE_SOURCE).encode()
    ).hexdigest()[:12]
    work_dir = Path(tempfile.gettempdir()) / f"vlm_cgal_fair_{signature}"
    source_dir = work_dir / "source"
    build_dir = work_dir / "build"
    binary = build_dir / ("cgal_fair_holes.exe" if os.name == "nt" else "cgal_fair_holes")
    if binary.exists():
        return binary
    if shutil.which("cmake") is None:
        raise RuntimeError("CMake is required to build the CGAL hole-filling helper")
    source_dir.mkdir(parents=True, exist_ok=True)
    (source_dir / "main.cpp").write_text(_CPP_SOURCE, encoding="utf-8")
    (source_dir / "CMakeLists.txt").write_text(_CMAKE_SOURCE, encoding="utf-8")
    configure = ["cmake", "-S", str(source_dir), "-B", str(build_dir),
                 "-DCMAKE_BUILD_TYPE=Release"]
    brew_prefixes = [Path("/opt/homebrew/opt/cgal"), Path("/opt/homebrew/opt/eigen")]
    if all(path.exists() for path in brew_prefixes):
        configure.append("-DCMAKE_PREFIX_PATH=" + ";".join(map(str, brew_prefixes)))
    for command in (configure, ["cmake", "--build", str(build_dir), "--parallel", "2"]):
        run = subprocess.run(command, capture_output=True, text=True)
        if run.returncode:
            raise RuntimeError(f"CGAL build failed:\n{run.stdout}\n{run.stderr}")
    return binary


def _fill_holes_cgal(hole_source, loop_specs):
    """Run CGAL fair hole filling and preserve original vertices and faces."""
    binary = _ensure_cgal_binary()
    payload = StringIO()
    print(len(hole_source.vertices), len(hole_source.faces), len(loop_specs), file=payload)
    np.savetxt(payload, np.asarray(hole_source.vertices), fmt="%.17g")
    np.savetxt(payload, np.asarray(hole_source.faces), fmt="%d")
    for a, b, edge_count in loop_specs:
        print(a, b, edge_count, file=payload)

    run = subprocess.run(
        [str(binary)], input=payload.getvalue(), capture_output=True, text=True
    )
    if run.returncode:
        raise RuntimeError(f"CGAL failed (code {run.returncode}):\n{run.stderr}")
    if debug:
        print(run.stderr.strip())
    counts = re.findall(r"boundary (\d+): (\d+) faces, (\d+) new vertices", run.stderr)
    if len(counts) != len(loop_specs) or [int(row[0]) for row in counts] != list(range(len(loop_specs))):
        raise RuntimeError("Cannot identify vertices of individual patches")
    rows = run.stdout.splitlines()
    new_vertex_count, patch_face_count = map(int, rows[0].split())
    if len(rows) != 1 + new_vertex_count + patch_face_count:
        raise RuntimeError("Incomplete CGAL output")
    old_vertex_count = len(hole_source.vertices)
    new_vertices = np.empty((new_vertex_count, 3), dtype=float)
    seen = set()
    for row in rows[1:1 + new_vertex_count]:
        vertex_id, x, y, z = row.split()
        vertex_id = int(vertex_id)
        if not old_vertex_count <= vertex_id < old_vertex_count + new_vertex_count or vertex_id in seen:
            raise RuntimeError("Invalid CGAL vertex ID")
        seen.add(vertex_id)
        new_vertices[vertex_id - old_vertex_count] = [float(x), float(y), float(z)]
    if len(seen) != new_vertex_count:
        raise RuntimeError("Missing CGAL patch vertices")
    patch_faces = np.asarray(
        [[int(value) for value in row.split()]
         for row in rows[1 + new_vertex_count:]], dtype=np.int64
    ).reshape(-1, 3)
    if len(patch_faces) != patch_face_count:
        raise RuntimeError("Missing CGAL patch faces")

    patch_vertex_spans = []
    start = old_vertex_count
    for _, _, count in counts:
        end = start + int(count)
        patch_vertex_spans.append(range(start, end))
        start = end
    if start != old_vertex_count + new_vertex_count:
        raise RuntimeError("CGAL vertex counts do not match")

    filled_mesh = trimesh.Trimesh(
        vertices=np.vstack([hole_source.vertices, new_vertices]),
        faces=np.vstack([hole_source.faces, patch_faces]),
        process=False,
    )
    _, nearest = cKDTree(hole_source.vertices).query(new_vertices)
    new_colors = np.asarray(hole_source.visual.vertex_colors)[nearest].copy()
    filled_mesh.visual.vertex_colors = np.vstack([
        np.asarray(hole_source.visual.vertex_colors), new_colors
    ])
    return filled_mesh, patch_faces, patch_vertex_spans


def _validate_filled_mesh(filled_mesh, hole_source, original_triangles,
                          original_face_count, boundary_loops, target_loop_ids):
    """Verify the deletion holes closed while unrelated pre-existing holes remain.

    Original GLB scenes can have tiny independent boundary loops. Requiring
    global watertightness would incorrectly reject an otherwise valid edit.
    """
    if not np.allclose(
        filled_mesh.triangles[:original_face_count], original_triangles,
        atol=1e-8, rtol=0,
    ):
        raise RuntimeError("An original triangle changed")
    if not np.array_equal(
        filled_mesh.visual.vertex_colors[:len(hole_source.vertices)],
        hole_source.visual.vertex_colors,
    ):
        raise RuntimeError("An existing vertex color changed")

    edges, counts = np.unique(filled_mesh.edges_sorted, axis=0, return_counts=True)
    if np.any(counts > 2):
        raise RuntimeError("Hole filling created non-manifold edges")

    remaining = set(map(tuple, edges[counts == 1]))
    expected = set(map(tuple, _open_edges(hole_source)))
    for loop_id in target_loop_ids:
        for a, b in boundary_loops[loop_id].edges():
            expected.discard(tuple(sorted((int(a), int(b)))))
    if remaining != expected:
        raise RuntimeError(
            f"Unexpected open boundaries after CGAL: "
            f"expected {len(expected)} edges, found {len(remaining)}"
        )
    if not filled_mesh.is_winding_consistent:
        raise RuntimeError("The patch has inconsistent face winding")


def _target_loops(hole_source, boundary_loops, cut_midpoints):
    """Identify the deletion hole(s), fallback to largest welded hole."""
    target_ids = []
    if cut_midpoints is not None and len(cut_midpoints):
        cut_tree = cKDTree(cut_midpoints)
        tolerance = max(1e-8, float(hole_source.extents.max()) * 1e-5)
        for loop_id, loop in enumerate(boundary_loops):
            loop_edges = np.asarray(list(loop.edges()), dtype=np.int64)
            midpoints = hole_source.vertices[loop_edges].mean(axis=1)
            distance, _ = cut_tree.query(midpoints)
            if np.mean(distance < tolerance) > 0.05:
                target_ids.append(loop_id)
    if not target_ids:
        target_ids = [0]
    return target_ids


def _finish_local_patch(filled_mesh, hole_source, boundary_loops,
                        patch_vertex_spans, target_loop_ids):
    """Local geometric smoothing and harmonic vertex-color interpolation."""
    original_vertices = np.asarray(filled_mesh.vertices).copy()
    original_colors = np.asarray(filled_mesh.visual.vertex_colors).copy()
    geometry_region = set()
    color_region = set()
    neighbor_lists = hole_source.vertex_neighbors
    for loop_id in target_loop_ids:
        rim = set(map(int, boundary_loops[loop_id].nodes()))
        ring_count = max(3, min(12, round(0.7 * np.sqrt(len(rim)))))
        rings = [rim]
        visited = set(rim)
        for _ in range(ring_count):
            next_ring = {
                int(neighbor)
                for vertex in rings[-1]
                for neighbor in neighbor_lists[vertex]
            } - visited
            if not next_ring:
                break
            rings.append(next_ring)
            visited.update(next_ring)
        patch = set(patch_vertex_spans[loop_id])
        geometry_region.update(patch)
        geometry_region.update(set().union(*rings))
        color_region.update(patch)
        color_region.update(set().union(*rings[:min(3, len(rings) - 1)]))

    geometry_indices = np.array(sorted(geometry_region), dtype=np.int64)
    all_neighbors = filled_mesh.vertex_neighbors
    smoothed_vertices = original_vertices.copy()
    iterations = max(20, 8 * max(3, min(12, round(0.7 * np.sqrt(
        max(len(boundary_loops[i]) for i in target_loop_ids)
    )))))
    for _ in range(iterations):
        next_vertices = smoothed_vertices.copy()
        for vertex in geometry_indices:
            mean = np.mean(smoothed_vertices[all_neighbors[vertex]], axis=0)
            next_vertices[vertex] = (
                smoothed_vertices[vertex]
                + 0.35 * (mean - smoothed_vertices[vertex])
                + 0.02 * (original_vertices[vertex] - smoothed_vertices[vertex])
            )
        smoothed_vertices = next_vertices

    color_indices = np.array(sorted(color_region), dtype=np.int64)
    color_row = {int(vertex): row for row, vertex in enumerate(color_indices)}
    matrix = lil_matrix((len(color_indices), len(color_indices)), dtype=float)
    right = np.zeros((len(color_indices), original_colors.shape[1]), dtype=float)
    for row, vertex in enumerate(color_indices):
        neighbors = all_neighbors[vertex]
        matrix[row, row] = len(neighbors)
        for neighbor in neighbors:
            col = color_row.get(int(neighbor))
            if col is None:
                right[row] += original_colors[neighbor]
            else:
                matrix[row, col] -= 1
    interpolated = spsolve(matrix.tocsr(), right)
    if not np.isfinite(interpolated).all():
        raise RuntimeError("Color interpolation failed")
    smoothed_colors = original_colors.copy()
    smoothed_colors[color_indices] = np.rint(np.clip(interpolated, 0, 255)).astype(np.uint8)

    smoothed_mesh = filled_mesh.copy()
    smoothed_mesh.vertices = smoothed_vertices
    smoothed_mesh.visual.vertex_colors = smoothed_colors
    if debug:
        _color_report("after patch smoothing", smoothed_mesh)
    changed_positions = set(np.flatnonzero(
        np.any(smoothed_vertices != original_vertices, axis=1)
    ))
    changed_colors = set(np.flatnonzero(
        np.any(smoothed_colors != original_colors, axis=1)
    ))
    if not changed_positions.issubset(geometry_region) or not changed_colors.issubset(color_region):
        raise RuntimeError("Finishing changed data outside the local patch")
    if not smoothed_mesh.is_winding_consistent:
        raise RuntimeError("Finishing damaged mesh winding")
    if debug:
        print(f"Local positions changed: {len(changed_positions)}; "
              f"local colors changed: {len(changed_colors)}; "
              f"untouched vertices: {len(original_vertices) - len(geometry_region)}")
    return smoothed_mesh
