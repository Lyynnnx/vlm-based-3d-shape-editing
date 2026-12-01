"""Independent hole-filling baselines for the duck deletion experiment.

CGAL and curvature variants patch only selected cut-boundary loops. The
generalized-winding-number variant reconstructs the complete surface, as that
method defines an inside/outside field rather than a boundary triangulation.
"""

from pathlib import Path
import subprocess
import tempfile
import warnings

import numpy as np


def ordered_cut_loops(boundary_graphs):
    """Return simple closed cut loops; report and skip branched boundaries."""
    loops = []
    for graph in boundary_graphs:
        if not graph.nodes:
            continue
        if any(degree != 2 for _, degree in graph.degree()):
            warnings.warn("Skipping an open or branched cut boundary", stacklevel=2)
            continue
        start = next(iter(graph.nodes))
        loop = [start]
        previous = None
        current = start
        while True:
            options = [v for v in graph.neighbors(current) if v != previous]
            next_vertex = options[0]
            if next_vertex == start:
                break
            if next_vertex in loop:
                raise ValueError("Boundary repeats a vertex")
            loop.append(next_vertex)
            previous, current = current, next_vertex
        if len(loop) != graph.number_of_nodes() or len(loop) < 3:
            raise ValueError("Boundary is not one simple cycle")
        loops.append(np.asarray(loop, dtype=np.int64))
    if not loops:
        raise ValueError("No closed cut-boundary loops were found")
    return loops


def _source_boundary_directions(mesh):
    directed = {}
    for face in np.asarray(mesh.faces):
        for a, b in ((face[0], face[1]), (face[1], face[2]), (face[2], face[0])):
            edge = (min(a, b), max(a, b))
            directed.setdefault(edge, []).append((a, b))
    return {edge: directions[0] for edge, directions in directed.items()
            if len(directions) == 1}


def _assemble(mesh, patches):
    """Append patches to a copy; never mutate the incomplete source mesh."""
    import trimesh

    original_count = len(mesh.vertices)
    vertices = [np.asarray(mesh.vertices)]
    faces = [np.asarray(mesh.faces)]
    boundary_directions = _source_boundary_directions(mesh)
    colors = [np.asarray(mesh.visual.to_color().vertex_colors)]
    next_index = original_count
    for loop, interior, local_faces in patches:
        loop = np.asarray(loop, dtype=np.int64)
        interior = np.asarray(interior, dtype=float).reshape(-1, 3)
        local_faces = np.asarray(local_faces, dtype=np.int64).reshape(-1, 3)
        if not len(local_faces):
            raise ValueError("A patch contains no triangles")
        mapping = np.r_[loop, np.arange(next_index, next_index + len(interior))]
        patch_faces = mapping[local_faces]
        # A patch must traverse each shared border edge opposite to the mesh.
        for face in patch_faces:
            found = False
            for a, b in ((face[0], face[1]), (face[1], face[2]), (face[2], face[0])):
                direction = boundary_directions.get((min(a, b), max(a, b)))
                if direction is not None:
                    if direction == (a, b):
                        patch_faces = patch_faces[:, [0, 2, 1]]
                    found = True
                    break
            if found:
                break
        else:
            raise ValueError("Patch has no edge on the selected boundary")
        faces.append(patch_faces)
        vertices.append(interior)
        boundary_color = np.mean(colors[0][loop], axis=0).astype(np.uint8)
        colors.append(np.tile(boundary_color, (len(interior), 1)))
        next_index += len(interior)
    result = trimesh.Trimesh(
        vertices=np.vstack(vertices), faces=np.vstack(faces), process=False
    )
    result.visual.vertex_colors = np.vstack(colors)
    return result


def _cgal_executable():
    source = Path(__file__).resolve().parent / "cgal_hole_fill"
    build = Path(tempfile.gettempdir()) / "duck_cgal_hole_fill_build"
    executable = build / "cgal_hole_fill"
    if not executable.exists():
        subprocess.run(
            ["cmake", "-S", str(source), "-B", str(build),
             "-DCMAKE_PREFIX_PATH=/opt/homebrew/opt/cgal",
             "-DCMAKE_BUILD_TYPE=Release"], check=True
        )
        subprocess.run(["cmake", "--build", str(build), "--parallel", "2"], check=True)
    return executable


def _cgal_patch_faces(points):
    """Triangulate one ordered 3D rim with CGAL, retaining its local indices."""
    executable = _cgal_executable()
    payload = str(len(points)) + "\n" + "\n".join(
        "{:.17g} {:.17g} {:.17g}".format(*point) for point in points
    ) + "\n"
    completed = subprocess.run(
        [str(executable)], input=payload, text=True,
        capture_output=True, check=True
    )
    lines = completed.stdout.splitlines()
    count = int(lines[0])
    patch_faces = np.array([[int(x) for x in line.split()] for line in lines[1:]], dtype=int)
    if len(patch_faces) != count or np.any(patch_faces >= len(points)):
        raise ValueError("CGAL returned invalid patch indices")
    return patch_faces


def fill_cgal(mesh, loops):
    """Use CGAL Polygon Mesh Processing's triangulate_hole_polyline."""
    patches = []
    for loop in loops:
        patch_faces = _cgal_patch_faces(np.asarray(mesh.vertices)[loop])
        patches.append((loop, np.empty((0, 3)), patch_faces))
    return _assemble(mesh, patches)


def fill_curvature(mesh, loops):
    """Fit a thin-plate curvature surface through the rim and its outer ring.

    CGAL triangulation guarantees the exact cut boundary. Each triangle gets an
    interior vertex whose height is fitted from the surrounding duck surface.
    The boundary vertices remain fixed.
    """
    from scipy.interpolate import RBFInterpolator

    patches = []
    all_vertices = np.asarray(mesh.vertices)
    for loop in loops:
        rim = all_vertices[loop]
        center = rim.mean(axis=0)
        _, _, vh = np.linalg.svd(rim - center, full_matrices=False)
        basis = vh[:2].T
        rim_uv = (rim - center) @ basis
        ear_faces = _cgal_patch_faces(rim)
        if len(loop) == 3:
            patches.append((loop, np.empty((0, 3)), ear_faces))
            continue

        incident = np.any(np.isin(mesh.faces, loop), axis=1)
        sample_ids = np.unique(np.asarray(mesh.faces)[incident])
        sample_uv = (all_vertices[sample_ids] - center) @ basis
        sample_height = (all_vertices[sample_ids] - center) @ vh[2]
        _, unique = np.unique(np.round(sample_uv, 10), axis=0, return_index=True)
        sample_uv, sample_height = sample_uv[unique], sample_height[unique]
        step = np.median(np.linalg.norm(
            np.roll(rim_uv, -1, axis=0) - rim_uv, axis=1
        ))
        model = RBFInterpolator(
            sample_uv, sample_height, kernel="thin_plate_spline",
            smoothing=step * step * 0.01, neighbors=min(32, len(sample_uv))
        )
        interior_uv = rim_uv[ear_faces].mean(axis=1)
        heights = model(interior_uv)
        interior = center + interior_uv @ basis.T + heights[:, None] * vh[2]
        center_ids = len(loop) + np.arange(len(ear_faces))
        a, b, c = ear_faces.T
        refined = np.vstack([
            np.column_stack([a, b, center_ids]),
            np.column_stack([b, c, center_ids]),
            np.column_stack([c, a, center_ids]),
        ])
        patches.append((loop, interior, refined))
    return _assemble(mesh, patches)


def fill_winding_number(mesh, resolution=128, batch_size=8192):
    """Extract the 0.5 generalized-winding isosurface from a fresh mesh copy."""
    import igl
    from skimage.measure import marching_cubes
    import trimesh
    from scipy.spatial import cKDTree

    source = mesh.copy()
    vertices = np.asarray(source.vertices, dtype=np.float64)
    faces = np.asarray(source.faces, dtype=np.int64)
    extent = np.ptp(vertices, axis=0)
    step = extent.max() / (resolution - 5)
    lower = vertices.min(axis=0) - 2 * step
    upper = vertices.max(axis=0) + 2 * step
    axes = [np.arange(lower[i], upper[i] + step / 2, step) for i in range(3)]
    shape = tuple(map(len, axes))
    field = np.empty(shape, dtype=np.float32)
    for start in range(0, field.size, batch_size):
        linear = np.arange(start, min(start + batch_size, field.size))
        ijk = np.column_stack(np.unravel_index(linear, shape))
        query = lower + ijk * step
        field.flat[linear] = np.abs(igl.fast_winding_number(vertices, faces, query))
    if field.min() >= 0.5 or field.max() <= 0.5:
        raise ValueError("The winding-number field has no 0.5 isosurface")
    result_vertices, result_faces, _, _ = marching_cubes(field, level=0.5, spacing=(step,) * 3)
    result_vertices += lower
    result = trimesh.Trimesh(vertices=result_vertices, faces=result_faces, process=False)
    old_colors = source.visual.to_color().vertex_colors
    _, nearest = cKDTree(vertices).query(result_vertices)
    result.visual.vertex_colors = old_colors[nearest]
    return result


