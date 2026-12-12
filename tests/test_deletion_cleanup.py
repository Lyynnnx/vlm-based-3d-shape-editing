"""Checks for the extra deletion cleanup graph path without model services."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import trimesh
from PIL import Image

import agent
from tools import selection_tool as selection_module


class CleanupTests(unittest.TestCase):
    def test_microscopic_opposite_faces_outside_crop_no_longer_block_hole_filling(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "source.glb"
            base = trimesh.creation.icosphere(subdivisions=3, radius=2)
            micro = trimesh.Trimesh(
                vertices=[[2.5, 0, 0], [2.5002, 0, 0], [2.5, .0002, 0]],
                faces=[[0, 1, 2], [2, 1, 0]], process=False,
            )
            trimesh.Scene([base, micro]).export(path)
            before = trimesh.load(path, force="mesh", process=False).subdivide()
            _, before_counts = np.unique(before.edges_sorted, axis=0, return_counts=True)
            self.assertTrue(np.any(before_counts > 2))
            with patch.object(agent, "AGENT_RUNS_ROOT", Path(directory)), patch.object(agent, "DEBUG", False):
                result = agent._remove_cleanup_components(
                    path, [[-2, -2, -2], [-1, -1, -1]], tiny_only=True,
                )
            self.assertIsNotNone(result)
            cleaned = trimesh.load(result, force="mesh", process=False).subdivide()
            cleaned.merge_vertices(merge_tex=True, merge_norm=True)
            _, counts = np.unique(cleaned.edges_sorted, axis=0, return_counts=True)
            self.assertFalse(np.any(counts > 2))
            self.assertEqual(len(cleaned.faces), len(base.faces) * 4)

    def test_one_view_residue_cannot_reach_deletion(self):
        state = {"valid_masks": [(np.ones((8, 8), dtype=bool), np.array([0, 0, 5]))],
                 "deletion_cleanup_boxes": [{"view_index": 0, "bbox": [0, 0, 8, 8]}],
                 "deletion_cleanup_attempts": 0}
        with patch.object(agent, "project_masks_to_3d", side_effect=AssertionError("no second vote")):
            state.update(agent.vote_deletion_residue_node(state))
        self.assertEqual(agent.deletion_cleanup_route(state), "DONE")
        self.assertEqual(state["valid_masks"], [])

    def test_two_disagreeing_views_cannot_reach_deletion(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "mesh.glb"
            trimesh.creation.box().export(source)
            state = {"current_mesh_path": str(source), "deletion_cleanup_boxes": [{"view_index": 0}],
                     "deletion_cleanup_attempts": 0,
                     "valid_masks": [(np.ones((8, 8), dtype=bool), np.array([0, 0, 5])),
                                     (np.ones((8, 8), dtype=bool), np.array([5, 0, 0]))]}
            empty = trimesh.Trimesh(vertices=np.empty((0, 3)), faces=np.empty((0, 3), dtype=int))
            with patch.object(agent, "project_masks_to_3d", return_value=(None, empty)) as projection:
                state.update(agent.vote_deletion_residue_node(state))
        self.assertEqual(projection.call_args.kwargs["min_views"], 2)
        self.assertEqual(agent.deletion_cleanup_route(state), "DONE")

    def test_connected_surface_cannot_reach_residue_deletion(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "mesh.glb"
            base = trimesh.creation.icosphere(subdivisions=2, radius=2)
            detached = trimesh.creation.box(extents=[.1, .1, .1])
            detached.apply_translation([2.5, 0, 0])
            trimesh.Scene([base, detached]).export(source)
            selected = base.submesh([[0, 1, 2, 3]], append=True)
            state = {"current_mesh_path": str(source),
                     "valid_masks": [(None, np.array([0, 0, 5])),
                                     (None, np.array([5, 0, 0]))],
                     "deletion_cleanup_boxes": [{"view_index": 0}],
                     "deletion_cleanup_attempts": 0,
                     "deletion_cleanup_context": {"bounds": [[-3, -3, -3], [3, 3, 3]]}}
            with patch.object(agent, "project_masks_to_3d", return_value=(None, selected)), patch.object(
                agent, "invoke_configured_tool", side_effect=AssertionError("must not cut the shell")
            ), patch.object(agent, "DEBUG", False):
                state.update(agent.vote_deletion_residue_node(state))
            self.assertEqual(agent.deletion_cleanup_route(state), "DONE")
            self.assertEqual(state["valid_masks"], [])
            self.assertEqual(len(trimesh.load(source, force="mesh").faces), len(base.faces) + len(detached.faces))

    def test_tiny_detached_island_is_removed_without_touching_other_parts(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "source.glb"
            base = trimesh.creation.icosphere(subdivisions=4, radius=2)
            base.visual.vertex_colors = [220, 180, 90, 255]
            residue = trimesh.creation.box(extents=[.04, .04, .04])
            residue.apply_translation([2.5, 0, 0])
            other = trimesh.creation.box(extents=[.04, .04, .04])
            other.apply_translation([-2.5, 0, 0])
            trimesh.Scene([base, residue, other]).export(path)
            with patch.object(agent, "AGENT_RUNS_ROOT", Path(directory)), patch.object(agent, "DEBUG", False):
                result = agent._remove_cleanup_components(path,
                    [[2.3, -.2, -.2], [2.7, .2, .2]], tiny_only=True)
            self.assertIsNotNone(result)
            scene = trimesh.load(result, force="scene")
            parts = [piece for geometry in scene.dump() for piece in geometry.split(only_watertight=False)]
            self.assertEqual(len(parts), 2)
            self.assertTrue(any(np.allclose(part.centroid, [-2.5, 0, 0]) for part in parts))
            self.assertFalse(any(np.allclose(part.centroid, [2.5, 0, 0]) for part in parts))
            self.assertTrue(any(np.all(np.asarray(part.visual.vertex_colors)[:, 0] == 220)
                                for part in parts if len(part.faces) > 100))

    def test_selected_detached_island_skips_cgal(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.glb"
            base = trimesh.creation.icosphere(subdivisions=3, radius=2)
            fragment = trimesh.creation.box(extents=[.25, .25, .25])
            fragment.apply_translation([2.5, 0, 0])
            trimesh.Scene([base, fragment]).export(source)
            state = {"current_mesh_path": str(source), "valid_masks": [(None, None)],
                     "deletion_cleanup_context": {"bounds": [[2.2, -.3, -.3], [2.8, .3, .3]]},
                     "deletion_cleanup_selected_bounds": [[2.35, -.2, -.2], [2.65, .2, .2]],
                     "deletion_cleanup_selected_vertices": fragment.vertices.copy()}
            with patch.object(agent, "AGENT_RUNS_ROOT", Path(directory)), patch.object(agent, "DEBUG", False), patch.object(
                agent, "invoke_configured_tool", side_effect=AssertionError("CGAL must not run")
            ), patch.object(agent, "deletion_tool_verification_node", return_value={"deletion_preview_paths": []}):
                result = agent.remove_deletion_residue_node(state)
            self.assertTrue(Path(result["new_mesh_path"]).is_file())
            self.assertEqual(len(trimesh.load(result["new_mesh_path"], force="scene").dump()), 1)

    def test_detached_shortcut_keeps_component_without_votes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "source.glb"
            base = trimesh.creation.icosphere(subdivisions=3, radius=2)
            voted = trimesh.creation.box(extents=[.1, .1, .1])
            voted.apply_translation([2.5, 0, 0])
            unvoted = trimesh.creation.box(extents=[.1, .1, .1])
            unvoted.apply_translation([3, 0, 0])
            trimesh.Scene([base, voted, unvoted]).export(path)
            with patch.object(agent, "AGENT_RUNS_ROOT", Path(directory)), patch.object(agent, "DEBUG", False):
                result = agent._remove_cleanup_components(
                    path, [[2.3, -.3, -.3], [3.2, .3, .3]],
                    selected_region=[[2.4, -.1, -.1], [3.1, .1, .1]],
                    selected_vertices=voted.vertices,
                )
            parts = [part for geometry in trimesh.load(result, force="scene").dump()
                     for part in geometry.split(only_watertight=False)]
            self.assertEqual(len(parts), 2)
            self.assertTrue(any(np.allclose(part.centroid, [3, 0, 0]) for part in parts))

    def test_debug_preview_combines_vlm_box_and_sam_mask(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "after.png"
            output = Path(directory) / "selected.png"
            Image.new("RGB", (80, 80), "white").save(path)
            mask = np.zeros((80, 80), dtype=bool)
            mask[24:36, 24:36] = True
            with patch.object(agent, "display") as shown:
                agent._show_residue_bbox_and_mask(path, (10, 10, 70, 70),
                                                 (14, 14, 26, 26), mask, output)
            self.assertEqual(shown.call_count, 1)
            with Image.open(output) as image:
                self.assertEqual(image.getpixel((14, 14)), (255, 0, 0))
                self.assertGreater(image.getpixel((20, 20))[1], image.getpixel((20, 20))[0])
                self.assertEqual(image.getpixel((5, 5)), (255, 255, 255))

    def test_remember_deletion_area_accepts_read_only_bounds(self):
        bounds = np.array([[-.1, -.2, -.3], [.1, .2, .3]])
        bounds.flags.writeable = False

        class Selection:
            faces = [0]
            @property
            def bounds(self):
                return bounds

        eye = np.array([0, 0, 5])
        state = {"current_mesh_path": "unused.glb", "valid_masks": [(np.ones((2, 2)), eye)],
                 "rendered_info": [(eye, "unused.png")],
                 "plan": [{"action": "DELETE", "target": "head",
                           "instruction": "remove head", "directions": []}]}
        with patch.object(agent.trimesh, "load", return_value=trimesh.creation.box()), patch.object(
            agent, "project_masks_to_3d", return_value=(None, Selection())
        ):
            result = agent.remember_deletion_area_node(state)
        saved = np.asarray(result["deletion_cleanup_context"]["bounds"])
        self.assertTrue(np.all(saved[0] < bounds[0]))
        self.assertTrue(np.all(saved[1] > bounds[1]))
        self.assertEqual(result["deletion_cleanup_context"]["target"], "head")

    def test_existing_apply_keeps_cleanup_context_and_new_cycle_finishes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "edited.glb"
            trimesh.creation.box().export(path)
            view = Path(directory) / "view.png"
            Image.new("RGB", (100, 100), "white").save(view)
            state = agent.make_initial_state(str(path), "remove beak")
            state.update(plan=[{"action": "DELETE", "target": "beak",
                                "instruction": "remove beak", "directions": []}],
                         new_mesh_path=str(path),
                         deletion_cleanup_context={"target": "beak", "instruction": "remove beak",
                                                   "bounds": [[-.2, -.2, -.2], [.2, .2, .2]],
                                                   "before_mesh_bounds": [[-.5, -.5, -.5], [.5, .5, .5]],
                                                   "before_views": [str(view)], "before_eyes": [[0, 0, 5]],
                                                   "view_indices": [0], "step": {"action": "DELETE",
                                                                                "target": "beak",
                                                                                "instruction": "remove beak",
                                                                                "directions": []}})
            with patch.object(agent, "render_n_views", return_value=[(np.array([0, 0, 5]), str(view))]):
                result = agent.apply_deletion_tool_changes_node(state)
            state.update(result)
            self.assertEqual(state["plan"], [])
            self.assertEqual(state["deletion_cleanup_context"]["target"], "beak")
            state.update(agent.hold_deletion_step_node(state))
            self.assertEqual(state["plan"][0]["action"], "DELETE")

            class Client:
                def __init__(self, host):
                    pass

                def chat(self, **kwargs):
                    return {"message": {"content": json.dumps({"needs_cleanup": False,
                                                                  "bbox_2d": None, "reason": "clear"})}}

            with patch.object(agent.ollama, "Client", Client), patch.object(agent, "DEBUG", False), patch.object(
                agent, "AGENT_RUNS_ROOT", Path(directory)
            ):
                state.update(agent.review_deletion_residue_node(state))
            state.update(agent.vote_deletion_residue_node(state))
            self.assertEqual(agent.deletion_cleanup_route(state), "DONE")
            state.update(agent.finish_deletion_cleanup_node(state))
            self.assertIsNone(state["deletion_cleanup_context"])
            self.assertEqual(state["plan"], [])

    def test_detected_fragment_is_scoped_and_excess_attempts_do_not_finish(self):
        with tempfile.TemporaryDirectory() as directory:
            image = Path(directory) / "view.png"
            Image.new("RGB", (100, 100), "white").save(image)
            eyes = [np.array([0, 0, 5]), np.array([5, 0, 0])]
            state = {"current_mesh_path": str(Path(directory) / "mesh.glb"),
                     "rendered_info": [(eye, str(image)) for eye in eyes],
                     "deletion_cleanup_context": {"target": "beak", "instruction": "remove beak",
                                                  "bounds": [[-.2, -.2, -.2], [.2, .2, .2]],
                                                  "before_mesh_bounds": [[-.5, -.5, -.5], [.5, .5, .5]],
                                                  "before_views": [str(image)] * 2,
                                                  "before_eyes": [eye.tolist() for eye in eyes],
                                                  "view_indices": [0]},
                     "deletion_cleanup_attempts": 0}

            class Client:
                def __init__(self, host):
                    pass

                def chat(self, **kwargs):
                    calls.append("vlm")
                    message = kwargs["messages"][1]
                    assert "beak" in message["content"]
                    assert len(message["images"]) == 2  # before and after the deletion
                    with Image.open(message["images"][1]) as vlm_image:
                        assert vlm_image.size == (1000, 1000)
                    return {"message": {"content": json.dumps({"needs_cleanup": True,
                                                                  "bbox_2d": [283, 131, 631, 312],
                                                                  "reason": "small piece"})}}

            calls = []
            def segment(*args):
                calls.append("sam")
                assert 0 <= args[1] < args[3] <= 100
                assert 0 <= args[2] < args[4] <= 100
                return np.ones((100, 100), dtype=bool)

            with patch.object(agent.trimesh, "load", return_value=trimesh.creation.box()), patch.object(
                agent.ollama, "Client", Client
            ), patch.object(selection_module, "_segment_image", side_effect=segment), patch.object(
                agent, "project_masks_to_3d", return_value=(None, trimesh.creation.box(extents=[.1, .1, .1]))
            ) as projection, patch.object(agent, "_remove_cleanup_components", return_value=[12]), patch.object(
                agent, "_render_voted_residue_preview", return_value=["preview.png"]), patch.object(
                agent, "DEBUG", False
            ), patch.object(agent, "AGENT_RUNS_ROOT", Path(directory)):
                state.update(agent.review_deletion_residue_node(state))
                state.update(agent.vote_deletion_residue_node(state))
            self.assertEqual(calls, ["vlm", "sam", "vlm", "sam"])
            self.assertEqual(projection.call_args.kwargs["min_views"], 2)
            self.assertEqual(agent.deletion_cleanup_route(state), "CLEANUP")
            self.assertEqual(len(state["deletion_cleanup_boxes"]), 2)
            self.assertEqual(len(state["valid_masks"]), 2)
            state["deletion_cleanup_attempts"] = agent.MAX_DELETION_CLEANUP_ATTEMPTS
            with self.assertRaises(RuntimeError):
                agent.deletion_cleanup_route(state)

    def test_fragment_outside_previous_removal_area_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "view.png"
            Image.new("RGB", (100, 100), "white").save(path)
            fragment = trimesh.creation.box(extents=[.1, .1, .1])
            fragment.apply_translation([5, 0, 0])
            state = {"current_mesh_path": "unused.glb",
                     "rendered_info": [(np.array([0, 0, 5]), str(path))],
                     "deletion_cleanup_context": {"target": "head", "instruction": "remove head",
                                                  "bounds": [[-1, -1, -1], [1, 1, 1]],
                                                  "before_mesh_bounds": [[-.5, -.5, -.5], [.5, .5, .5]],
                                                  "before_views": [str(path)], "before_eyes": [[0, 0, 5]],
                                                  "view_indices": [0]}}

            class Client:
                def __init__(self, host):
                    pass

                def chat(self, **kwargs):
                    return {"message": {"content": json.dumps({"needs_cleanup": True,
                                                                  "bbox_2d": [100, 100, 250, 250],
                                                                  "reason": "fragment"})}}

            with patch.object(selection_module, "_segment_image", return_value=np.ones((100, 100), dtype=bool)), patch.object(
                agent.trimesh, "load", return_value=trimesh.creation.box()
            ), patch.object(agent, "project_masks_to_3d", return_value=(None, fragment)), patch.object(
                agent.ollama, "Client", Client
            ), patch.object(agent, "AGENT_RUNS_ROOT", Path(directory)), patch.object(agent, "DEBUG", False):
                state.update(agent.review_deletion_residue_node(state))
                state["valid_masks"].append((np.ones((100, 100), dtype=bool), np.array([5, 0, 0])))
                with self.assertRaisesRegex(RuntimeError, "outside the original removal area"):
                    agent.vote_deletion_residue_node(state)

    def test_whole_crop_cannot_be_used_as_residue_bbox(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "view.png"
            Image.new("RGB", (100, 100), "white").save(path)
            state = {"current_mesh_path": "unused.glb",
                     "rendered_info": [(np.array([0, 0, 5]), str(path))],
                     "deletion_cleanup_context": {
                         "target": "head", "instruction": "remove the head",
                         "bounds": [[-.2, -.2, -.2], [.2, .2, .2]],
                         "before_mesh_bounds": [[-.5, -.5, -.5], [.5, .5, .5]],
                         "before_views": [str(path)], "before_eyes": [[0, 0, 5]],
                         "view_indices": [0]}}

            class Client:
                def __init__(self, host):
                    pass

                def chat(self, **kwargs):
                    with Image.open(kwargs["messages"][1]["images"][1]) as after:
                        box = [0, 0, *after.size]
                    return {"message": {"content": json.dumps({"needs_cleanup": True,
                                                                  "bbox_2d": box,
                                                                  "reason": "entire object"})}}

            with patch.object(agent.trimesh, "load", return_value=trimesh.creation.box()), patch.object(
                agent.ollama, "Client", Client
            ), patch.object(agent, "DEBUG", False), patch.object(agent, "AGENT_RUNS_ROOT", Path(directory)):
                with self.assertRaisesRegex(ValueError, "covers too much"):
                    agent.review_deletion_residue_node(state)


if __name__ == "__main__":
    unittest.main()
