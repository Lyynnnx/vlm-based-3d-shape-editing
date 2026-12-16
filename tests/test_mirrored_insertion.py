"""Geometry and routing checks for coordinate-based mirrored insertion."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import trimesh

import agent


class MirroredInsertionTests(unittest.TestCase):
    def test_planner_routes_opposite_component_to_mirror(self):
        steps = [
            {"action": "INSERT", "target": "wheel", "instruction": "left wheel",
             "directions": ["left", "down"]},
            {"action": "INSERT", "target": "wheel", "instruction": "right wheel",
             "directions": ["right", "down"]},
        ]
        with tempfile.TemporaryDirectory() as directory:
            view = Path(directory) / "view.png"
            view.touch()
            response = {"message": {"content": json.dumps({"steps": steps})}}
            with patch.object(agent, "DEBUG", False), patch.object(agent.ollama, "Client") as client:
                client.return_value.chat.return_value = response
                state = {"rendered_views_pathes": [str(view)],
                         "initial_user_prompt": "add two wheels", "inserted_components": [],
                         "reason_for_plan_remake": None}
                plan = agent.create_plan_node(state)["plan"]
        self.assertEqual([step["action"] for step in plan], ["INSERT", "INSERT"])
        self.assertEqual(agent.insertion_route_decision({"plan": [plan[1]],
                                                       "inserted_components": []}), "STANDARD")

    def test_reflection_preserves_size_and_uses_opposite_position(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            wheel = trimesh.creation.cylinder(radius=0.35, height=0.2)
            scene = trimesh.Scene()
            scene.add_geometry(trimesh.creation.box(extents=[2, 2, 2]))
            left = wheel.copy()
            left.apply_translation([-1.5, 0, -0.8])
            scene.add_geometry(left)
            base_path, component_path = root / "base.glb", root / "wheel.glb"
            scene.export(base_path)
            wheel.export(component_path)
            reference = {"component_name": "left_wheel", "directions": ["left", "down"],
                         "component_path": str(component_path), "base_center": [0, 0, 0],
                         "left_axis": [1, 0, 0], "front_axis": [0, 1, 0],
                         "up_axis": [0, 0, 1], "scale": 1,
                         "rotation": np.eye(3).tolist(), "translation": [-1.5, 0, -0.8]}
            state = {"plan": [{"action": "INSERT", "target": "right_wheel",
                              "directions": ["right", "down"], "instruction": "right wheel"}],
                     "inserted_components": [reference], "current_mesh_path": str(base_path)}
            self.assertEqual(agent.insertion_route_decision(state), "MIRROR")
            other_part = {**state["plan"][0], "target": "right_spare_wheel"}
            self.assertIsNone(agent.find_mirror_reference([reference], other_part))
            with patch.object(agent, "DEBUG", False), patch.object(
                agent, "MIRRORED_INSERTION_OUTPUT_ROOT", root / "results"
            ):
                update = agent.mirrored_insertion_tool_node(state)
            result = trimesh.load(update["new_mesh_path"], force="scene")
            centers = sorted(mesh.centroid[0] for mesh in result.dump())
            np.testing.assert_allclose(centers, [-1.5, 0, 1.5], atol=0.03)
            self.assertEqual(update["insertion_candidate_metadata"]["scale"], 1)
            self.assertEqual(update["insertion_candidate_metadata"]["mirror_axis"], "left_axis")

    def test_reflection_works_for_every_axis_and_rotation(self):
        directions = (("left", "right", "left_axis"),
                      ("front", "back", "front_axis"),
                      ("up", "down", "up_axis"))
        rotation = trimesh.transformations.rotation_matrix(np.pi / 6, [1, 1, 0])[:3, :3]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base, part = root / "base.glb", root / "part.glb"
            trimesh.creation.box().export(base)
            trimesh.creation.box(extents=[0.1, 0.2, 0.3]).export(part)
            for axis, (first, second, axis_name) in enumerate(directions):
                with self.subTest(first=first, second=second):
                    translation = np.zeros(3)
                    translation[axis] = -2
                    reference = {"component_name": "part", "directions": [first],
                                 "base_center": [0, 0, 0], "left_axis": [1, 0, 0],
                                 "front_axis": [0, 1, 0], "up_axis": [0, 0, 1],
                                 "scale": 0.7, "rotation": rotation.tolist(),
                                 "translation": translation.tolist()}
                    with patch.object(agent, "MIRRORED_INSERTION_OUTPUT_ROOT", root / "results"):
                        result = agent.invoke_configured_tool("mirrored_insertion", {
                            "initial_model_path": str(base), "object_to_add_path": str(part),
                            "reference": reference, "directions": [second]})
                    mirrored = result["insertion_metadata"]
                    expected = np.eye(3)
                    expected[axis, axis] = -1
                    np.testing.assert_allclose(mirrored["translation"], -translation)
                    np.testing.assert_allclose(mirrored["rotation"], expected @ rotation)
                    self.assertEqual(mirrored["scale"], 0.7)
                    self.assertEqual(mirrored["mirror_axis"], axis_name)


if __name__ == "__main__":
    unittest.main()
