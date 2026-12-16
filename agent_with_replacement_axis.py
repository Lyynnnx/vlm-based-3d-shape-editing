"""Run the replacement agent with exact axis and diagonal survey cameras."""

from agent_with_replacement import base, build_graph as build_replacement_graph, make_initial_state


def build_graph():
    return build_replacement_graph().with_config(configurable={"camera_profile": "axis"})


app = build_graph()
