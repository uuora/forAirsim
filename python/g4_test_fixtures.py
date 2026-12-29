"""Numerical regression fixtures only. Never load these in a flight planner."""
import json

from trajectory_research.closed_loop_model import ClosedLoop


def archived_response(folder, path):
    saved = json.loads((folder / "response.json").read_bytes())
    rules = saved["rules"]
    # Waypoint lists vary by route. Match all the settings shared by the
    # archived path and the response, independently of today's field.
    for key, value in rules.items():
        if key not in ("waypoints", "ue_visualization") and path.spec["small_field"].get(key) != value:
            raise ValueError(f"Archived fixture mismatch: {key}")
    return ClosedLoop(saved["parameters"], saved["training"]["gains"], rules)
