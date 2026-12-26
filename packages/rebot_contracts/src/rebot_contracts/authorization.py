"""Request-scoped authorization propagated explicitly into graph workers."""
from contextvars import ContextVar

motion_approval = ContextVar("motion_approval", default="")


# A comparison against the *expanded* graph prevents a changed skill or
# pending plan from being substituted between gateway preflight and launch.
reviewed_plan = ContextVar("reviewed_plan", default=None)
reviewed_gate = ContextVar("reviewed_gate", default=None)


def apply_grasp_force(graph, tier, mode):
    if not tier and not mode:
        return
    from .v13 import resolve_force
    choice = dict(force_tier=tier, force_control_mode=mode)
    resolve_force(choice)
    for node in graph.nodes:
        if node.plugin in ("grasp.execute_pick", "sorting.plan_batch", "visual_servo.palm_follow_v14"):
            node.params.update(choice)
