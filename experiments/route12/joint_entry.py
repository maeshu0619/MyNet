"""Install process-local joint tracing without modifying legacy execution paths."""
def main(argv=None):
    from . import joint_trace as trace, first_planner
    from . import joint_run
    # Only this explicitly selected process uses the new helper implementations.
    first_planner.group_pool=trace.group_pool
    first_planner.top_decision=trace.top_decision
    first_planner.select_first=trace.select_first
    return joint_run.main(argv)
