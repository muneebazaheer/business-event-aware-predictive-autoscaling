import simpy
from examples.phase3c_compare import EvaluationSimulator
from src.core.simulator_repaired import NormalizedHPA, generate_replay

def test_no_stranded_requests_after_downscale():
    # A burst followed by low load causes idle workers to be interrupted.
    demand = [360]*5 + [1560]*10 + [360]*15
    events = generate_replay(demand, seed=42)
    sim = EvaluationSimulator(simpy.Environment(), NormalizedHPA(),
        startup_seconds=30, scale_interval_seconds=60, slo_seconds=.5,
        min_replicas=1, max_replicas=32, eval_begin=0, eval_end=1800)
    sim.run(events, 1800)
    queued = {item[0] for item in sim.queue.items}
    assert {i for i,r in sim.request_records.items() if r['status']=='queued'} == queued
    assert sum(r['status']=='running' for r in sim.request_records.values()) == sum(p.busy for p in sim.pods)
