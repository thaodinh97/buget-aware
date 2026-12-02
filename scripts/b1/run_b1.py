"""B1 (docs/b1_immediate_fixed_plan.md): the C1/C2 runner with one more arm, 'immediate_fixed'.

    python scripts/b1/run_b1.py results/b1_immediate_fixed --config configs/b1_immediate_fixed.json \
        --plan docs/b1_immediate_fixed_plan.md

'immediate_fixed' is the 'immediate' baseline of src/dt/orchestration.py with the policy fixed to shard_fixed: whenever
the worker is free, serve the queue holding the oldest request, all of it, shard_fixed, never wait. Like the other
baselines it asks the twin for a forecast (logged; the twin learns from the executed work), but no forecast ever
changes a decision.

src/ and scripts/dt/ are hash-locked by earlier protocols, so this file lives outside them and patches the runner in
this process only (as scripts/sens/run_hidden.py does):
- the runner's arm table gets one entry;
- the runner's reference to the orchestration module is replaced by a copy whose baseline_run knows one more mode and
  hands every other mode to the original function unchanged;
- the protocol lock also hashes scripts/b1/*.py, so the analyzer refuses a run whose B1 code changed afterwards.
"""
import sys
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import scripts.dt.run_orchestration as runner
from scripts.dt.run_predictive_confirmation import keep_awake
from src.dt import orchestration

ARM = 'immediate_fixed'
B1_DIR = ROOT/'scripts/b1'
_original_baseline_run = orchestration.baseline_run
_original_source_hashes = runner.source_hashes


def immediate_fixed_run(requests, twin, execute, budget, deadline, full_rounds=20, fixed_rounds=10,
                        clock=time.perf_counter, sleep=time.sleep, on_event=None):
    """orchestration.baseline_run(mode='immediate') step for step, except that the policy is always shard_fixed."""
    orchestration._validate(requests, budget, deadline)
    origin, i, queues, events = clock(), 0, {}, []
    planning_total = 0.
    while i < len(requests) or any(queues.values()):
        now = clock()-origin
        while i < len(requests) and requests[i]['time'] <= now:
            queues.setdefault(requests[i]['shard'], []).append(requests[i])
            i += 1
        if not any(queues.values()):
            sleep(max(0., requests[i]['time']-(clock()-origin)))
            continue
        plan_start = clock()
        pending = {s: b for s, b in queues.items() if b}
        shard = orchestration._oldest(pending)
        batch = pending[shard]
        forecasts = orchestration._forecasts(twin, shard, batch, full_rounds, fixed_rounds)
        policy = 'shard_fixed'                      # the only difference from 'immediate'
        planning_total += clock()-plan_start
        served = {r['step'] for r in batch}
        queues[shard] = [r for r in queues[shard] if r['step'] not in served]
        prediction = forecasts[policy]
        started = clock()-origin
        result = execute(batch, policy, started)
        ready = clock()-origin
        observed = clock()
        twin.observe(shard, result, prediction, ready-started)
        sync_seconds = clock()-observed
        events.append(orchestration._event(events, result, shard, batch, policy, prediction, started, ready, budget,
                                           deadline, planning_total, sync_seconds, dict(mode=ARM)))
        planning_total = 0.
        if on_event:
            on_event(events[-1])
    return events


def baseline_run(requests, twin, execute, budget, deadline, mode, window=None, full_rounds=20, fixed_rounds=10,
                 clock=time.perf_counter, sleep=time.sleep, on_event=None):
    """orchestration.baseline_run plus the mode 'immediate_fixed'."""
    if mode == ARM:
        return immediate_fixed_run(requests, twin, execute, budget, deadline, full_rounds, fixed_rounds,
                                   clock=clock, sleep=sleep, on_event=on_event)
    return _original_baseline_run(requests, twin, execute, budget, deadline, mode, window=window,
                                  full_rounds=full_rounds, fixed_rounds=fixed_rounds, clock=clock, sleep=sleep,
                                  on_event=on_event)


def source_hashes(config_path, plan_path):
    """The runner's lock hashes plus scripts/b1/*.py."""
    hashes = dict(_original_source_hashes(config_path, plan_path))
    for path in sorted(B1_DIR.glob('*.py')):
        hashes[path.resolve().relative_to(ROOT).as_posix()] = runner.lf_sha256(path)
    return hashes


def patch():
    """Point the runner (this process only) at B1; returns a function that undoes it."""
    saved = runner.ARMS, runner.orchestration, runner.source_hashes
    runner.ARMS = {**runner.ARMS, ARM: ('baseline', dict(mode=ARM))}
    runner.orchestration = types.SimpleNamespace(**{**vars(orchestration), 'baseline_run': baseline_run})
    runner.source_hashes = source_hashes

    def undo():
        runner.ARMS, runner.orchestration, runner.source_hashes = saved
    return undo


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if '--config' not in argv or '--plan' not in argv:   # the runner's defaults are the C1/C2 config and plan
        raise SystemExit('pass --config configs/b1_immediate_fixed[_smoke].json --plan docs/b1_immediate_fixed_plan.md')
    patch()
    runner.main(argv)


if __name__ == '__main__':
    with keep_awake():
        main()
