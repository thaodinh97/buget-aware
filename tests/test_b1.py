"""B1 (docs/b1_immediate_fixed_plan.md): the immediate_fixed arm, the runner patch, the configs and the analyzer.

The last test trains small models on synthetic data: run it when no timing experiment is running on the machine.
"""
import contextlib
import copy
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import scripts.dt.run_orchestration as runner
from scripts.b1 import run_b1
from src.dt import orchestration, realtime
from test_dt_orchestration import ShardTwin, executor, stream
from test_dt_realtime import Clock, request

ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT/'configs/b1_immediate_fixed.json'
SMOKE = ROOT/'configs/b1_immediate_fixed_smoke.json'
PLAN = ROOT/'docs/b1_immediate_fixed_plan.md'


def flat_executor(clock, seconds):
    """Service time depends on the shard only, not on the policy."""
    def run(batch, policy, started):
        clock.sleep(seconds[batch[0]['shard']])
        return dict(round_seconds=seconds[batch[0]['shard']], rows_x_rounds=len(batch), exact=True, structure_ok=True)
    return run


class ImmediateFixedTests(unittest.TestCase):
    def test_same_batches_and_times_as_immediate_when_service_ignores_the_policy(self):
        seconds = {0: 1., 1: 2.5, 2: 3.}
        for seed in range(20):
            requests = stream(seed, n=12)
            runs = []
            for run in (lambda *a, **k: orchestration.baseline_run(*a[:5], 'immediate', **k), run_b1.immediate_fixed_run):
                clock = Clock()
                runs.append(run(requests, ShardTwin(), flat_executor(clock, seconds), 1.5, 4.,
                                clock=clock, sleep=clock.sleep))
            immediate, fixed = runs
            key = [(e['shard'], e['steps'], e['started_seconds'], e['model_ready_seconds']) for e in immediate]
            self.assertEqual(key, [(e['shard'], e['steps'], e['started_seconds'], e['model_ready_seconds']) for e in fixed])
            self.assertEqual({e['policy'] for e in immediate}, {'shard_full'})
            self.assertEqual({e['policy'] for e in fixed}, {'shard_fixed'})
            self.assertEqual({e['rollout']['mode'] for e in fixed}, {'immediate_fixed'})

    def test_every_request_once_one_worker_fixed_only_and_summarizes(self):
        requests = stream(1, n=12)
        clock, calls = Clock(), []
        events = run_b1.immediate_fixed_run(requests, ShardTwin({0: 1., 1: 2., 2: 3.}),
                                            executor(clock, {0: 1., 1: 2.5, 2: 3.}, calls), 1.5, 4.,
                                            clock=clock, sleep=clock.sleep)
        self.assertEqual(sorted(s for e in events for s in e['steps']), list(range(1, 13)))
        self.assertTrue(all(c[1] == 'shard_fixed' for c in calls))
        for e in events:
            self.assertTrue(all(t <= e['started_seconds']+1e-12 for t in e['arrivals']))
            np.testing.assert_allclose(e['latency_seconds'], [w+e['service_seconds'] for w in e['waiting_seconds']])
            self.assertEqual(e['forecast_round_seconds'], e['forecast_details']['mean_round'])
        starts, readies = [e['started_seconds'] for e in events], [e['model_ready_seconds'] for e in events]
        self.assertTrue(all(a >= b-1e-12 for a, b in zip(starts[1:], readies)))
        summary = realtime.summarize(events)
        self.assertEqual((summary['requests'], summary['full_requests']), (12, 0))

    def test_serves_oldest_without_waiting_even_when_fixed_is_over_budget(self):
        clock, calls = Clock(), []
        run_b1.immediate_fixed_run([request(1, 0, 1), request(2, .5, 0), request(3, .6, 1)], ShardTwin(),
                                   executor(clock, None, calls), .01, 10, clock=clock, sleep=clock.sleep)
        self.assertEqual(calls, [([1], 'shard_fixed', 0.), ([2], 'shard_fixed', 1.), ([3], 'shard_fixed', 2.)])

    def test_dispatcher_hands_every_other_mode_to_the_original(self):
        requests = stream(3, n=10)
        for mode in orchestration.BASELINES:
            out = []
            for run in (orchestration.baseline_run, run_b1.baseline_run):
                clock = Clock()
                out.append(run(requests, ShardTwin({0: 1., 1: 2., 2: 3.}), executor(clock, {0: 1., 1: 2.5, 2: 3.}),
                               1.5, 4., mode, window=1., clock=clock, sleep=clock.sleep))
            self.assertEqual(out[0], out[1], mode)
        with self.assertRaises(ValueError):
            run_b1.baseline_run(requests, ShardTwin(), None, 1, 1, 'fifo')


class PatchTests(unittest.TestCase):
    def test_patch_touches_only_the_runner_and_is_undone(self):
        before = runner.ARMS, runner.orchestration, runner.source_hashes
        undo = run_b1.patch()
        self.addCleanup(lambda: setattr(runner, 'ARMS', before[0]) or setattr(runner, 'orchestration', before[1])
                        or setattr(runner, 'source_hashes', before[2]))
        self.assertEqual(runner.ARMS['immediate_fixed'], ('baseline', dict(mode='immediate_fixed')))
        self.assertEqual({k: v for k, v in runner.ARMS.items() if k != 'immediate_fixed'}, before[0])
        self.assertIs(runner.orchestration.baseline_run, run_b1.baseline_run)
        self.assertIs(runner.orchestration.queue_run, orchestration.queue_run)
        self.assertIs(orchestration.baseline_run, run_b1._original_baseline_run)   # the module itself is untouched
        self.assertNotIn('immediate_fixed', before[0])
        undo()
        self.assertEqual((runner.ARMS, runner.orchestration, runner.source_hashes), before)

    def test_lock_hashes_the_runner_sources_and_the_b1_code(self):
        original = run_b1._original_source_hashes(MAIN, PLAN)
        hashes = run_b1.source_hashes(MAIN, PLAN)
        self.assertEqual({k: hashes[k] for k in original}, original)
        self.assertTrue({'scripts/b1/run_b1.py', 'scripts/b1/analyze_b1.py'} <= set(hashes))
        self.assertIn('configs/b1_immediate_fixed.json', hashes)
        self.assertIn('docs/b1_immediate_fixed_plan.md', hashes)

    def test_main_refuses_the_runner_defaults(self):
        with self.assertRaises(SystemExit):
            run_b1.main(['runs/never_created'])
        self.assertFalse((ROOT/'runs/never_created').exists())


class ConfigTests(unittest.TestCase):
    def test_main_config_differs_from_c1c2_only_where_declared(self):
        base = json.loads((ROOT/'configs/dt_orchestration.json').read_text(encoding='utf-8'))
        cfg = json.loads(MAIN.read_text(encoding='utf-8'))
        declared = cfg['b1']['changed_from_c1c2']
        self.assertEqual({k: cfg[k] for k in declared}, declared)
        skip = set(declared) | {'purpose', 'proposed', 'c1_baselines', 'c2_ablations', 'analysis', 'b1'}
        self.assertEqual({k: v for k, v in base.items() if k not in skip}, {k: v for k, v in cfg.items() if k not in skip})
        self.assertEqual(cfg['arms'], ['dt_queue', 'edf', 'immediate', 'immediate_fixed'])
        self.assertTrue({cfg['b1']['reference'], *cfg['b1']['comparators']} <= set(cfg['arms']))
        self.assertTrue(all(set(p) <= set(cfg['arms']) for p in cfg['b1']['descriptive_pairs']))
        self.assertTrue(set(cfg['arms']) <= set(runner.ARMS) | {run_b1.ARM})
        self.assertEqual(len(runner.blocks(cfg)), 81)
        self.assertEqual(len(set(runner.blocks(cfg))), 81)

    def test_smoke_differs_from_main_only_in_size_and_purpose(self):
        cfg, smoke = (json.loads(p.read_text(encoding='utf-8')) for p in (MAIN, SMOKE))
        self.assertTrue(smoke['purpose'].startswith('SMOKE ONLY'))
        self.assertFalse(cfg['purpose'].startswith('SMOKE ONLY'))
        size = {'purpose', 'seeds', 'families', 'loads', 'environments'}
        self.assertEqual({k: v for k, v in cfg.items() if k not in size}, {k: v for k, v in smoke.items() if k not in size})
        self.assertEqual(len(runner.blocks(smoke)), 2)

    def test_seeds_and_stream_and_stress_bases_are_new(self):
        cfg = json.loads(MAIN.read_text(encoding='utf-8'))
        others = [p for p in list((ROOT/'configs').glob('*.json'))+list((ROOT/'configs/sens').glob('*.json'))
                  if not p.name.startswith('b1_')]
        used_seeds, used_bases = set(runner.RESERVED_SEEDS), set()
        for p in others:
            other = json.loads(p.read_text(encoding='utf-8'))
            used_seeds |= set(other.get('seeds', []) if isinstance(other.get('seeds'), list) else [])
            used_bases |= {other[k] for k in ('stream_seed_base', 'stress_seed') if k in other}
        self.assertFalse(set(cfg['seeds']) & used_seeds)
        self.assertFalse({cfg['stream_seed_base'], cfg['stress_seed']} & used_bases)
        self.assertFalse(set(cfg['seeds']) & set(range(77042, 77047)))   # fu_dose seeds (CLI defaults, not a config)


class AnalyzerTests(unittest.TestCase):
    """A fake B1 run on a simulated clock: four arms per block, then the analyzer end to end."""
    F1 = {'dt_queue': .949, 'edf': .949, 'immediate': .954, 'immediate_fixed': .945}

    def make_run(self, root, cfg):
        lock = dict(config=cfg, source_sha256_lf={'configs/b1_immediate_fixed_smoke.json': 'x',
                                                  'docs/b1_immediate_fixed_plan.md': 'x',
                                                  'scripts/b1/run_b1.py': 'x'})
        (root/'protocol_lock.json').write_text(json.dumps(lock))
        seconds = {0: 1., 1: 2., 2: 3.}
        for index, (repeat, seed, family, load, env) in enumerate(runner.blocks(cfg)):
            name = f'r{repeat}_{family}_load{load:g}_{env}'
            block = root/name
            block.mkdir()
            requests = stream(100+index, n=12, gap=load*3)
            (block/'run.json').write_text(json.dumps(dict(requests=requests)))
            rows = []
            for arm in cfg['arms']:
                clock = Clock()
                execute = executor(clock, seconds)
                run = lambda b, p, s, execute=execute: {**execute(b, p, s), 'exact': True, 'structure_ok': True}
                args = (requests, ShardTwin(seconds), run, 1.6, 5.)
                kw = dict(clock=clock, sleep=clock.sleep)
                events = (orchestration.queue_run(*args, **kw) if arm == 'dt_queue' else
                          run_b1.immediate_fixed_run(*args, **kw) if arm == 'immediate_fixed' else
                          orchestration.baseline_run(*args, arm, **kw))
                summary = {**realtime.summarize(events), 'predictor': arm, 'block': name, 'family': family,
                           'load': load, 'environment': env, 'bit_exact': True, 'exact_all_events': True,
                           'calibration_macro_f1': self.F1[arm]+.001*index, 'calibration_fpr': .07+.001*(arm == 'immediate_fixed')}
                (block/arm).mkdir()
                (block/arm/'events.jsonl').write_text('\n'.join(json.dumps(e) for e in events)+'\n')
                (block/arm/'final.json').write_text(json.dumps(dict(summary=summary)))
                rows.append(summary)
            (block/'complete.json').write_text(json.dumps(dict(summaries=rows)))

    def config(self):
        cfg = json.loads(SMOKE.read_text(encoding='utf-8'))
        cfg['loads'] = [0.2, 0.5, 1.0]     # 2 families x 3 loads = 6 blocks
        return cfg

    def test_analyzer_end_to_end_on_a_simulated_run(self):
        from scripts.b1 import analyze_b1
        cfg = self.config()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_run(root, cfg)
            with self.assertRaisesRegex(ValueError, 'changed after the freeze'):
                analyze_b1.analyze(root)                       # fake hashes: only --smoke may read it
            tests, per_arm = analyze_b1.analyze(root, smoke=True)
            self.assertEqual((tests['blocks'], tests['expected_blocks'], tests['complete']), (6, 6, True))
            self.assertEqual(list(per_arm.index), cfg['arms'])
            self.assertEqual(set(tests['b1_j']), {'edf', 'dt_queue'})
            outcomes = per_arm[list(analyze_b1.OUTCOMES)].sum(axis=1).tolist()
            self.assertEqual(outcomes, [72]*4)                 # 6 blocks x 12 requests, each counted once
            self.assertEqual(per_arm.loc['immediate_fixed', 'full_requests'], 0)
            self.assertEqual(per_arm.loc['immediate', 'full_requests'], 72)
            self.assertAlmostEqual(tests['b1_q_f1']['edf']['mean_delta'], .004)
            self.assertEqual(tests['b1_q_f1']['edf']['wins'], 6)
            for name in ('report.md', 'tests.json', 'paired.csv', 'outcomes.csv'):
                self.assertTrue((root/name).exists(), name)
            self.assertIn('B1-J', (root/'report.md').read_text(encoding='utf-8'))
            events = (root/'r0_spread_load0.2_jitter_bandwidth/immediate_fixed/events.jsonl').read_text().splitlines()
            (root/'r0_spread_load0.2_jitter_bandwidth/immediate_fixed/events.jsonl').write_text('\n'.join(events[1:])+'\n')
            with self.assertRaisesRegex(ValueError, 'exactly once'):
                analyze_b1.analyze(root, smoke=True)

    def test_analyzer_refuses_a_run_that_is_not_b1(self):
        from scripts.b1 import analyze_b1
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = self.config()
            del cfg['b1']
            (root/'protocol_lock.json').write_text(json.dumps(dict(config=cfg, source_sha256_lf={})))
            with self.assertRaisesRegex(ValueError, 'not a B1 run'):
                analyze_b1.analyze(root, smoke=True)


class IntegrationTests(unittest.TestCase):
    def test_immediate_fixed_ends_exact_with_every_touched_shard_at_fixed_rounds(self):
        import torch
        from src.data.federated import partition
        from src.fu.shard_exact import ShardedUnlearner, assign_shards
        from test_shard_exact import config, synthetic
        threads, deterministic = torch.get_num_threads(), torch.are_deterministic_algorithms_enabled()
        self.addCleanup(torch.set_num_threads, threads)
        self.addCleanup(torch.use_deterministic_algorithms, deterministic)
        torch.set_num_threads(2); torch.use_deterministic_algorithms(True)
        self.addCleanup(run_b1.patch())
        data = synthetic(800)
        parts = partition(data['train']['y'], 3, 5., 8)
        base = ShardedUnlearner(data['train'], data['validation'], parts, assign_shards(2, 8), 11, 'shard_full', config())
        fit = base.fit()
        cfg = json.loads(MAIN.read_text(encoding='utf-8'))
        requests = []
        for step, client in enumerate([0, 1, 2, 3, 0], 1):
            shard = next(j for j, cs in enumerate(base.assignment) if client in cs)
            rows = np.asarray(parts[client][:2] if step < 5 else parts[client][-2:])
            requests.append(dict(step=step, time=(step-1)*.005, client=client, shard=shard, rows=2, f=rows))
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            results = {name: runner.run_arm(base, fit, requests, name, 'none', cfg, 0, 1., 1., .01,
                                            data['calibration'], Path(tmp)/name)
                       for name in ('immediate', 'immediate_fixed')}
            rounds = {name: json.loads((Path(tmp)/name/'final.json').read_text())['shard_rounds']
                      for name in results}
        self.assertTrue(all(r['bit_exact'] and r['exact_all_events'] for r in results.values()))
        self.assertEqual({r['alive_rows'] for r in results.values()}, {790})
        self.assertEqual(results['immediate_fixed']['full_requests'], 0)
        self.assertEqual(results['immediate']['full_requests'], 5)
        self.assertEqual(set(rounds['immediate'].values()), {base.r_base})
        fixed = base.config.shard_fixed_rounds
        self.assertIn(fixed, rounds['immediate_fixed'].values())     # retrained shards end at fixed rounds
        self.assertTrue(set(rounds['immediate_fixed'].values()) <= {fixed, base.r_base})


if __name__ == '__main__':
    unittest.main()
