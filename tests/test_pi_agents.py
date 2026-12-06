"""Pi-agent sidequest (experiments/pi_agents): isolation, conditions, pairing, resume, analysis.

Everything here runs offline with the explicitly labelled test double or a
mocked Pi process; no model is contacted.
"""
import contextlib
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
import unittest.mock

from examples import run_pipeline as rp
from experiments.pi_agents import analyze, config as cfg, replay, run
from experiments.pi_agents.backends import (
    TEST_DOUBLE_LABEL, BackendError, PiBackend, SetupError, TestDoubleBackend,
)
from experiments.pi_agents.packets import (
    action_label, behavior_forecast_applicable, build_packet, legal_actions, normalize_action_id, unseen_dominoes,
)
from experiments.pi_agents.prompts import ResponseError, parse_object, validate_decision
from experiments.pi_agents.seats import DecisionFailure, PiSeat
from texas42.actions import ACTION_REGISTRY, PLAY_ACTIONS
from texas42.arena import generate_schedule
from texas42.legality import legal_action_ids
from texas42.models import Domino
from texas42.state import HandState


def experiment(tmp, **args):
    base = {'backend': 'test-double', 'match-seeds': 2, 'seed': 7, 'conditions': ['A', 'B', 'C'],
            'warmup': False}
    base.update(args)
    return cfg.parse({'schema_version': 2, 'experiment': 'pi_agents', 'name': 'unit', 'run_id': 'unit',
                      'args': base}, output_root=tmp)


def quiet_run(exp, **kwargs):
    return run.run_experiment(exp, log=lambda *_: None, **kwargs)


def records(run_dir, name):
    out = []
    for path in sorted((Path(run_dir) / 'matches').glob(f'*/{name}')):
        out += [json.loads(line) for line in path.read_text().splitlines()]
    return out


def hand_state(seed=3, shaker=0):
    deal = generate_schedule(1, seed, shaker=shaker)[0]
    return HandState([[PLAY_ACTIONS[i] for i in hand] for hand in deal.hands], shaker, (0, 0), 7)


class PacketTests(unittest.TestCase):
    def test_packet_ignores_other_seats_hidden_hands(self):
        state = hand_state()
        other = HandState([list(h) for h in state.hands], 0, (0, 0), 7)
        # After seat 1 passes, seat 2 acts. Exchanging two hands it cannot see changes nothing.
        other.hands[0], other.hands[3] = other.hands[3], other.hands[0]
        for s in (state, other):
            s.apply(28)  # seat 1 passes
        packets = [build_packet(s.view(), dealer=0, deal_number=1, previous_deals=[]) for s in (state, other)]
        self.assertEqual(packets[0], packets[1])
        text = json.dumps(packets[0])
        for forbidden in ('hands', 'seed', 'deal_hash'):
            self.assertNotIn(f'"{forbidden}"', text)
        hidden = {f'{d.high}-{d.low}' for seat in (0, 1, 3) for d in state.hands[seat]}
        self.assertFalse(hidden & set(packets[0]['your_hand']))

    def test_unseen_list_is_canonical_complement(self):
        state = hand_state()
        for _ in range(4):
            state.apply(legal_action_ids(state.view())[-1] if state.phase == 'bid' else 28)
        state.apply(ACTION_REGISTRY.encode('trump', 6))
        view = state.view()
        unseen = unseen_dominoes(view)
        ids = [Domino(*map(int, u.split('-'))).id for u in unseen]
        self.assertEqual(ids, sorted(ids))
        self.assertEqual(set(ids), set(range(28)) - {d.id for d in view.hand})

    def test_action_labels_round_trip_for_every_phase(self):
        for phase in ('bid', 'trump', 'play'):
            labels = [action_label(e.action_id)[0] for e in ACTION_REGISTRY.implemented_for_phase(phase)]
            self.assertEqual(len(labels), len(set(labels)), phase)
            self.assertTrue(all(normalize_action_id(label) == label for label in labels))
        state = hand_state()
        seen = set()
        while state.result is None:
            view = state.view()
            mapping = legal_actions(view)
            self.assertEqual(sorted(mapping.values()), list(legal_action_ids(view)))
            seen.add(str(state.phase))
            state.apply(max(mapping.values()) if state.phase == 'bid' else min(mapping.values()))
        self.assertEqual(seen, {'bid', 'trump', 'play'})
        self.assertEqual(normalize_action_id(' 4-6 '), '6-4')
        self.assertEqual(normalize_action_id('[6|4]'), '6-4')
        self.assertEqual(normalize_action_id('Bid-1-Mark'), 'bid-1-mark')

    def test_reply_validation_distinguishes_failures(self):
        legal = {'pass': 28, 'bid-30': 29}
        unseen = ['0-0', '1-0']
        check = dict(condition='B', legal=legal, unseen=unseen, summary_limit=100, normalize=normalize_action_id)
        with self.assertRaises(ResponseError) as ctx:
            parse_object('no json here')
        self.assertEqual(ctx.exception.kind, 'malformed_response')
        with self.assertRaises(ResponseError) as ctx:
            validate_decision({'action': 'bid-99', 'partner_hand': [0, 0]}, **check)
        self.assertEqual(ctx.exception.kind, 'illegal_action')
        with self.assertRaises(ResponseError) as ctx:
            validate_decision({'action': 'pass', 'partner_hand': [0.5]}, **check)
        self.assertEqual((ctx.exception.kind, ctx.exception.action), ('malformed_forecast', ('pass', 28)))
        ok = validate_decision(parse_object('```json\n{"partner_hand": {"0-1": 0.333, "0-0": 1}, "action": "PASS"}\n```'),
                               **check, forecast_format='keyed')
        self.assertEqual((ok['action_id'], ok['probabilities']), (28, [1.0, 0.33]))


class SeatTests(unittest.TestCase):
    def setUp(self):
        self.state = hand_state()
        self.view = self.state.view()
        self.packet = build_packet(self.view, dealer=0, deal_number=1, previous_deals=[])

    def decide(self, backend, condition='B', **kwargs):
        seat = PiSeat(self.view.seat, condition, backend, max_retries=2, summary_limit=100, **kwargs)
        return seat, seat.decide(self.packet, legal_actions(self.view), unseen_dominoes(self.view))

    def test_retry_then_success_is_logged(self):
        _, outcome = self.decide(TestDoubleBackend({0: 'illegal'}))
        self.assertEqual([a['error_kind'] for a in outcome.attempts], ['illegal_action', None])
        self.assertIn(outcome.result['action_id'], legal_actions(self.view).values())

    def test_unrecoverable_failures_keep_their_kind(self):
        for fault, kind in (('timeout', 'timeout'), ('provider_error', 'provider_error'),
                            ('malformed', 'malformed_response'), ('bad_forecast', 'malformed_forecast')):
            with self.subTest(fault=fault), self.assertRaises(DecisionFailure) as ctx:
                self.decide(TestDoubleBackend({i: fault for i in range(3)}))
            self.assertEqual(ctx.exception.kind, kind)
            self.assertEqual(len(ctx.exception.outcome.attempts), 3)

    def test_keep_action_fallback_is_labelled_and_keeps_summary(self):
        seat, outcome = self.decide(TestDoubleBackend({i: 'bad_forecast' for i in range(3)}), condition='C',
                                    keep_action_on_forecast_failure=True)
        self.assertTrue(outcome.result['forecast_failed'])
        self.assertIsNone(outcome.result['probabilities'])
        self.assertIsNone(seat.summary)  # Nothing valid replaced the (empty) previous summary.

    def test_fallback_uses_latest_reply_with_a_legal_action(self):
        _, outcome = self.decide(TestDoubleBackend({0: 'bad_forecast', 1: 'bad_forecast', 2: 'illegal'}),
                                 keep_action_on_forecast_failure=True)
        self.assertEqual(outcome.result['fallback_attempt'], 2)
        with self.assertRaises(DecisionFailure):
            self.decide(TestDoubleBackend({i: 'illegal' for i in range(3)}), keep_action_on_forecast_failure=True)

    def test_action_only_has_no_belief_fields(self):
        backend = TestDoubleBackend()
        self.decide(backend, condition='A')
        body = json.loads(backend.requests[0][1])
        self.assertEqual(set(body), {'decision_packet', 'required_fields'})
        self.assertEqual(body['required_fields'], ['action'])
        self.assertIn('unseen_dominoes', body['decision_packet'])  # Same public input as B and C.
        self.assertNotIn('partner_hand', backend.requests[0][0])


class PiBackendTests(unittest.TestCase):
    def backend(self):
        return PiBackend(agent_dir=Path('.pi-agent'), provider='ollama', model='m:7b', timeout=5)

    def events(self, **message):
        text = {'role': 'assistant', 'content': [{'type': 'thinking', 'thinking': 'secret'},
                                                 {'type': 'text', 'text': '{"action": "pass"}'}],
                'provider': 'ollama', 'model': 'm:7b', 'stopReason': 'stop',
                'usage': {'input': 10, 'output': 5, 'cacheRead': 90, 'totalTokens': 105}}
        text.update(message)
        return '\n'.join(json.dumps(e) for e in ({'type': 'session'}, {'type': 'message_end', 'message': text}))

    def test_runs_tool_free_with_explicit_config_dir(self):
        result = subprocess.CompletedProcess([], 0, self.events(), '')
        with unittest.mock.patch('subprocess.run', return_value=result) as mocked:
            reply = self.backend().complete('system', 'user')
        argv, kwargs = mocked.call_args.args[0], mocked.call_args.kwargs
        for flag in ('--no-tools', '--no-session', '--no-context-files', '--no-extensions', '--no-skills'):
            self.assertIn(flag, argv)
        self.assertEqual(kwargs['env']['PI_CODING_AGENT_DIR'], str(Path('.pi-agent').resolve()))
        self.assertNotEqual(Path(kwargs['cwd']).resolve(), Path.cwd().resolve())
        self.assertEqual(reply.text, '{"action": "pass"}')  # Thinking blocks are discarded.
        self.assertEqual(reply.tokens['prompt'], 100)

    def test_failure_classes(self):
        cases = [(subprocess.CompletedProcess([], 1, '', 'boom'), 'provider_error'),
                 (subprocess.CompletedProcess([], 0, self.events(stopReason='error'), ''), 'provider_error'),
                 (subprocess.CompletedProcess([], 0, self.events(model='other'), ''), 'provider_error'),
                 (subprocess.TimeoutExpired('pi', 5), 'timeout')]
        for effect, kind in cases:
            with self.subTest(kind=kind), unittest.mock.patch('subprocess.run', side_effect=[effect]):
                with self.assertRaises(BackendError) as ctx:
                    self.backend().complete('s', 'u')
                self.assertEqual(ctx.exception.kind, kind)

    def test_preflight_fails_early(self):
        with unittest.mock.patch('shutil.which', return_value=None), self.assertRaises(SetupError):
            self.backend().preflight()
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(SetupError):
            PiBackend(agent_dir=Path(tmp), provider='p', model='m', timeout=1, executable='python3').preflight()


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_conditions_share_seats_dealer_and_deals(self):
        exp = experiment(self.tmp.name)
        quiet_run(exp)
        matches = [json.loads(p.read_text()) for p in (exp.run_dir / 'matches').glob('*/match.json')]
        self.assertEqual(len(matches), 6)
        self.assertTrue(all(m['status'] == 'complete' for m in matches))
        by_seed = {}
        for m in matches:
            by_seed.setdefault(m['seed'], set()).add((m['focal_team'], m['initial_shaker']))
        self.assertTrue(all(len(v) == 1 for v in by_seed.values()))
        self.assertEqual({next(iter(v)) for v in by_seed.values()}, {(0, 0), (1, 0)})  # balanced
        hands = {}
        for r in records(exp.run_dir, 'referee.jsonl'):
            if r['type'] == 'deal':
                hands.setdefault((r['seed'], r['deal_number']), set()).add(json.dumps(r['hands']))
        self.assertTrue(all(len(v) == 1 for v in hands.values()))
        self.assertGreater(sum(1 for (_, n) in hands if n > 1), 0)

    def test_summary_carryover_is_per_seat_and_resets_each_deal(self):
        exp = experiment(self.tmp.name, conditions=['C'], **{'partner-lead-forecast': False})
        backend = TestDoubleBackend()
        quiet_run(exp, backend=backend)
        last = {}
        for r in records(exp.run_dir, 'decisions.jsonl'):
            if r['role'] != 'pi':
                continue
            key = (r['match_id'], r['deal_id'], r['seat'])
            self.assertEqual(r['summary_in'], last.get(key), r['decision_id'])
            last[key] = r['summary_out']
            if r['summary_in'] is not None:
                self.assertIn(f'seat{r["seat"]} deal{r["deal_number"]}', r['summary_in'])
        for _, user in backend.requests:
            body = json.loads(user)
            seat = body['decision_packet']['your_seat']
            self.assertNotIn(f'seat{(seat + 2) % 4}', json.dumps(body['previous_belief_summary']))

    def test_fresh_forecast_has_no_memory(self):
        exp = experiment(self.tmp.name, conditions=['B'])
        backend = TestDoubleBackend()
        quiet_run(exp, backend=backend)
        bodies = [json.loads(u) for _, u in backend.requests]
        self.assertFalse(any('previous_belief_summary' in b for b in bodies))
        gameplay = [b for b in bodies if 'question' not in b]
        self.assertTrue(all('partner_hand' in b['required_fields'] for b in gameplay))
        packets = [b['decision_packet'] for b in gameplay]
        self.assertTrue(all(len(p['unseen_dominoes']) == p['unseen_count'] for p in packets))

    def test_forced_moves_skip_the_model_but_stay_in_history(self):
        exp = experiment(self.tmp.name, conditions=['A'], **{'partner-lead-forecast': False})
        backend = TestDoubleBackend()
        quiet_run(exp, backend=backend)
        decisions = [r for r in records(exp.run_dir, 'decisions.jsonl') if r['role'] == 'pi']
        forced = [r for r in decisions if r['forced']]
        self.assertTrue(forced)
        self.assertTrue(all(r['calls'] == 0 and len(r['legal']) == 1 for r in forced))
        self.assertEqual(backend.calls, sum(r['calls'] for r in decisions))
        # The next model request of the same deal contains the forced domino in its public history.
        checked = 0
        for r in forced:
            later = [d for d in decisions if d['deal_id'] == r['deal_id'] and d['seq'] > r['seq'] and not d['forced']]
            if r['phase'] == 'play' and later:
                plays = [p['domino'] for t in later[0]['request']['completed_tricks'] for p in t['plays']]
                plays += [p['domino'] for p in later[0]['request']['current_trick']]
                self.assertIn(r['accepted']['id'], plays)
                checked += 1
        self.assertGreater(checked, 0)

    def test_resume_completes_without_duplicates_and_refuses_mismatches(self):
        exp = experiment(self.tmp.name)
        quiet_run(exp, max_matches=2)
        partial = exp.run_dir / 'matches' / f'{exp.schedule()[2].match_id}.partial'
        partial.mkdir()
        (partial / 'decisions.jsonl').write_text('{"half": true}\n')
        with self.assertRaises(cfg.ConfigError):
            quiet_run(exp)  # Existing run needs --resume.
        with self.assertRaises(cfg.ConfigError):
            quiet_run(experiment(self.tmp.name, opponents='CHH'), resume=True)
        result = quiet_run(exp, resume=True)
        self.assertEqual((result['finished'], len(result['played'])), (6, 4))
        self.assertFalse(partial.exists())
        ids = [r['decision_id'] for r in records(exp.run_dir, 'decisions.jsonl')]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(len(quiet_run(exp, resume=True)['played']), 0)
        manifest = json.loads((exp.run_dir / 'manifest.json').read_text())
        self.assertEqual(len(manifest['sessions']), 3)
        self.assertNotIn('baseUrl', json.dumps(manifest))

    def test_failures_mark_matches_incomplete_and_stop_on_provider_outage(self):
        exp = experiment(self.tmp.name, conditions=['A'], **{'max-retries': 1})
        quiet_run(exp, backend=TestDoubleBackend({i: 'provider_error' for i in range(10000)}))
        matches = [json.loads(p.read_text()) for p in (exp.run_dir / 'matches').glob('*/match.json')]
        self.assertEqual([m['status'] for m in matches], ['incomplete', 'incomplete'])
        self.assertEqual(matches[0]['failure']['kind'], 'provider_error')
        failed = [r for r in records(exp.run_dir, 'decisions.jsonl') if r.get('status') == 'failed']
        self.assertEqual(len(failed[0]['attempts']), 2)
        # --retry-incomplete replays them; the old attempts are kept aside, not overwritten.
        quiet_run(exp, resume=True, retry_incomplete=True)
        statuses = [json.loads(p.read_text())['status'] for p in (exp.run_dir / 'matches').glob('*/match.json')]
        self.assertEqual(statuses, ['complete', 'complete'])
        self.assertEqual(len(list((exp.run_dir / 'superseded').iterdir())), 2)

    def test_keep_action_matches_are_labelled(self):
        exp = experiment(self.tmp.name, conditions=['B'], **{'match-seeds': 1, 'max-retries': 0,
                                                              'forecast-failure': 'keep-action'})
        quiet_run(exp, backend=TestDoubleBackend({0: 'bad_forecast'}))
        match = json.loads(next((exp.run_dir / 'matches').glob('*/match.json')).read_text())
        self.assertEqual((match['status'], match['forecast_failures_kept']), ('complete', 1))
        summary = analyze.analyze(exp.run_dir, samples=50)
        self.assertEqual(summary['matches']['B']['complete_with_forecast_fallback'], 1)

    def test_backend_must_match_input(self):
        exp = experiment(self.tmp.name, backend='pi')
        with self.assertRaises(cfg.ConfigError):
            quiet_run(exp, backend=TestDoubleBackend())


class AnalysisAndEntryPointTests(unittest.TestCase):
    def test_cli_run_analysis_and_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = run.main(['--input', 'offline_test_double', '--output-root', tmp, '--set', 'match-seeds=2'])
            self.assertEqual(code, 0)
            self.assertIn(TEST_DOUBLE_LABEL, out.getvalue())
            run_dir = Path(tmp) / 'offline-test-double'
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(analyze.main([str(run_dir), '--bootstrap-samples', '100']), 0)
            summary = json.loads((run_dir / 'analysis' / 'summary.json').read_text())
            self.assertTrue(summary['is_test_double'])
            self.assertEqual(summary['pairing_audit']['mismatches'], [])
            self.assertEqual([p['comparison'] for p in summary['paired']], ['B-A', 'C-B', 'C-A'])
            self.assertTrue(all(p['complete_pairs'] == 2 for p in summary['paired']))
            self.assertIn('all', summary['partner_hand_forecasts']['B']['stages'])
            self.assertIn('play-t1', summary['partner_hand_forecasts']['C']['stages'])
            self.assertGreater(summary['partner_behavior_forecasts']['B']['coverage']['realized_targets'], 0)
            self.assertEqual(summary['partner_lead_probe'], {})  # Diagnostic probe off by default.
            self.assertEqual(summary['configuration'], 'focal Pi + HHH teammate vs HHH/HHH')
            self.assertIsNotNone(summary['runtime_estimate'])
            text = replay.show_divergences(replay.load_run(run_dir))
            self.assertIn('first diverge on an identical observation', text)
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(run.main(['--input', 'offline_test_double', '--output-root', tmp,
                                           '--set', 'match-seeds=2']), 2)  # exists, no --resume
            self.assertIn('--resume', err.getvalue())
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(run.main(['--input', 'offline_test_double', '--output-root', tmp,
                                           '--set', 'match-seeds=2', '--resume']), 0)

    def test_smoke_check_with_test_double(self):
        exp = cfg.load(cfg.resolve_input('offline_test_double'))
        lines = []
        self.assertEqual(run.smoke_check(exp, log=lines.append), 0)
        self.assertIn('PASSED', lines[-1])
        self.assertIn('test-double', lines[-1])

    def test_inputs_and_outputs_stay_out_of_the_json_pipeline(self):
        for path in cfg.list_inputs():
            with self.subTest(path=path.name), self.assertRaises(rp.PipelineError):
                rp.parse_config(json.loads(path.read_text()), path)
        self.assertNotEqual(cfg.INPUT_DIR.resolve(), (rp.REPOSITORY / 'configs' / 'pipelines').resolve())
        sizes = {}
        for path in cfg.list_inputs():
            exp = cfg.load(path)
            self.assertEqual(exp.run_dir.parent, cfg.DEFAULT_OUTPUT_ROOT)
            self.assertFalse(str(exp.run_dir).startswith(str(rp.REPOSITORY / 'runs')))
            sizes[path.stem] = len(exp.schedule())
        self.assertEqual(sizes, {'focal_hhh_pilot_5seed': 15, 'focal_hhh_full_50seed': 150,
                                 'focal_piA_pilot_5seed': 15, 'symmetric_pilot_5seed': 15,
                                 'symmetric_full_50seed': 150, 'offline_test_double': 6})

    def test_config_validation(self):
        for args in ({'conditions': ['D']}, {'opponents': 'XYZ'}, {'backend': 'other'},
                     {'forecast-format': 'csv'}, {'unknown-key': 1}, {'seed-list': [1, 1]}):
            with self.subTest(args=args), self.assertRaises(cfg.ConfigError):
                cfg.parse({'schema_version': 1, 'experiment': 'pi_agents', 'name': 'x', 'args': args})
        with self.assertRaises(cfg.ConfigError):  # v2 arguments need schema_version 2.
            cfg.parse({'schema_version': 1, 'experiment': 'pi_agents', 'name': 'x', 'args': {'teammate': 'HHH'}})
        for teammate in ('pi-D', 'XYZ', {'checkpoint': 1}, {'unknown': 'x'}):
            with self.subTest(teammate=teammate), self.assertRaises(cfg.ConfigError):
                cfg.parse({'schema_version': 2, 'experiment': 'pi_agents', 'name': 'x',
                           'args': {'teammate': teammate}})
        exp = cfg.parse({'schema_version': 1, 'experiment': 'pi_agents', 'name': 'x',
                         'args': {'seed-list': [5, 9, 11], 'assignment': 'fixed', 'pi-team': 1,
                                  'initial-shaker': 2}})
        self.assertEqual([(s.seed, s.pi_team, s.initial_shaker) for s in exp.schedule()][::3],
                         [(5, 1, 2), (9, 1, 2), (11, 1, 2)])


TORCH = __import__('importlib').util.find_spec('torch') is not None


def pi_bodies(backend):
    return [json.loads(user) for _, user in backend.requests]


class MixedPartnershipTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_policy_teammate_gets_no_pi_calls_and_scoring_is_focal_relative(self):
        exp = experiment(self.tmp.name, teammate='HHH', assignment='rotate-focal', **{'match-seeds': 4})
        backend = TestDoubleBackend()
        quiet_run(exp, backend=backend)
        matches = {m['match_id']: m for m in
                   (json.loads(p.read_text()) for p in (exp.run_dir / 'matches').glob('*/match.json'))}
        self.assertEqual(len(matches), 12)
        focal_seats = {m['focal_seat'] for m in matches.values()}
        self.assertEqual(focal_seats, {0, 1, 2, 3})
        # Every condition of a seed shares the seats and dealer; the focal position relative to the
        # dealer takes all four values over the first four seeds.
        by_seed = {}
        for m in matches.values():
            by_seed.setdefault(m['seed'], set()).add((m['focal_seat'], m['initial_shaker']))
        self.assertTrue(all(len(v) == 1 for v in by_seed.values()))
        self.assertEqual({(f - d) % 4 for (f, d), in (tuple(v) for v in by_seed.values())}, {0, 1, 2, 3})
        for m in matches.values():
            self.assertEqual(m['pi_seats'], [m['focal_seat']])
            self.assertEqual(m['seat_roles'][str(m['teammate_seat'])],
                             {'role': 'teammate', 'controller': 'policy', 'policy': 'HHH'})
        seats_asked = {(b['decision_packet']['your_seat']) for b in pi_bodies(backend)}
        self.assertTrue(seats_asked <= focal_seats)
        decisions = records(exp.run_dir, 'decisions.jsonl')
        for d in decisions:
            m = matches[d['match_id']]
            if d['seat'] == m['teammate_seat']:
                self.assertEqual((d['role'], d['policy'], d['seat_role']), ('policy', 'HHH', 'teammate'))
            if d['role'] == 'pi':
                self.assertEqual(d['seat'], m['focal_seat'])
        net = {}
        for d in records(exp.run_dir, 'deals.jsonl'):
            net.setdefault(d['match_id'], []).append(d['focal_team_net_marks'])
        for match_id, m in matches.items():
            marks = m['final_marks']
            self.assertEqual(sum(net[match_id]), marks['focal_team'] - marks['opponents'])
            self.assertAlmostEqual(m['net_marks_per_scored_deal'], sum(net[match_id]) / len(net[match_id]))
            self.assertEqual(m['focal_won'], marks['focal_team'] > marks['opponents'])
        manifest = json.loads((exp.run_dir / 'manifest.json').read_text())
        self.assertEqual(manifest['policies']['teammate']['variant'], 'HHH')
        self.assertEqual(manifest['seed_schedule'][1]['focal_seat'], 1)

    def test_pi_teammate_has_its_own_condition_and_isolated_summary(self):
        exp = experiment(self.tmp.name, teammate='pi-C', conditions=['B'], assignment='rotate-focal',
                         **{'match-seeds': 1})
        backend = TestDoubleBackend()
        quiet_run(exp, backend=backend)
        match = json.loads(next((exp.run_dir / 'matches').glob('*/match.json')).read_text())
        focal, mate = match['focal_seat'], match['teammate_seat']
        self.assertEqual(match['pi_conditions'], {str(focal): 'B', str(mate): 'C'})
        self.assertEqual(match['treatment_seats'], [focal])
        for body in pi_bodies(backend):
            seat = body['decision_packet']['your_seat']
            if seat == focal:
                self.assertNotIn('previous_belief_summary', body)
            else:
                self.assertIn('belief_summary', body['required_fields'])
                summary = body['previous_belief_summary']
                self.assertTrue(summary is None or f'seat{mate} ' in summary)
        # Analysis measures the focal seat only; the teammate's decisions are costed separately.
        summary = analyze.analyze(exp.run_dir, samples=20)
        self.assertEqual({c['seat_role'] for c in summary['costs']['B'].values()}, {'focal', 'teammate'})
        focal_n = sum(1 for d in records(exp.run_dir, 'decisions.jsonl')
                      if d['role'] == 'pi' and d['seat'] == focal and not d['forced'])
        self.assertEqual(summary['decision_quality']['B']['eligible_decisions'], focal_n)

    @unittest.skipUnless(TORCH, 'optional rl extra is not installed')
    def test_frozen_policy_teammate(self):
        from research.ppo.checkpoint import save
        from research.ppo.trainer import Config, Trainer
        trainer = Trainer(Config(total_hands=1, hidden_size=8, device='cpu'))
        self.addCleanup(trainer.close)
        path = Path(self.tmp.name) / 'play.pt'
        save(path, trainer)
        exp = experiment(self.tmp.name, conditions=['A'], **{'match-seeds': 1, 'teammate': {
            'checkpoint': str(path), 'bid': 'heuristic', 'trump': 'heuristic', 'play': 'neural'}})
        self.assertEqual(exp.compatibility()['teammate_policy']['playing']['checkpoint']['path'], str(path))
        quiet_run(exp)
        match = json.loads(next((exp.run_dir / 'matches').glob('*/match.json')).read_text())
        self.assertEqual(match['status'], 'complete')
        self.assertEqual(match['seat_roles'][str(match['teammate_seat'])]['controller'], 'policy')
        untrained = experiment(self.tmp.name, conditions=['A'], **{'teammate': {'checkpoint': str(path)}})
        with self.assertRaises(cfg.ConfigError):  # Untrained bid/trump networks are refused, not used.
            run.run_experiment(untrained, log=lambda *_: None)


class CommonObservationTests(unittest.TestCase):
    def snapshot(self):
        state = hand_state()
        for _ in range(4):
            state.apply(legal_action_ids(state.view())[-1] if state.phase == 'bid' else 28)
        state.apply(ACTION_REGISTRY.encode('trump', 6))
        view = state.view()
        return view, build_packet(view, dealer=0, deal_number=1, previous_deals=[])

    def test_conditions_receive_identical_public_inputs(self):
        view, packet = self.snapshot()
        bodies, systems = {}, {}
        for condition in ('A', 'B', 'C'):
            backend = TestDoubleBackend()
            seat = PiSeat(view.seat, condition, backend, max_retries=0, summary_limit=100, forecast_format='keyed')
            seat.decide(packet, legal_actions(view), packet['unseen_dominoes'],
                        behavior=behavior_forecast_applicable(view))
            systems[condition], user = backend.requests[0]
            bodies[condition] = json.loads(user)
        self.assertEqual(bodies['A']['decision_packet'], bodies['B']['decision_packet'])
        self.assertEqual(bodies['B']['decision_packet'], bodies['C']['decision_packet'])
        self.assertEqual(bodies['A']['decision_packet']['unseen_dominoes'], unseen_dominoes(view))
        # Only the required outputs and C's own summary differ.
        self.assertEqual(set(bodies['A']), {'decision_packet', 'required_fields'})
        self.assertEqual(set(bodies['B']), {'decision_packet', 'required_fields'})
        self.assertEqual(set(bodies['C']), {'decision_packet', 'required_fields', 'previous_belief_summary'})
        self.assertEqual(bodies['A']['required_fields'], ['action'])
        self.assertEqual(bodies['B']['required_fields'], ['partner_hand', 'partner_next_trump', 'action'])
        self.assertEqual(bodies['C']['required_fields'],
                         ['partner_hand', 'partner_next_trump', 'belief_summary', 'action'])
        rules = systems['A'].split('RESPONSE')[0]
        self.assertTrue(all(s.startswith(rules) for s in systems.values()))
        self.assertNotIn('partner_next_trump', systems['A'])

    def test_behavior_forecast_applicability_and_validation(self):
        view, packet = self.snapshot()
        self.assertTrue(behavior_forecast_applicable(view))  # Play under sixes, partner holds dominoes.
        self.assertFalse(behavior_forecast_applicable(hand_state().view()))  # Bidding.
        state = hand_state()
        for _ in range(4):
            state.apply(legal_action_ids(state.view())[-1] if state.phase == 'bid' else 28)
        state.apply(ACTION_REGISTRY.encode('trump', None))
        self.assertFalse(behavior_forecast_applicable(state.view()))  # Follow-me: no trump class.
        legal = legal_actions(view)
        label = next(iter(legal))
        unseen = packet['unseen_dominoes']
        check = dict(condition='B', legal=legal, unseen=unseen, summary_limit=100, normalize=normalize_action_id,
                     behavior=True)
        hand = [0.25] * len(unseen)
        with self.assertRaises(ResponseError) as ctx:
            validate_decision({'action': label, 'partner_hand': hand}, **check)
        self.assertEqual((ctx.exception.kind, ctx.exception.action[0]), ('malformed_forecast', label))
        with self.assertRaises(ResponseError) as ctx:
            validate_decision({'action': label, 'partner_hand': hand, 'partner_next_trump': 1.5}, **check)
        self.assertEqual(ctx.exception.kind, 'malformed_forecast')
        ok = validate_decision({'action': label, 'partner_hand': hand, 'partner_next_trump': 0.333}, **check)
        self.assertEqual(ok['behavior'], 0.33)

    def test_runner_requests_behavior_only_on_applicable_plays(self):
        with tempfile.TemporaryDirectory() as tmp:
            exp = experiment(tmp, teammate='HHH', **{'match-seeds': 1})
            quiet_run(exp)
            for d in records(exp.run_dir, 'decisions.jsonl'):
                if d['role'] != 'pi' or d['forced']:
                    continue
                packet = d['request']
                applicable = (packet['phase'] == 'play' and packet['contract']['trump'] != 'follow-me'
                              and packet['dominoes_remaining'][f'seat{packet["partner_seat"]}'] > 0)
                self.assertEqual(d['behavior_requested'], applicable and d['pi_condition'] in ('B', 'C'))
                if d['pi_condition'] == 'A':
                    self.assertIsNone(d['behavior_forecast'])
                self.assertIn('first_attempt', d)
                self.assertIn('action_changed_after_retry', d)


def synthetic_run(matches, deals=(), decisions=()):
    run = {'matches': list(matches), 'deals': list(deals), 'decisions': list(decisions), 'truth': {}, 'hands': {}}
    analyze._upgrade(run)
    return run


def match_row(match_id, condition, seed, won, fallback=0, status='complete'):
    return {'match_id': match_id, 'condition': condition, 'seed': seed, 'status': status, 'focal_team': 0,
            'focal_seat': 0, 'focal_won': won if status == 'complete' else None, 'treatment_seats': [0],
            'forecast_failures_kept': fallback, 'deals_played': 2, 'failure': None,
            'final_marks': {'focal_team': 0, 'opponents': 0}}


class AnalysisMetricTests(unittest.TestCase):
    def test_hand_size_projection_and_ranking(self):
        p = [0.9, 0.1, 0.5, 0.5, 0.0]
        for k in (0, 1, 2, 3, 5):
            q = analyze.project_to_hand_size(p, k)
            self.assertAlmostEqual(sum(q), k, places=9)
            self.assertTrue(all(0 <= x <= 1 for x in q))
            self.assertEqual(q, analyze.project_to_hand_size(p, k))  # Deterministic.
        q = analyze.project_to_hand_size(p, 2)
        self.assertEqual(sorted(range(5), key=lambda i: p[i]), sorted(range(5), key=lambda i: q[i]))
        valid = [0.5, 0.5, 1.0, 0.0]
        self.assertEqual([round(x, 9) for x in analyze.project_to_hand_size(valid, 2)], valid)
        self.assertEqual(analyze.pairwise_ranking([0.9, 0.5, 0.5, 0.1], [1, 1, 0, 0]), ((1 + 1 + 0.5 + 1) / 4, 4))
        self.assertEqual(analyze.pairwise_ranking([0.5, 0.5], [1, 1]), (None, 0))

    def test_primary_outcome_and_paired_sensitivity_counts(self):
        rows = []
        for seed, (a, b, fb) in enumerate([((1, -1), (1, 1), 0), ((-1, -1), (2, -1), 1), ((1, 1), (-1, 1), 0)]):
            rows.append((match_row(f'A{seed}', 'A', seed, False), a))
            rows.append((match_row(f'B{seed}', 'B', seed, True, fallback=fb), b))
        rows.append((match_row('A9', 'A', 9, None, status='incomplete'), ()))
        rows.append((match_row('B9', 'B', 9, True), (3,)))
        matches = [m for m, _ in rows]
        deals = [{'match_id': m['match_id'], 'status': 'complete', 'focal_team_net_marks': v}
                 for m, values in rows for v in values]
        run = synthetic_run(matches, deals)
        values = analyze.match_values(run)
        self.assertEqual((values['A0'], values['B1'], values['A9']), (0.0, 0.5, None))
        (pair,) = analyze.paired_differences(run, ['A', 'B'], samples=200)
        self.assertEqual(pair['comparison'], 'B-A')
        self.assertEqual(pair['complete_pairs'], 3)  # Seed 9 has an incomplete A match.
        self.assertAlmostEqual(pair['net_marks_per_scored_deal_difference'], ((1 - 0) + (0.5 + 1) + (0 - 1)) / 3)
        self.assertAlmostEqual(pair['win_rate_difference'], 1.0)
        free = pair['fallback_free']
        self.assertEqual(free['complete_pairs'], 2)
        self.assertAlmostEqual(free['coverage_of_complete_pairs'], 2 / 3)
        self.assertAlmostEqual(free['net_marks_per_scored_deal_difference'], ((1 - 0) + (0 - 1)) / 2)
        self.assertIsNotNone(pair['net_marks_ci95'])

    def test_behavior_forecasts_align_to_the_partners_next_play(self):
        def decision(seq, seat, **extra):
            base = {'match_id': 'm', 'condition': 'B', 'deal_id': 'm/deal01', 'decision_id': f'm/deal01/{seq:03d}',
                    'seq': seq, 'seat': seat, 'kind': 'gameplay', 'phase': 'play', 'forced': False,
                    'role': 'pi' if seat == 0 else 'policy', 'pi_condition': 'B', 'seat_role': 'focal',
                    'status': 'ok', 'accepted': None, 'legal': {}}
            base.update(extra)
            return base

        def forecast(seq, p):
            return decision(seq, 0, behavior_requested=True, accepted={'id': '6-6'},
                            behavior_forecast={'partner_seat': 2, 'trump': 'sixes', 'probability': p})

        # Two forecasts target the partner's play at seq 3 (6-5, a trump; it could have played 2-1):
        # the latest counts as primary. The partner's next play after seq 6 never happens because the
        # deal stopped early (failed match), so that forecast is unresolved.
        decisions = [forecast(1, 0.2), decision(2, 1, accepted={'id': '4-1'}), forecast(2, 0.9),
                     decision(3, 2, accepted={'id': '6-5'}, legal={'6-5': 1, '2-1': 2}),
                     forecast(5, 0.4), decision(6, 2, accepted={'id': '3-1'}, legal={'3-1': 1}),
                     forecast(7, 0.5)]
        decisions[2]['seq'] = 2.5  # Ordered after seq 2, still before the target.
        run = synthetic_run([match_row('m', 'B', 1, True)], decisions=decisions)
        b = analyze.behavior_scores(run, ['B'])['B']
        self.assertEqual(b['coverage']['valid'], 4)
        self.assertEqual(b['coverage']['realized_targets'], 3)
        self.assertEqual(b['coverage']['unresolved'], {'no_subsequent_partner_play': 1})
        self.assertEqual(b['all_forecasts_realized']['n'], 3)
        self.assertEqual(b['latest_per_target_all']['n'], 2)
        primary = b['latest_per_target_eligible']
        self.assertEqual(primary['n'], 1)  # The seq-6 play had no trump/non-trump choice.
        self.assertAlmostEqual(primary['brier'], (0.9 - 1.0) ** 2)

    def test_revised_runs_refuse_to_resume_older_prompt_versions(self):
        with tempfile.TemporaryDirectory() as tmp:
            exp = experiment(tmp, conditions=['A'], **{'match-seeds': 1})
            quiet_run(exp)
            path = exp.run_dir / 'manifest.json'
            manifest = json.loads(path.read_text())
            manifest['compatibility']['prompt_version'] = 'pi42-prompts-v2'
            manifest['compatibility_sha256'] = 'old'
            path.write_text(json.dumps(manifest))
            with self.assertRaises(cfg.ConfigError) as ctx:
                quiet_run(exp, resume=True)
            self.assertIn('prompt_version', str(ctx.exception))

    def test_legacy_schema_one_logs_remain_analyzable(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / 'old'
            match_dir = run_dir / 'matches' / 'C-s1-pi0-d0'
            match_dir.mkdir(parents=True)
            (run_dir / 'manifest.json').write_text(json.dumps({
                'run_id': 'old', 'backend': {'label': 'pi', 'provider': 'ollama', 'model': 'm'},
                'prompt_version': 'pi42-prompts-v2', 'compatibility': {'args': {'conditions': ['C']}},
                'seed_schedule': [{'match_ids': {'C': 'C-s1-pi0-d0'}}]}))
            (match_dir / 'match.json').write_text(json.dumps({
                'match_id': 'C-s1-pi0-d0', 'condition': 'C', 'seed': 1, 'pi_team': 0, 'pi_seats': [0, 2],
                'initial_shaker': 0, 'status': 'complete', 'failure': None, 'pi_won': False,
                'final_marks': {'pi': 1, 'opponents': 7}, 'deals_played': 2, 'forecast_failures_kept': 0,
                'wall_time_s': 10.0}))
            (match_dir / 'deals.jsonl').write_text('\n'.join(json.dumps({
                'match_id': 'C-s1-pi0-d0', 'condition': 'C', 'seed': 1, 'deal_number': n, 'deal_hash': str(n),
                'status': 'complete', 'bidder': 1, 'bidder_role': 'opponent', 'bid': '30 points',
                'bid_strength': 30, 'made': True, 'pi_net_marks': v}) for n, v in ((1, 1), (2, -7))) + '\n')
            (match_dir / 'decisions.jsonl').write_text(json.dumps({
                'match_id': 'C-s1-pi0-d0', 'condition': 'C', 'decision_id': 'C-s1-pi0-d0/deal01/001',
                'deal_id': 'C-s1-pi0-d0/deal01', 'seq': 1, 'seat': 2, 'kind': 'gameplay', 'role': 'pi',
                'phase': 'bid', 'trick_number': None, 'forced': False, 'status': 'ok', 'legal': {'pass': 28},
                'accepted': {'id': 'pass', 'action_id': 28}, 'request': {'dealer_must_bid': False},
                'calls': 2, 'retries': 1, 'attempts': [
                    {'status': 'failed', 'error_kind': 'illegal_action', 'latency_s': 1.0, 'tokens': None},
                    {'status': 'ok', 'error_kind': None, 'latency_s': 1.0, 'tokens': None}]}) + '\n')
            (match_dir / 'referee.jsonl').write_text('')
            summary = analyze.analyze(run_dir, samples=20)
            self.assertEqual(summary['record_schema'], 1)
            self.assertEqual(summary['matches']['C']['mean_net_marks_per_scored_deal'], -3.0)
            self.assertEqual(summary['bidding']['C']['opportunities'], 1)  # Both legacy Pi seats are treated.
            self.assertEqual(summary['bidding']['C']['contracts_by_bidder']['opponent'], {'n': 2, 'made': 2})
            quality = summary['decision_quality']['C']
            self.assertEqual(quality['first_attempt_invalid_action'], 1.0)
            self.assertIsNone(quality['action_changed_after_retry'])  # Not recorded before v3.
            self.assertIn('Historical run', analyze.markdown(summary))


class HHHPlayAuditTests(unittest.TestCase):
    def test_one_mark_contracts_reconstruct_and_replay_with_hhh(self):
        from experiments.pi_agents import hhh_play_audit as audit
        with tempfile.TemporaryDirectory() as tmp:
            exp = experiment(tmp, teammate='HHH', assignment='rotate-focal', **{'match-seeds': 3})
            quiet_run(exp)
            summary = audit.run_audit(exp.run_dir)
            rec = summary['reconciliation']
            self.assertGreater(summary['contracts'], 0)
            self.assertEqual(rec['won_auction'] + rec['outbid'], rec['focal_one_mark_bids_placed'])
            self.assertEqual(summary['reconstruction_mismatches'], [])
            check = summary['hhh_policy_check']
            self.assertEqual(check['reproduced'], check['recorded_hhh_plays'])
            self.assertEqual(sum(summary['counts'].values()), summary['paired_contracts'])
            for row in summary['rows']:
                self.assertEqual(row['bid'], '1 mark (all 42 points)')
                self.assertEqual(row['bidder_seat'], row['focal_seat'])
                self.assertEqual((row['original_tricks_played'], row['hhh_tricks_played']), (7, 7))
            self.assertFalse(audit.is_one_mark_bid(ACTION_REGISTRY[29].value))  # bid-30 also scores one mark.


if __name__ == '__main__':
    unittest.main()
