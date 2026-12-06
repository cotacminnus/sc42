"""experiments.pi_agents.partner_reveal: offline, with scripted responders only."""
import contextlib
import copy
import io
import json
import tempfile
import unittest
from pathlib import Path

from experiments.pi_agents import partner_reveal as pr
from experiments.pi_agents.backends import BackendError, Reply, TestDoubleBackend
from experiments.pi_agents.packets import domino_label
from texas42.agents import variant_factory
from texas42.agents.base import PrivilegedState
from texas42.belief import enumerate_worlds, hidden_constraints, world_state
from texas42.selfplay import observation_from_view

LATE = pr.Eligibility(min_tricks_remaining=2, max_tricks_remaining=2)  # Small exact fixtures.


class Scripted:
    """Scripted responder: choose(packet, reveal) -> label, or an exception to raise."""
    label = 'scripted test responder (NOT a language model)'
    provider = model = 'scripted'

    def __init__(self, choose):
        self.choose = choose
        self.requests = []

    def preflight(self):
        return {'backend': self.label}

    def complete(self, system, user):
        self.requests.append((system, user))
        packet = json.loads(user)['decision_packet']
        answer = self.choose(packet, pr.REVEAL_KEY in packet)
        if isinstance(answer, Exception):
            raise answer
        return Reply(json.dumps({'action': answer}), 0.0, None)


def first_legal(packet, reveal):
    return packet['legal_actions'][0]['id']


def by_condition(ordinary_index, reveal_index):
    def choose(packet, reveal):
        return packet['legal_actions'][reveal_index if reveal else ordinary_index]['id']
    return choose


def positions(split='smoke', deals=12, rule=pr.Eligibility()):
    return pr.build_manifest(split, deals, rule)['positions']


def rollout_win(state, action_id):
    """Independent reference: copy, force, HHH from ordinary observations, engine scoring."""
    state = copy.deepcopy(state)
    team = state.seat % 2
    state.apply(action_id)
    agents = [variant_factory('HHH')(seat, 0) for seat in range(4)]
    for seat, agent in enumerate(agents):
        agent.reset(seat)
    while state.result is None:
        obs = observation_from_view(state.view(), ruleset_id=state.ruleset_id)
        state.apply(agents[obs.seat].act(obs))
    return state.result.scoring_team == team, state.result


class SelectionTests(unittest.TestCase):
    def test_manifest_is_reproducible_frozen_and_complete(self):
        first = pr.build_manifest('smoke', 10, pr.Eligibility())
        self.assertEqual(first, pr.build_manifest('smoke', 10, pr.Eligibility()))
        counts = first['counts']
        self.assertEqual(counts['deals_attempted'], 10)
        self.assertEqual(counts['eligible_positions'] + counts['excluded'], 10)
        self.assertEqual(sorted(tuple(p['condition_order']) for p in first['positions']).count(pr.CONDITIONS), 5)
        for position in first['positions']:
            state = pr.restore(position['deal_seed'], position['decision_index'], position['state_fingerprint'])
            self.assertEqual(state.seat, position['seat'])
            self.assertEqual(list(state.legal_action_ids()), position['legal_action_ids'])
            self.assertEqual(7 - len(state.completed), position['tricks_remaining'])
            self.assertTrue(pr.Eligibility().accepts(state))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'm.json'
            path.write_text(json.dumps(first))
            self.assertEqual(pr.load_manifest(path), first)
            tampered = dict(first, positions=first['positions'][1:])
            path.write_text(json.dumps(tampered))
            with self.assertRaises(ValueError):
                pr.load_manifest(path)

    def test_first_eligible_decision_and_tricks_remaining_definition(self):
        rule = pr.Eligibility(min_tricks_remaining=2, max_tricks_remaining=3, plays_in_trick=(1, 2, 3))
        position, _ = pr.select_position(pr.SPLIT_BASES['smoke'] + 3, rule)
        state, agents = pr.seeded_deal(position['deal_seed'], 'HHH')
        for step in range(position['decision_index']):
            self.assertFalse(rule.accepts(state), f'earlier eligible decision at step {step}')
            pr._advance(state, agents)
        self.assertTrue(rule.accepts(state))
        self.assertEqual(position['tricks_remaining'], 7 - len(state.completed))
        self.assertIn(position['plays_in_trick'], (1, 2, 3))
        self.assertIn(position['tricks_remaining'], (2, 3))  # Partial trick counts as remaining.

    def test_random_pick_is_one_of_all_eligible_decisions_including_follows(self):
        rule = pr.Eligibility(pick='random')
        plays = set()
        for index in range(15):
            seed = pr.SPLIT_BASES['smoke'] + index
            state, agents = pr.seeded_deal(seed, 'HHH')
            eligible, step = [], 0
            while state.result is None:
                if rule.accepts(state):
                    eligible.append(step)
                pr._advance(state, agents)
                step += 1
            position, _ = pr.select_position(seed, rule)
            self.assertIn(position['decision_index'], eligible)
            plays.add(position['plays_in_trick'])
        self.assertTrue(plays - {0})  # Follows are selected, not only leads.

    def test_exclusions_random_pick_and_disjoint_splits(self):
        impossible = pr.build_manifest('smoke', 3, pr.Eligibility(min_legal_moves=8))
        self.assertEqual(impossible['counts']['excluded'], 3)
        self.assertEqual(impossible['exclusions'][0]['reason'], 'no eligible play decision')
        rule = pr.Eligibility(pick='random')
        self.assertEqual(pr.build_manifest('smoke', 6, rule), pr.build_manifest('smoke', 6, rule))
        seeds = {split: {p['deal_seed'] for p in positions(split, 5)} for split in ('pilot', 'eval', 'smoke')}
        self.assertFalse(seeds['pilot'] & seeds['eval'] or seeds['pilot'] & seeds['smoke']
                         or seeds['eval'] & seeds['smoke'])
        with self.assertRaises(ValueError):
            pr.build_manifest('eval', 1, rule, start=pr.MAX_DEALS_PER_SPLIT)


class PromptTests(unittest.TestCase):
    def test_reveal_adds_exactly_the_partner_hand(self):
        for position in positions(deals=6):
            state = pr.restore(position['deal_seed'], position['decision_index'])
            ordinary = json.loads(pr.build_user_prompt(state, reveal=False))
            reveal = json.loads(pr.build_user_prompt(state, reveal=True))
            extra = set(reveal['decision_packet']) - set(ordinary['decision_packet'])
            self.assertEqual(extra, {pr.REVEAL_KEY})
            del reveal['decision_packet'][pr.REVEAL_KEY]
            self.assertEqual(reveal, ordinary)  # Everything else, legal-move order included, is identical.
            partner = (state.seat + 2) % 4
            revealed = json.loads(pr.build_user_prompt(state, reveal=True))['decision_packet'][pr.REVEAL_KEY]
            self.assertEqual(sorted(revealed), sorted(domino_label(d) for d in state.hands[partner]))
            text = pr.build_user_prompt(state, reveal=True)
            self.assertNotIn(str(position['deal_seed']), text)
            self.assertNotIn('match', ordinary['decision_packet'])
            self.assertEqual([a['id'] for a in ordinary['decision_packet']['legal_actions']],
                             position['legal_labels'])

    def test_opponent_hands_never_reach_either_prompt(self):
        position = positions(deals=1, rule=LATE)[0]
        state = pr.restore(position['deal_seed'], position['decision_index'])
        obs = observation_from_view(state.view(), ruleset_id=state.ruleset_id)
        partner = (state.seat + 2) % 4
        actual = [sorted(d.id for d in hand) for hand in state.hands]
        same_partner = different_partner = None
        for world in enumerate_worlds(hidden_constraints(obs)):
            hands = [sorted(h) for h in world.hands]
            if hands == actual:
                continue
            if hands[partner] == actual[partner] and same_partner is None:
                same_partner = world_state(obs, world)
            if hands[partner] != actual[partner] and different_partner is None:
                different_partner = world_state(obs, world)
        self.assertIsNotNone(same_partner)
        # Only the opponents' split changed: both prompts identical.
        for reveal in (False, True):
            self.assertEqual(pr.build_user_prompt(same_partner, reveal=reveal),
                             pr.build_user_prompt(state, reveal=reveal))
        # Partner hand changed: the ordinary prompt cannot tell.
        self.assertEqual(pr.build_user_prompt(different_partner, reveal=False),
                         pr.build_user_prompt(state, reveal=False))
        self.assertNotEqual(pr.build_user_prompt(different_partner, reveal=True),
                            pr.build_user_prompt(state, reveal=True))

    def test_same_system_prompt_fresh_requests_and_same_retry_policy(self):
        position = positions(deals=1)[0]
        state = pr.restore(position['deal_seed'], position['decision_index'])
        backend = Scripted(lambda packet, reveal: 'not-a-domino')
        results = {reveal: pr.ask(backend, state, reveal=reveal, max_retries=2) for reveal in (False, True)}
        self.assertEqual(len(backend.requests), 6)
        self.assertEqual({system for system, _ in backend.requests}, {pr.SYSTEM_PROMPT})
        for result in results.values():
            self.assertEqual((result['status'], result['action_id'], result['failure_kind']),
                             ('failed', None, 'illegal_action'))  # Never substituted.
            self.assertEqual(len(result['attempts']), 3)
        self.assertIn('previous_reply_rejected', json.loads(backend.requests[1][1]))


class ScoringTests(unittest.TestCase):
    def test_scores_every_move_on_the_actual_deal_and_preserves_state(self):
        for position in positions(deals=4):
            state = pr.restore(position['deal_seed'], position['decision_index'])
            before = copy.deepcopy(state)
            outcomes = pr.score_moves(state)
            self.assertEqual(pr.state_fingerprint(state), pr.state_fingerprint(before))
            for action_id, outcome in outcomes.items():
                win, result = rollout_win(state, action_id)
                self.assertEqual(outcome['win'], win)
                self.assertEqual(outcome['team_points'], result.team_points[state.seat % 2])

    def test_declarer_and_defender_wins_follow_engine_scoring(self):
        roles = {}
        for position in positions(deals=12):
            roles.setdefault(position['role'], position)
        self.assertEqual(set(roles), {'declarer', 'defender'})
        for role, position in roles.items():
            state = pr.restore(position['deal_seed'], position['decision_index'])
            for action_id, outcome in pr.score_moves(state).items():
                _, result = rollout_win(state, action_id)
                bidding_team_made = result.scoring_team == state.contract.bidder % 2
                self.assertEqual(outcome['win'], bidding_team_made if role == 'declarer' else not bidding_team_made)

    def test_same_move_reuses_one_outcome(self):
        manifest = pr.build_manifest('smoke', 4, pr.Eligibility())
        with tempfile.TemporaryDirectory() as tmp:
            pr.run(manifest, Path(tmp), Scripted(first_legal), diagnostic_cap=None, log=lambda *_: None)
            records = [json.loads(line) for line in (Path(tmp) / 'records.jsonl').read_text().splitlines()]
        for record in records:
            self.assertTrue(record['same_move'])
            self.assertEqual(record['ordinary']['action_id'], record['reveal']['action_id'])
            self.assertEqual(record['ordinary']['win'], record['reveal']['win'])
            self.assertEqual(record['ordinary']['win'],
                             record['actual_outcomes'][str(record['ordinary']['action_id'])]['win'])


class StatisticsTests(unittest.TestCase):
    def test_paired_counts_and_gain(self):
        records = [{'valid_pair': True, 'reveal': {'win': r}, 'ordinary': {'win': o}}
                   for r, o in [(True, True)] * 3 + [(True, False)] * 4 + [(False, True)] + [(False, False)] * 2]
        records.append({'valid_pair': False, 'reveal': {'win': True}, 'ordinary': {'win': None}})
        self.assertEqual(pr.paired_counts(records), (3, 4, 1, 2))
        summary = pr.paired_summary(*pr.paired_counts(records))
        self.assertEqual(summary['valid_pairs'], 10)
        self.assertAlmostEqual(summary['gain_pp'], 100 * (4 - 1) / 10)
        self.assertAlmostEqual(summary['reveal_win_rate'] - summary['ordinary_win_rate'], 0.3)
        self.assertAlmostEqual(summary['mcnemar_exact_p'], 0.375)  # 2 * P(X <= 1), X ~ Bin(5, 1/2)

    def test_newcombe_interval_matches_published_example(self):
        # Fagerland, Lydersen & Laake (2014): (1, 1, 7, 12) -> -0.286 (-0.507, -0.026).
        summary = pr.paired_summary(1, 1, 7, 12)
        self.assertAlmostEqual(summary['gain_pp'], -28.57, places=2)
        self.assertAlmostEqual(summary['ci95_pp'][0], -50.7, places=1)
        self.assertAlmostEqual(summary['ci95_pp'][1], -2.6, places=1)

    def test_zero_discordant_and_empty_samples(self):
        summary = pr.paired_summary(4, 0, 0, 6)
        self.assertEqual(summary['gain_pp'], 0.0)
        self.assertLess(summary['ci95_pp'][0], 0)
        self.assertGreater(summary['ci95_pp'][1], 0)
        self.assertEqual(summary['mcnemar_exact_p'], 1.0)
        self.assertIn('no discordant pairs', summary['note'])
        self.assertLessEqual(pr.paired_summary(0, 5, 0, 0)['ci95_pp'][1], 100.0)
        empty = pr.paired_summary(0, 0, 0, 0)
        self.assertIsNone(empty['gain_pp'])
        self.assertIn('no valid pairs', empty['note'])


class DiagnosticTests(unittest.TestCase):
    def test_grouped_value_on_known_outcomes(self):
        x, y = (1, 2), (3, 4)  # Partner (seat 2) hands; seats 1 and 3 hold the rest.
        allocations = [PrivilegedState(((0,), (5, 6), x, (7, 8))), PrivilegedState(((0,), (7, 8), x, (5, 6))),
                       PrivilegedState(((0,), (5, 6), y, (7, 8))), PrivilegedState(((0,), (7, 8), y, (5, 6)))]
        outcomes = {10: (1.0, 1.0, 0.0, 0.0), 11: (0.0, 0.0, 1.0, 0.0), 12: (1.0, 0.0, 1.0, 0.0)}
        result = pr.partner_information_value(allocations, outcomes, partner=2)
        self.assertEqual(result['partner_hand_groups'], 2)
        self.assertEqual(result['best_fixed_moves'], [10, 12])
        self.assertAlmostEqual(result['best_fixed_move_win_rate'], 0.5)
        # Group x: best is 10 (2 wins); group y: best is 11 or 12 (1 win) -> (2 + 1) / 4.
        self.assertAlmostEqual(result['informed_win_rate'], 0.75)
        self.assertAlmostEqual(result['value_of_partner_information'], 0.25)

    def test_exact_diagnostic_matches_brute_force_on_a_late_fixture(self):
        position = positions(deals=1, rule=LATE)[0]
        state = pr.restore(position['deal_seed'], position['decision_index'])
        obs = observation_from_view(state.view(), ruleset_id=state.ruleset_id)
        partner = (state.seat + 2) % 4
        groups = {}
        for world in enumerate_worlds(hidden_constraints(obs)):
            hypothetical = world_state(obs, world)
            wins = {a: rollout_win(hypothetical, a)[0] for a in state.legal_action_ids()}
            groups.setdefault(tuple(sorted(world.hands[partner])), []).append(wins)
        n = sum(len(g) for g in groups.values())
        best_fixed = max(sum(w[a] for g in groups.values() for w in g) for a in state.legal_action_ids()) / n
        informed = sum(max(sum(w[a] for w in g) for a in state.legal_action_ids()) for g in groups.values()) / n
        diagnostic = pr.exact_diagnostic(state, cap=10_000)
        self.assertEqual(diagnostic['status'], 'computed')
        self.assertEqual(diagnostic['allocations'], n)
        self.assertAlmostEqual(diagnostic['best_fixed_move_win_rate'], best_fixed, places=12)
        self.assertAlmostEqual(diagnostic['informed_win_rate'], informed, places=12)
        actual = tuple(sorted(d.id for d in state.hands[partner]))
        for a in state.legal_action_ids():
            expected = sum(w[a] for w in groups[actual]) / len(groups[actual])
            self.assertAlmostEqual(diagnostic['actual_partner_group']['move_win_rates'][str(a)], expected, places=12)

    def test_cap_skips_diagnostic_without_excluding_the_position(self):
        manifest = pr.build_manifest('smoke', 3, pr.Eligibility())
        with tempfile.TemporaryDirectory() as tmp:
            summary = pr.run(manifest, Path(tmp), Scripted(first_legal), diagnostic_cap=1, log=lambda *_: None)
        self.assertEqual(summary['valid_pairs'], 3)
        self.assertEqual(summary['exact_diagnostic']['skipped'], 3)
        self.assertEqual(summary['primary']['valid_pairs'], 3)


class RunTests(unittest.TestCase):
    def test_failures_are_reported_not_substituted(self):
        manifest = pr.build_manifest('smoke', 4, pr.Eligibility())

        def choose(packet, reveal):
            if reveal and packet['your_seat'] == manifest['positions'][0]['seat']:
                return BackendError('timeout', 'injected')
            return packet['legal_actions'][0]['id']

        with tempfile.TemporaryDirectory() as tmp:
            summary = pr.run(manifest, Path(tmp), Scripted(choose), max_retries=1, diagnostic_cap=None,
                             log=lambda *_: None)
            records = [json.loads(line) for line in (Path(tmp) / 'records.jsonl').read_text().splitlines()]
        failed = [r for r in records if not r['valid_pair']]
        self.assertTrue(failed)
        for record in failed:
            self.assertEqual(record['reveal'], {**record['reveal'], 'status': 'failed', 'action_id': None,
                                                'win': None, 'failure_kind': 'timeout', 'attempts': 2})
        f = summary['failures_by_condition']
        self.assertEqual(f['reveal']['failed'], len(failed))
        self.assertEqual(f['ordinary']['failed'], 0)
        self.assertEqual(summary['primary']['valid_pairs'], 4 - len(failed))
        self.assertAlmostEqual(summary['paired_coverage'], (4 - len(failed)) / 4)

    def test_resume_repeats_no_completed_call_and_rejects_changed_settings(self):
        manifest = pr.build_manifest('smoke', 4, pr.Eligibility())
        with tempfile.TemporaryDirectory() as tmp:
            first = Scripted(by_condition(0, 1))
            pr.run(manifest, Path(tmp), first, limit=2, diagnostic_cap=None, log=lambda *_: None)
            self.assertEqual(len(first.requests), 4)
            second = Scripted(by_condition(0, 1))
            summary = pr.run(manifest, Path(tmp), second, diagnostic_cap=None, log=lambda *_: None)
            self.assertEqual(len(second.requests), 4)  # Only positions 3 and 4.
            self.assertEqual(summary['positions_scored'], 4)
            again = Scripted(by_condition(0, 1))
            pr.run(manifest, Path(tmp), again, diagnostic_cap=None, log=lambda *_: None)
            self.assertEqual(again.requests, [])
            with self.assertRaises(ValueError):
                pr.run(manifest, Path(tmp), Scripted(first_legal), max_retries=5, diagnostic_cap=None,
                       log=lambda *_: None)
            calls = (Path(tmp) / 'calls.jsonl').read_text().splitlines()
            self.assertEqual(len(calls), 8)

    def test_cli_offline_smoke(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / 'manifest.json'
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(pr.main(['select', '--split', 'smoke', '--deals', '3', '--output', str(manifest)]), 0)
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(pr.main(['select', '--split', 'smoke', '--deals', '3', '--output', str(manifest)]), 2)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = pr.main(['run', '--manifest', str(manifest), '--output-dir', str(Path(tmp) / 'run'),
                                '--backend', 'scripted', '--no-diagnostic'])
            self.assertEqual(code, 0)
            self.assertIn('PIPELINE VERIFICATION ONLY', out.getvalue())
            summary = json.loads((Path(tmp) / 'run' / 'summary.json').read_text())
            self.assertTrue(summary['pipeline_verification_only'])
            self.assertEqual(summary['settings']['backend'], TestDoubleBackend.label)


if __name__ == '__main__':
    unittest.main()
