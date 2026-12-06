"""texas42.belief.evaluate_play_moves and examples.play_move_evaluator.

Late-game fixtures are small enough to enumerate every hidden allocation by
brute force; the evaluator is compared with direct HHH rollouts written
independently here (engine HandState + HeuristicAgent observations only).
"""
import contextlib
import copy
import io
import itertools
import random
import unittest
import unittest.mock

from examples import play_move_evaluator as cli
from examples.endgame_oracle import generate_endgame
from texas42 import belief
from texas42.agents import variant_factory
from texas42.agents.base import PrivilegedState
from texas42.belief import (
    AllocationShortfall, compare_play_moves, count_worlds, enumerate_worlds, evaluate_play_moves, hidden_constraints,
    sample_world, world_state,
)
from texas42.selfplay import observation_from_view

DECLARER = (1, 2, 0)   # deal seed, tricks remaining, partial plays: declarer to move, 27 allocations
DEFENDER = (1, 2, 1)   # one move later: defender to move, 30 allocations
PAIRED = (2, 2, 0)     # declarer to move, 60 allocations; moves 4 and 11 differ in every outcome cell


def position(spec):
    seed, remaining, partial = spec
    state = generate_endgame(seed, remaining, policy='HHH', partial_plays=partial)
    return state, observation_from_view(state.view(), ruleset_id=state.ruleset_id)


def brute_force_allocations(obs):
    """Every split of the unseen dominoes into the other seats' hand sizes that the
    engine accepts when replaying the public history (follow-suit included)."""
    constraints = hidden_constraints(obs)
    others = [s for s in range(4) if s != obs.seat]
    out = set()

    def assign(index, remaining, hands):
        if index == len(others):
            world = PrivilegedState(tuple(tuple(sorted(h)) for h in hands))
            try:
                world_state(obs, world)
            except ValueError:
                return
            out.add(world)
            return
        seat = others[index]
        for chosen in itertools.combinations(remaining, constraints.slots[seat]):
            hands[seat] = list(chosen)
            assign(index + 1, [d for d in remaining if d not in chosen], hands)

    hands = [[], [], [], []]
    hands[obs.seat] = list(constraints.observer_hand)
    assign(0, list(constraints.unknown), hands)
    return out


def direct_rollouts(obs, worlds, policy='HHH'):
    """{action: (win rate, mean final points)} from plain engine rollouts."""
    team = obs.seat % 2
    out = {}
    for action in obs.legal_action_ids:
        wins = points = 0
        for world in worlds:
            state = world_state(obs, world)
            state.apply(action)
            agents = [variant_factory(policy)(seat, 0) for seat in range(4)]
            for seat, agent in enumerate(agents):
                agent.reset(seat)
            while state.result is None:
                view_obs = observation_from_view(state.view(), ruleset_id=state.ruleset_id)
                state.apply(agents[view_obs.seat].act(view_obs))
            wins += state.result.scoring_team == team
            points += state.result.team_points[team]
        out[action] = (wins / len(worlds), points / len(worlds))
    return out


def snapshot(state):
    return copy.deepcopy((state.hands, state.trick, state.completed, state.points, state.seat, state.phase,
                          state.contract, state.result))


class PlayMoveEvaluationTests(unittest.TestCase):
    def test_exhaustive_matches_direct_rollouts_for_declarer_and_defender(self):
        roles = set()
        for spec in (DECLARER, DEFENDER):
            with self.subTest(spec=spec):
                state, obs = position(spec)
                worlds = brute_force_allocations(obs)
                self.assertEqual(set(enumerate_worlds(hidden_constraints(obs))), worlds)
                self.assertEqual(count_worlds(hidden_constraints(obs)), len(worlds))
                result = evaluate_play_moves(obs, allocations=len(worlds), seed=5, sampling='exhaustive')
                roles.add(result.acting_team_role)
                self.assertEqual(result.completed_allocations, len(worlds))
                self.assertEqual(result.continuation, 'HHH')
                expected = direct_rollouts(obs, worlds)
                self.assertEqual([r.action_id for r in result.rows], sorted(obs.legal_action_ids))
                for row in result.rows:
                    win, points = expected[row.action_id]
                    self.assertEqual(row.rollouts, len(worlds))
                    self.assertAlmostEqual(row.win_probability, win, places=12)
                    self.assertAlmostEqual(row.mean_final_points, points, places=12)
                    self.assertIsNone(row.win_standard_error)  # Exact under the uniform prior.
                best = max(w for w, _ in expected.values())
                self.assertEqual(set(result.best_win_actions),
                                 {a for a, (w, _) in expected.items() if abs(w - best) < 1e-12})
        self.assertEqual(roles, {'declarer', 'defender'})

    def test_sampled_allocations_match_direct_rollouts_over_the_same_draws(self):
        _, obs = position(DEFENDER)
        result = evaluate_play_moves(obs, allocations=40, seed=17)
        rng = random.Random(17)
        draws = [sample_world(hidden_constraints(obs), rng) for _ in range(40)]
        self.assertEqual((result.requested_allocations, result.completed_allocations), (40, 40))
        self.assertEqual(result.distinct_allocations, len(set(draws)))
        expected = direct_rollouts(obs, draws)
        for row in result.rows:
            self.assertAlmostEqual(row.win_probability, expected[row.action_id][0], places=12)
            self.assertAlmostEqual(row.mean_final_points, expected[row.action_id][1], places=12)

    def test_same_information_set_with_a_different_hidden_deal_gives_identical_results(self):
        state, obs = position(DEFENDER)
        true_hands = tuple(tuple(sorted(d.id for d in hand)) for hand in state.hands)
        other = next(w for w in enumerate_worlds(hidden_constraints(obs)) if w.hands != true_hands)
        alternative = world_state(obs, other)  # A different deal behind the same public record.
        alt_obs = observation_from_view(alternative.view(), ruleset_id=alternative.ruleset_id)
        self.assertNotEqual(tuple(tuple(sorted(d.id for d in h)) for h in alternative.hands), true_hands)
        self.assertEqual(alt_obs, obs)
        for sampling, n in (('uniform', 25), ('exhaustive', 64)):
            self.assertEqual(evaluate_play_moves(alt_obs, allocations=n, seed=3, sampling=sampling),
                             evaluate_play_moves(obs, allocations=n, seed=3, sampling=sampling))

    def test_candidate_order_and_subsets_do_not_change_values(self):
        state, obs = position((11, 4, 1))  # Four legal moves, sampled.
        full = {r.action_id: r for r in evaluate_play_moves(obs, allocations=60, seed=9).rows}
        legal = list(obs.legal_action_ids)
        for order in (legal[::-1], legal[1:] + legal[:1], legal[2:]):
            rows = evaluate_play_moves(obs, allocations=60, seed=9, actions=order).rows
            self.assertEqual([r.action_id for r in rows], sorted(order))
            for row in rows:
                self.assertEqual((row.win_probability, row.mean_final_points),
                                 (full[row.action_id].win_probability, full[row.action_id].mean_final_points))

    def test_source_state_and_observation_are_untouched(self):
        state, obs = position((11, 4, 1))
        before, obs_before = snapshot(state), copy.deepcopy(obs)
        evaluate_play_moves(obs, allocations=30, seed=1)
        evaluate_play_moves(obs, allocations=30, seed=1, continuation='HHR', replicates=2)
        self.assertEqual(snapshot(state), before)
        self.assertEqual(obs, obs_before)

    def test_random_continuations_are_seeded_and_replicated(self):
        _, obs = position((11, 4, 1))
        first = evaluate_play_moves(obs, allocations=20, seed=4, continuation='HHR', replicates=3)
        self.assertEqual(first, evaluate_play_moves(obs, allocations=20, seed=4, continuation='HHR', replicates=3))
        self.assertTrue(all(r.rollouts == 60 and r.completed_allocations == 20 for r in first.rows))
        self.assertEqual(first.continuation, 'HHR')

    def test_shortfalls_are_explicit(self):
        _, obs = position(DEFENDER)
        with self.assertRaises(AllocationShortfall):
            evaluate_play_moves(obs, allocations=10, seed=1, sampling='exhaustive')  # 30 > 10
        real = belief.world_state
        calls = {'n': 0}

        def flaky(o, w):
            calls['n'] += 1
            if calls['n'] == 1:
                raise ValueError('injected reconstruction failure')
            return real(o, w)

        with unittest.mock.patch.object(belief, 'world_state', flaky):
            with self.assertRaises(AllocationShortfall):
                evaluate_play_moves(obs, allocations=5, seed=1)
            calls['n'] = 0
            result = evaluate_play_moves(obs, allocations=5, seed=1, allow_shortfall=True)
        self.assertEqual((result.requested_allocations, result.completed_allocations), (5, 4))
        self.assertIn('injected', result.shortfall)

    def test_rejects_non_play_positions(self):
        from texas42.actions import PLAY_ACTIONS
        from texas42.arena import generate_schedule
        from texas42.state import HandState
        deal = generate_schedule(1, 1, shaker=0)[0]
        state = HandState([[PLAY_ACTIONS[i] for i in h] for h in deal.hands], 0, (0, 0), 7)  # Bidding phase.
        with self.assertRaises(ValueError):
            evaluate_play_moves(observation_from_view(state.view()), allocations=1, seed=0)

    def test_paired_comparison_counts_and_exact_gap(self):
        _, obs = position(PAIRED)
        worlds = brute_force_allocations(obs)
        self.assertEqual(len(worlds), 60)
        result = evaluate_play_moves(obs, allocations=60, seed=5, sampling='exhaustive')
        c = compare_play_moves(result, 4, 11)
        # Regression values, cross-checked below against independent rollouts.
        self.assertEqual((c.both_win, c.only_a_wins, c.only_b_wins, c.both_lose), (7, 13, 10, 30))
        self.assertEqual((c.rollouts, c.allocations), (60, 60))
        self.assertAlmostEqual(c.difference, 3 / 60, places=12)
        self.assertTrue(c.exact)
        self.assertIsNone(c.standard_error)
        team = obs.seat % 2
        cells = {(True, True): 0, (True, False): 0, (False, True): 0, (False, False): 0}
        for world in worlds:
            wins = []
            for action in (4, 11):
                state = world_state(obs, world)
                state.apply(action)
                agents = [variant_factory('HHH')(seat, 0) for seat in range(4)]
                for seat, agent in enumerate(agents):
                    agent.reset(seat)
                while state.result is None:
                    o = observation_from_view(state.view(), ruleset_id=state.ruleset_id)
                    state.apply(agents[o.seat].act(o))
                wins.append(state.result.scoring_team == team)
            cells[tuple(wins)] += 1
        self.assertEqual((cells[True, True], cells[True, False], cells[False, True], cells[False, False]),
                         (7, 13, 10, 30))
        # Swapping A and B mirrors the counts and negates the gap.
        swapped = compare_play_moves(result, 11, 4)
        self.assertEqual((swapped.only_a_wins, swapped.only_b_wins), (10, 13))
        self.assertAlmostEqual(swapped.difference, -c.difference, places=12)
        with self.assertRaises(ValueError):
            compare_play_moves(result, 4, 4)

    def test_paired_standard_error_averages_replicates_within_draws(self):
        _, obs = position(PAIRED)
        result = evaluate_play_moves(obs, allocations=30, seed=8, continuation='HHR', replicates=3)
        a, b = (r for r in result.rows if r.action_id in (4, 11))
        diffs = [x - y for x, y in zip(a.win_outcomes, b.win_outcomes)]
        means = [sum(diffs[3 * i:3 * i + 3]) / 3 for i in range(30)]
        gap = sum(means) / 30
        se = (sum((m - gap) ** 2 for m in means) / 29 / 30) ** 0.5
        c = compare_play_moves(result, 4, 11)
        self.assertFalse(c.exact)
        self.assertAlmostEqual(c.difference, a.win_probability - b.win_probability, places=12)
        self.assertAlmostEqual(c.difference, gap, places=12)
        self.assertAlmostEqual(c.standard_error, se, places=12)
        self.assertEqual(c.both_win + c.only_a_wins + c.only_b_wins + c.both_lose, 90)
        # Exhaustive but random continuation: never labelled exact.
        random_exhaustive = evaluate_play_moves(obs, allocations=60, seed=8, sampling='exhaustive',
                                                continuation='HHR')
        self.assertFalse(random_exhaustive.deterministic)
        self.assertIsNotNone(random_exhaustive.rows[0].win_standard_error)
        self.assertIsNone(compare_play_moves(random_exhaustive, 4, 11).standard_error)
        self.assertFalse(compare_play_moves(random_exhaustive, 4, 11).exact)

    def test_cli(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = cli.main(['--seed', '1', '--remaining', '2', '--partial-plays', '1', '--allocations', '64',
                             '--sampling', 'exhaustive'])
        self.assertEqual(code, 0)
        text = out.getvalue()
        self.assertIn('Continuation policy: HHH', text)
        self.assertIn('Sampling: exhaustive', text)
        self.assertIn('Highest deal-win probability (all ties)', text)
        err = io.StringIO()
        with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(cli.main(['--seed', '1', '--remaining', '2', '--partial-plays', '1',
                                       '--allocations', '8', '--sampling', 'exhaustive']), 3)
        self.assertIn('exceed', err.getvalue())
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(cli.main(['--seed', '2', '--remaining', '2', '--sampling', 'exhaustive',
                                       '--allocations', '60', '--compare-moves', '4', '11']), 0)
        self.assertIn('Only A wins:      13', out.getvalue())
        self.assertIn('+0.0500 (exact under the stated model)', out.getvalue())
        err = io.StringIO()
        with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(cli.main(['--seed', '2', '--remaining', '2', '--allocations', '10',
                                       '--compare-moves', '4', '27']), 2)
        self.assertIn('--compare-moves', err.getvalue())


if __name__ == '__main__':
    unittest.main()
