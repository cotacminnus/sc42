"""Rank the acting player's legal dominoes against a fixed continuation policy.

    python -m examples.play_move_evaluator --seed 11 --remaining 3 --partial-plays 1 --allocations 500

Question: given only what the acting player knows, which legal domino gives
its team the highest probability of winning the deal if, after this move,
all four seats follow a fixed policy (HHH by default)?

Position: reproducible from (--seed, --remaining, --partial-plays,
--position-policy) exactly as examples.endgame_oracle builds endgames: deal
`seed` from texas42.arena.generate_schedule, let the position policy bid and
play until `remaining` tricks are left, then play `partial-plays` more moves.
The acting seat is whoever is to move there.

Evaluation (texas42.belief.evaluate_play_moves): allocations of the unseen
dominoes are drawn once from the acting seat's Observation (uniform over the
hard-consistent deals; no bidding or play-choice likelihood) or listed
exhaustively; every legal move is forced on the same allocations and rolled
out to the end of the hand by the continuation policy, each seat seeing only
its own observation. The true hidden hands are never read by the evaluator.
"""
from __future__ import annotations

import argparse
import json
import sys

from texas42.actions import PLAY_ACTIONS
from texas42.agents import VARIANTS
from texas42.belief import AllocationShortfall, SAMPLING_METHODS, compare_play_moves, evaluate_play_moves
from texas42.models import trump_name
from texas42.phases import Phase
from texas42.players import format_hand
from texas42.selfplay import observation_from_view

from examples.endgame_oracle import generate_endgame


def describe_information_set(obs) -> list[str]:
    """What the acting seat knows (its own hand and public play), nothing hidden."""
    view = obs.view
    lines = [f'Acting seat {obs.seat} (team {obs.seat % 2}); bidder seat {view.bidder} (team {view.bidder % 2}), '
             f'bid {view.bid}, trump {trump_name(view.trump)}',
             f'Team points so far: team 0 = {view.team_points[0]}, team 1 = {view.team_points[1]}',
             f'Own hand: {format_hand([PLAY_ACTIONS[i] for i in sorted(view.hand)])}']
    for number, trick in enumerate(view.completed_tricks, start=1):
        lines.append(f'Trick {number}: ' + ' '.join(f'{seat}:{PLAY_ACTIONS[d]}' for seat, d in trick))
    lines.append('Current trick: ' + (' '.join(f'{seat}:{PLAY_ACTIONS[d]}' for seat, d in view.trick)
                                      or '(acting seat leads)'))
    return lines


def report(evaluation) -> list[str]:
    e = evaluation
    lines = [f'Continuation policy: {e.continuation} in all four seats after the candidate move',
             f'Sampling: {e.sampling} ({e.sampling_description})',
             f'Seed {e.seed}; allocations requested {e.requested_allocations}, completed {e.completed_allocations}, '
             f'distinct {e.distinct_allocations} of {e.consistent_allocations} consistent; '
             f'replicates per allocation {e.replicates}',
             f'Acting team role: {e.acting_team_role}; win = the engine credits the acting team with the marks',
             '']
    if e.shortfall:
        lines.insert(0, f'SHORTFALL: {e.shortfall}')
    lines.append('ID  Domino  Allocations  Rollouts  P(win deal)  (+/- SE)  Mean final points  Best')
    for r in e.rows:
        se = 'exact' if r.win_standard_error is None else f'{r.win_standard_error:.3f}'
        tags = ', '.join(t for t, on in (('win', r.best_win_probability), ('points', r.best_mean_points)) if on)
        lines.append(f'{r.action_id:2d}  {r.domino:6s}  {r.completed_allocations:11d}  {r.rollouts:8d}  '
                     f'{r.win_probability:11.4f}  {se:>8s}  {r.mean_final_points:17.2f}  {tags}')
    best = ', '.join(f'{PLAY_ACTIONS[a]} ({a})' for a in e.best_win_actions)
    points = ', '.join(f'{PLAY_ACTIONS[a]} ({a})' for a in e.best_points_actions)
    lines += ['', f'Highest deal-win probability (all ties): {best}',
              f'Highest mean final points (all ties): {points}']
    if set(e.best_win_actions) != set(e.best_points_actions):
        lines.append('Note: maximizing win probability and maximizing expected points favour different moves here.')
    return lines


def comparison_report(c) -> list[str]:
    a, b = f'{PLAY_ACTIONS[c.action_a]} ({c.action_a})', f'{PLAY_ACTIONS[c.action_b]} ({c.action_b})'
    gap = f'{c.difference:+.4f}'
    if c.exact:
        gap += ' (exact under the stated model)'
    elif c.standard_error is not None:
        gap += f' +/- {c.standard_error:.4f} paired SE'
    return ['', f'Paired comparison: A = {a}, B = {b}; same {c.rollouts} rollouts on {c.allocations} allocations',
            f'  Both win:     {c.both_win:6d}',
            f'  Only A wins:  {c.only_a_wins:6d}',
            f'  Only B wins:  {c.only_b_wins:6d}',
            f'  Both lose:    {c.both_lose:6d}',
            f'  P(win|A) - P(win|B) = {gap}',
            f'  Error basis: {c.error_basis}']


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    position = parser.add_argument_group('position')
    position.add_argument('--seed', type=int, required=True, help='deal seed (generate_schedule)')
    position.add_argument('--remaining', type=int, choices=range(1, 8), default=3, help='tricks left at the position')
    position.add_argument('--partial-plays', type=int, choices=range(4), default=0,
                          help='moves already played in the current trick')
    position.add_argument('--position-policy', choices=tuple(VARIANTS), default='HHH',
                          help='policy that bids and plays up to the position')
    evaluation = parser.add_argument_group('evaluation')
    evaluation.add_argument('--allocations', type=int, default=256,
                            help='uniform: allocations drawn; exhaustive: maximum allowed')
    evaluation.add_argument('--eval-seed', type=int, help='evaluation seed (default: --seed)')
    evaluation.add_argument('--sampling', choices=tuple(SAMPLING_METHODS), default='uniform')
    evaluation.add_argument('--continuation', choices=tuple(VARIANTS), default='HHH')
    evaluation.add_argument('--replicates', type=int, default=1,
                            help='rollouts per allocation and move (1 suffices for deterministic HHH)')
    evaluation.add_argument('--allow-shortfall', action='store_true',
                            help='report instead of failing when some allocations cannot be reconstructed')
    evaluation.add_argument('--compare-moves', nargs=2, type=int, metavar=('ID_A', 'ID_B'),
                            help='pair two legal moves on the same rollouts: win/loss counts and P(win|A) - P(win|B)')
    parser.add_argument('--json', action='store_true', help='print the result as JSON')
    args = parser.parse_args(argv)

    state = generate_endgame(args.seed, args.remaining, policy=args.position_policy,
                             partial_plays=args.partial_plays)
    if state.phase != Phase.PLAY or state.result is not None:
        print('error: the position is not a play decision', file=sys.stderr)
        return 2
    obs = observation_from_view(state.view(), ruleset_id=state.ruleset_id)
    try:
        result = evaluate_play_moves(obs, allocations=args.allocations,
                                     seed=args.seed if args.eval_seed is None else args.eval_seed,
                                     continuation=args.continuation, sampling=args.sampling,
                                     replicates=args.replicates, allow_shortfall=args.allow_shortfall)
    except AllocationShortfall as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 3
    comparison = None
    if args.compare_moves:
        try:
            comparison = compare_play_moves(result, *args.compare_moves)
        except ValueError as exc:
            print(f'error: --compare-moves: {exc}', file=sys.stderr)
            return 2
    if args.json:
        from dataclasses import asdict
        payload = asdict(result)
        del payload['allocations']  # Hypothetical deals; the counts above summarise them.
        for row in payload['rows']:
            del row['win_outcomes']  # Per-rollout detail; the comparison summarises it.
        print(json.dumps({'position': {'seed': args.seed, 'remaining': args.remaining,
                                       'partial_plays': args.partial_plays,
                                       'position_policy': args.position_policy},
                          **payload, 'comparison': None if comparison is None else asdict(comparison)}, indent=2))
        return 0
    lines = describe_information_set(obs) + [''] + report(result)
    if comparison is not None:
        lines += comparison_report(comparison)
    print('\n'.join(lines))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
