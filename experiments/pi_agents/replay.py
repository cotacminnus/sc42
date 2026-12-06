"""Inspect saved decisions offline: divergences between conditions, one decision, or one deal.

    python -m experiments.pi_agents.replay RUN_DIR --divergences [--pair B,A] [--seed S]
    python -m experiments.pi_agents.replay RUN_DIR --decision 'B-s20261205-pi0-d0/deal01/004'
    python -m experiments.pi_agents.replay RUN_DIR --deal 'B-s20261205-pi0-d0/deal01'

A divergence is the first Pi decision of a matched seed where two conditions
saw an identical seat-visible observation (same observation_key) but chose
different actions. Never contacts Pi; --deal shows public play only.
"""
from __future__ import annotations

if __package__ in (None, ''):  # Allow `python path/to/replay.py` from any directory.
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = 'experiments.pi_agents'

import argparse
from collections import defaultdict
import json
from pathlib import Path

from .analyze import _treatment, load_run


def _pi_sequence(run, match_id):
    """The match's treatment-seat model decisions (a Pi teammate with a fixed condition is excluded)."""
    return [d for d in run['decisions'] if d['match_id'] == match_id and _treatment(run, d)]


def divergences(run, pair=None, seed=None) -> list[dict]:
    matches = defaultdict(dict)
    for m in run['matches']:
        matches[m['seed']][m['condition']] = m['match_id']
    conditions = run['manifest']['compatibility']['args']['conditions']
    pairs = [tuple(pair)] if pair else [(a, b) for i, a in enumerate(conditions) for b in conditions[i + 1:]]
    found = []
    for s in sorted(matches):
        if seed is not None and s != seed:
            continue
        for a, b in pairs:
            if a not in matches[s] or b not in matches[s]:
                continue
            first, second = (_pi_sequence(run, matches[s][c]) for c in (a, b))
            for x, y in zip(first, second):
                if x['observation_key'] != y['observation_key']:
                    break  # Histories already differ (should follow an earlier divergence).
                if x['accepted'] and y['accepted'] and x['accepted']['id'] != y['accepted']['id']:
                    found.append({'seed': s, 'pair': (a, b), 'records': (x, y)})
                    break
    return found


def _observation(packet) -> list[str]:
    lines = [f'deal {packet["deal_number"]}, phase {packet["phase"]}, seat {packet["your_seat"]} '
             f'(partner {packet["partner_seat"]}), dealer {packet["dealer"]}, marks '
             f'{packet["match"]["your_team_marks"]}-{packet["match"]["opponent_marks"]} to {packet["match"]["target_marks"]}',
             f'hand: {" ".join(packet["your_hand"])}',
             'auction: ' + (', '.join(f'S{c["seat"]} {c["call"]}' for c in packet['auction']) or '(none yet)')]
    if packet.get('contract'):
        c = packet['contract']
        lines.append(f'contract: S{c["bidder"]} {c["bid"]}, trump {c["trump"] or "(not yet named)"}')
    for trick in packet.get('completed_tricks', []):
        lines.append(f'trick {trick["number"]}: ' + ' '.join(f'S{p["seat"]}:{p["domino"]}' for p in trick['plays'])
                     + f' -> S{trick["winner"]} +{trick["points"]}')
    if 'current_trick' in packet:
        lines.append('current trick: ' + (' '.join(f'S{p["seat"]}:{p["domino"]}' for p in packet['current_trick'])
                                          or '(you lead)'))
    if 'legal_actions' in packet:
        lines.append('legal: ' + ' '.join(a['id'] for a in packet['legal_actions']))
    return lines


def _choice(record) -> list[str]:
    lines = [f'  [{record["condition"]}] chose {record["accepted"]["id"]}  ({record["decision_id"]}, '
             f'{record.get("calls", 0)} call(s), {record.get("latency_s") or 0:.1f} s)']
    if record.get('summary_in') is not None or record.get('summary_out') is not None:
        lines.append(f'      summary in : {record.get("summary_in")}')
        lines.append(f'      summary out: {record.get("summary_out")}')
    if record.get('behavior_forecast'):
        lines.append(f'      partner next domino is trump: p={record["behavior_forecast"]["probability"]:.2f}')
    if record.get('status') == 'forecast_failed':
        lines.append(f'      forecast fallback: action from attempt {record.get("fallback_attempt")}')
    if record.get('forecast'):
        top = sorted(zip(record['forecast']['probabilities'], record['forecast']['unseen']), reverse=True)[:7]
        lines.append('      partner forecast (top 7): ' + ' '.join(f'{d}={p:.2f}' for p, d in top))
    return lines


def show_divergences(run, pair=None, seed=None) -> str:
    out = []
    for item in divergences(run, pair, seed):
        a, b = item['records']
        out.append(f'=== seed {item["seed"]}: {item["pair"][0]} vs {item["pair"][1]} first diverge on an identical observation')
        out += _observation(a['request']) + _choice(a) + _choice(b) + ['']
    return '\n'.join(out) or 'No divergences on identical observations found.'


def show_decision(run, decision_id) -> str:
    for record in run['decisions']:
        if record['decision_id'] == decision_id:
            return json.dumps(record, indent=2)
    raise SystemExit(f'No decision {decision_id!r}')


def show_deal(run, deal_id) -> str:
    rows = [d for d in run['decisions'] if d['deal_id'] == deal_id and d['kind'] == 'gameplay']
    if not rows:
        raise SystemExit(f'No deal {deal_id!r}')
    out = [f'{deal_id} (public actions in order)']
    for d in rows:
        tag = 'forced' if d.get('forced') else d['status']
        who = f'S{d["seat"]} {d["seat_role"][:4]} ' + (f'Pi-{d.get("pi_condition", d["condition"])}'
                                                          if d['role'] == 'pi' else str(d.get('policy')))
        trick = f' t{d["trick_number"]}' if d['trick_number'] else ''
        action = d['accepted']['id'] if d['accepted'] else f'FAILED ({d.get("failure_kind")})'
        out.append(f'{d["seq"]:3d} {d["phase"]:5s}{trick:4s} {who:20s} {action:14s} [{tag}]')
    deal = next((x for x in run['deals'] if x['deal_id'] == deal_id), None)
    if deal and deal['status'] == 'complete':
        out.append(f'result: S{deal["bidder"]} bid {deal["bid"]} ({deal["trump"]}), points {deal["team_points"]}, '
                   f'{"made" if deal["made"] else "set"}; focal-team net marks {deal["focal_team_net_marks"]:+d}')
    return '\n'.join(out)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('run_dir', type=Path)
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument('--divergences', action='store_true')
    what.add_argument('--decision', help='print one full decision record (request, replies, forecast)')
    what.add_argument('--deal', help='list the public actions of one deal, e.g. MATCH_ID/deal01')
    parser.add_argument('--pair', help='two conditions, e.g. B,A (default: every pair)')
    parser.add_argument('--seed', type=int)
    options = parser.parse_args(argv)
    run = load_run(options.run_dir)
    if options.divergences:
        print(show_divergences(run, options.pair.split(',') if options.pair else None, options.seed))
    elif options.decision:
        print(show_decision(run, options.decision))
    else:
        print(show_deal(run, options.deal))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
