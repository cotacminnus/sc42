"""Offline counterfactual: replay every focal-Pi "1 mark" contract with HHH card play.

    python -m experiments.pi_agents.hhh_play_audit experiments/pi_agents/outputs/focal-hhh-pilot-5seed

For each deal in which the focal Pi seat won the auction with the engine's
1-mark bid (Bid(points=None, marks=1), which needs all 42 points, as opposed
to a point bid that also awards one mark), the audit:

1. restores the referee's four hands, the dealer, the pre-deal match score and
   the ruleset in a texas42.state.HandState, and applies the recorded auction
   and the recorded trump declaration;
2. validates the reconstruction by replaying every recorded play through the
   engine, checking that it reproduces the logged winner, points and marks;
3. restores the same pre-lead state again and lets the pilot's HHH play policy
   choose every domino in all four seats, opening lead included, from normal
   seat-visible observations;
4. compares both outcomes from the bidder's side.

No Pi calls, no new deals, no search. Output goes to a sibling directory
<run_dir>-hhh-play-audit/ (contracts.csv, summary.json, summary.md).
"""
from __future__ import annotations

if __package__ in (None, ''):  # Allow `python path/to/hhh_play_audit.py` from any directory.
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = 'experiments.pi_agents'

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

from texas42.actions import ACTION_REGISTRY, PLAY_ACTIONS
from texas42.agents.hybrid import variant_factory
from texas42.legality import legal_action_ids
from texas42.models import Bid
from texas42.players import PlayView
from texas42.selfplay import observation_from_view
from texas42.state import HandState

from .analyze import load_run
from .packets import bid_text, domino_label, trump_label
from .run import derived_seed

POLICY = 'HHH'
CATEGORIES = ('both made', 'Pi lost / HHH made', 'Pi made / HHH lost', 'both lost')


def is_one_mark_bid(bid) -> bool:
    """The engine's 1-mark bid identity; a 30-41 point bid also scores one mark but is not this."""
    return isinstance(bid, Bid) and bid.points is None and bid.marks == 1


def _pre_deal_marks(run, match_id, deal_number) -> tuple[int, int]:
    """Absolute team marks before this deal, from the engine's per-deal awards."""
    marks = [0, 0]
    for d in run['deals']:
        if d['match_id'] == match_id and d['status'] == 'complete' and d['deal_number'] < deal_number:
            marks[d['scoring_team']] += d['marks_awarded']
    return tuple(marks)


def _new_state(run, deal, match) -> HandState:
    hands = run['hands'][deal['deal_id']]['hands']
    return HandState([[PLAY_ACTIONS[i] for i in hand] for hand in hands], deal['dealer'],
                     _pre_deal_marks(run, deal['match_id'], deal['deal_number']), match['target_marks'],
                     run['manifest']['ruleset_id'])


def _apply(state: HandState, record: dict) -> None:
    view = state.view()
    action_id = record['accepted']['action_id']
    if view.seat != record['seat']:
        raise ValueError(f'{record["decision_id"]}: engine expects seat {view.seat}, log has seat {record["seat"]}')
    if action_id not in legal_action_ids(view):
        raise ValueError(f'{record["decision_id"]}: logged action {action_id} is illegal')
    state.apply(action_id)


def _plays(completed) -> list[list[tuple[int, str]]]:
    return [[(seat, domino_label(d)) for seat, d in trick] for trick in completed]


def _bidder_view(result, bidder) -> dict:
    team = bidder % 2
    return {'made': result.scoring_team == team, 'bidder_points': result.team_points[team],
            'defender_points': result.team_points[1 - team], 'marks_awarded': result.marks_awarded}


def _hhh_agents(deal, match) -> dict:
    agents = {}
    for seat in range(4):
        role = match['seat_roles'][str(seat)]['role']
        tag = {'opponent': 'opponent', 'teammate': 'teammate'}.get(role, 'audit-focal')
        agents[seat] = variant_factory(POLICY)(seat, derived_seed(deal['seed'], tag, seat))
        agents[seat].reset(seat)
    return agents


def audit_deal(run, deal, match, decisions):
    """Return one CSV row (dict) for a qualifying deal."""
    pre_lead = [d for d in decisions if d['phase'] in ('bid', 'trump')]
    plays = [d for d in decisions if d['phase'] == 'play']
    row = {'condition': deal['condition'], 'match_id': deal['match_id'], 'match_seed': deal['seed'],
           'deal_id': deal['deal_id'], 'deal_number': deal['deal_number'], 'deal_hash': deal['deal_hash'],
           'focal_seat': match['focal_seat'], 'bidder_seat': deal['bidder'], 'dealer': deal['dealer']}
    marks = _pre_deal_marks(run, deal['match_id'], deal['deal_number'])
    row['pre_deal_marks_focal_team'] = marks[match['focal_team']]
    row['pre_deal_marks_opponents'] = marks[1 - match['focal_team']]

    # 1-2. Reconstruct and validate against the log.
    problems = []
    original = _new_state(run, deal, match)
    for record in pre_lead:
        _apply(original, record)
    contract = original.contract
    if contract is None or contract.bidder != deal['bidder'] or not is_one_mark_bid(contract.bid):
        problems.append('auction does not reproduce a focal 1-mark contract')
    row['bid'] = bid_text(contract.bid) if contract else None
    lead_snapshot = [r['decision_id'] for r in pre_lead]
    agents = _hhh_agents(deal, match)
    ruleset = run['manifest']['ruleset_id']
    checked = agreed = 0
    for record in plays:
        if record['role'] == 'policy':  # The pilot's own HHH seats: the rebuilt policy must agree.
            choice = agents[record['seat']].act(observation_from_view(original.view(), ruleset_id=ruleset))
            checked += 1
            agreed += choice == record['accepted']['action_id']
        _apply(original, record)
    row['hhh_policy_plays_checked'] = checked
    row['hhh_policy_plays_reproduced'] = agreed
    if agreed != checked:
        problems.append(f'rebuilt HHH reproduces {agreed}/{checked} recorded HHH plays')
    result = original.result
    if result is None:
        problems.append('recorded plays do not finish the hand')
    else:
        row['trump'] = trump_label(result.trump)
        if trump_label(result.trump) != deal['trump']:
            problems.append(f'trump {trump_label(result.trump)} != logged {deal["trump"]}')
        for key, logged in (('scoring_team', deal['scoring_team']), ('marks_awarded', deal['marks_awarded']),
                            ('team_points', deal['team_points'])):
            value = list(getattr(result, key)) if key == 'team_points' else getattr(result, key)
            if value != logged:
                problems.append(f'{key} {value} != logged {logged}')
    row['reconstruction_ok'] = not problems
    row['reconstruction_issue'] = '; '.join(problems)
    if result is None:
        return row
    orig = _bidder_view(result, deal['bidder'])
    original_tricks = _plays(original.completed)

    # 3. Same pre-lead state; HHH plays every seat. HHH's play delegate is the
    # deterministic HeuristicAgent; seeds follow the pilot's derivation anyway.
    counter = _new_state(run, deal, match)
    for record in pre_lead:
        _apply(counter, record)
    agents = _hhh_agents(deal, match)
    while counter.result is None:
        view = counter.view()
        if not isinstance(view, PlayView):
            raise RuntimeError('counterfactual left the play phase')
        counter.apply(agents[view.seat].act(observation_from_view(view, ruleset_id=ruleset)))
    hhh = _bidder_view(counter.result, deal['bidder'])
    hhh_tricks = _plays(counter.completed)

    # 4. Compare from the bidder's side.
    divergence = next((n for n, (a, b) in enumerate(zip(original_tricks, hhh_tricks), start=1) if a != b), None)
    row.update({
        'original_made': orig['made'], 'original_bidder_points': orig['bidder_points'],
        'original_defender_points': orig['defender_points'], 'original_tricks_played': len(original_tricks),
        'hhh_made': hhh['made'], 'hhh_bidder_points': hhh['bidder_points'],
        'hhh_defender_points': hhh['defender_points'], 'hhh_tricks_played': len(hhh_tricks),
        'marks_at_stake': orig['marks_awarded'],
        'first_divergent_trick': divergence,
        'early_termination': ('none: the engine plays all 7 tricks'
                              if len(original_tricks) == 7 and len(hhh_tricks) == 7 else 'yes'),
        'pre_lead_decisions': len(lead_snapshot),
        'original_opening_lead': original_tricks[0][0][1], 'hhh_opening_lead': hhh_tricks[0][0][1],
    })
    row['category'] = {(True, True): 'both made', (False, True): 'Pi lost / HHH made',
                       (True, False): 'Pi made / HHH lost', (False, False): 'both lost'}[
        (orig['made'], hhh['made'])]
    return row


def reconcile_bids(run) -> dict:
    """1-mark bids placed by the focal seat vs 1-mark contracts the focal seat won and declared."""
    placed = []
    for d in run['decisions']:
        if (d['kind'] == 'gameplay' and d['role'] == 'pi' and d['seat_role'] == 'focal' and d['phase'] == 'bid'
                and d.get('accepted') and is_one_mark_bid(ACTION_REGISTRY[d['accepted']['action_id']].value)):
            placed.append(d)
    deals = {d['deal_id']: d for d in run['deals']}
    won = [d for d in placed if deals.get(d['deal_id'], {}).get('bidder') == d['seat']]
    return {'placed': placed, 'won': won,
            'outbid': [d for d in placed if d not in won]}


def run_audit(run_dir: Path) -> dict:
    run = load_run(run_dir)
    by_deal = defaultdict(list)
    for d in run['decisions']:
        if d['kind'] == 'gameplay':
            by_deal[d['deal_id']].append(d)
    for rows in by_deal.values():
        rows.sort(key=lambda d: d['seq'])
    bids = reconcile_bids(run)
    declared = {d['deal_id'] for d in run['decisions'] if d['kind'] == 'gameplay' and d['phase'] == 'trump'
                and d['seat_role'] == 'focal' and d.get('accepted')}
    rows = []
    for won in sorted(bids['won'], key=lambda d: d['decision_id']):
        deal = next(x for x in run['deals'] if x['deal_id'] == won['deal_id'])
        if deal['status'] != 'complete' or won['deal_id'] not in declared:
            continue
        rows.append(audit_deal(run, deal, run['by_match'][deal['match_id']], by_deal[deal['deal_id']]))
    valid = [r for r in rows if r['reconstruction_ok']]
    counts = Counter(r['category'] for r in valid)
    lost = counts['Pi lost / HHH made'] + counts['both lost']
    by_condition = {c: dict(Counter(r['category'] for r in valid if r['condition'] == c))
                    for c in sorted({r['condition'] for r in rows})}
    distinct = defaultdict(list)
    for r in valid:
        distinct[r['deal_hash']].append(r['category'])
    return {
        'run_dir': str(run_dir), 'policy': POLICY,
        'reconciliation': {
            'focal_one_mark_bids_placed': len(bids['placed']),
            'placed_by_condition': dict(Counter(d['condition'] for d in bids['placed'])),
            'won_auction': len(bids['won']), 'outbid': len(bids['outbid']),
            'won_and_declared_trump': len(rows),
            'note': 'analyze.py "calls" counts bids placed; a contract also needs the auction won and trump declared'},
        'hhh_policy_check': {'recorded_hhh_plays': sum(r['hhh_policy_plays_checked'] for r in rows),
                             'reproduced': sum(r['hhh_policy_plays_reproduced'] for r in rows)},
        'contracts': len(rows), 'reconstruction_mismatches': [r['deal_id'] for r in rows if not r['reconstruction_ok']],
        'paired_contracts': len(valid), 'counts': {c: counts[c] for c in CATEGORIES},
        'originally_lost': lost,
        'rescue_rate': counts['Pi lost / HHH made'] / lost if lost else None,
        'by_condition': by_condition,
        'distinct_deals': len(distinct),
        'distinct_deals_detail': {h: v for h, v in distinct.items()},
        'assumptions': [
            'Hands, dealer and seats come from the referee deal record; the pre-deal match score is the sum '
            'of engine marks_awarded over the match\'s earlier deals; ruleset from the manifest.',
            'The recorded auction and trump declaration are applied unchanged (engine actions by ID).',
            'HHH = texas42.agents.hybrid variant HHH in every seat from the pre-lead state. Its play delegate '
            'is the deterministic, stateless HeuristicAgent, so seeds cannot change its choices; seeds still '
            'follow the pilot: derived_seed(match seed, "opponent"|"teammate", seat), and derived_seed(match '
            'seed, "audit-focal", seat) for the focal seat, which had no simulator policy in the pilot.',
            'Outcomes are from the bidder\'s side: made = the engine credits the bidding team.'],
        'rows': rows,
    }


FIELDS = ('condition', 'match_seed', 'match_id', 'deal_id', 'deal_number', 'deal_hash', 'focal_seat',
          'bidder_seat', 'dealer', 'pre_deal_marks_focal_team', 'pre_deal_marks_opponents', 'bid', 'trump',
          'reconstruction_ok', 'reconstruction_issue', 'original_made', 'original_bidder_points',
          'original_defender_points', 'hhh_made', 'hhh_bidder_points', 'hhh_defender_points', 'marks_at_stake',
          'category', 'first_divergent_trick', 'original_opening_lead', 'hhh_opening_lead',
          'original_tricks_played', 'hhh_tricks_played', 'early_termination', 'hhh_policy_plays_checked',
          'hhh_policy_plays_reproduced')


def markdown(summary: dict) -> str:
    rec = summary['reconciliation']
    counts = summary['counts']
    rate = summary['rescue_rate']
    lines = [
        '# HHH-play counterfactual for focal-Pi 1-mark contracts', '',
        f'Source run: `{summary["run_dir"]}`. Offline replay through `texas42.state.HandState`; no Pi calls.', '',
        '## Reconciliation', '',
        f'- Focal 1-mark bids placed: {rec["focal_one_mark_bids_placed"]} (by condition {rec["placed_by_condition"]})',
        f'- Won the auction: {rec["won_auction"]}; outbid: {rec["outbid"]}',
        f'- Won and declared trump (qualifying contracts): {rec["won_and_declared_trump"]}',
        f'- Reconstruction mismatches (excluded): {summary["reconstruction_mismatches"] or "none"}',
        f'- Rebuilt HHH policy reproduces the pilot\'s recorded HHH plays in these deals: '
        f'{summary["hhh_policy_check"]["reproduced"]}/{summary["hhh_policy_check"]["recorded_hhh_plays"]}', '',
        f'## Paired outcomes ({summary["paired_contracts"]} contracts, bidder\'s side)', '',
        '| Both made | Pi lost / HHH made | Pi made / HHH lost | Both lost |', '| --- | --- | --- | --- |',
        f'| {counts["both made"]} | {counts["Pi lost / HHH made"]} | {counts["Pi made / HHH lost"]} | '
        f'{counts["both lost"]} |', '',
        f'Rescue rate (HHH made / Pi originally lost): {counts["Pi lost / HHH made"]}/{summary["originally_lost"]}'
        + (f' = {rate:.3f}' if rate is not None else ''),
        f'Distinct deals: {summary["distinct_deals"]} (matched seeds can repeat a deal across A/B/C).',
        f'By condition: {summary["by_condition"]}', '',
        '## Contracts', '',
        '| Cond. | Seed | Deal | Bid | Trump | Pi points | HHH points | Outcome | First divergent trick |',
        '| --- | --- | --- | --- | --- | --- | --- | --- | --- |']
    for r in summary['rows']:
        lines.append(f'| {r["condition"]} | {r["match_seed"]} | {r["deal_id"]} | {r.get("bid")} | {r.get("trump")} | '
                     f'{r.get("original_bidder_points")} | {r.get("hhh_bidder_points")} | {r.get("category")} | '
                     f'{r.get("first_divergent_trick")} |')
    lines += ['', 'Points are the bidding team\'s trick points (42 needed). Early termination: none; the engine '
              'plays all seven tricks in both replays.', '', '## Assumptions', '']
    lines += [f'- {a}' for a in summary['assumptions']]
    return '\n'.join(lines) + '\n'


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('--output', type=Path, help='default: <run_dir>-hhh-play-audit next to the run')
    options = parser.parse_args(argv)
    run_dir = options.run_dir.resolve()
    out = options.output or run_dir.with_name(run_dir.name + '-hhh-play-audit')
    summary = run_audit(run_dir)
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'contracts.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(summary['rows'])
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    text = markdown(summary)
    (out / 'summary.md').write_text(text, encoding='utf-8')
    print(text)
    print(f'Wrote {out}/contracts.csv, summary.json, summary.md')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
