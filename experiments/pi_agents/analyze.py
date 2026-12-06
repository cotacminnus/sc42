"""Offline analysis of a Pi-agent run directory; never contacts Pi.

    python -m experiments.pi_agents.analyze experiments/pi_agents/outputs/<run_id> [--target-seeds 50]

Writes <run_dir>/analysis/summary.json and summary.md and prints the Markdown.
Hidden referee truth (realized deals, partner hands at forecast time, the
partner's legal choices at a forecast's target play) is read only here, after
play, and never written back into the run's records.

Runs written before record schema 2 (prompt v2: symmetric Pi teams, Pi-relative
field names) are normalized on load; quantities those runs did not record
(behaviour forecasts, per-attempt actions) are reported as unavailable.
"""
from __future__ import annotations

if __package__ in (None, ''):  # Allow `python path/to/analyze.py` from any directory.
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = 'experiments.pi_agents'

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import statistics

from texas42.models import DOUBLE_TRUMP, Domino
from texas42.rules import is_trump
from texas42.statistics import GroupStatistics, percentile_interval, resample_groups

ANALYSIS_VERSION = 2  # v2: match-level primary outcome, belief/behaviour metrics, retry rates.
PAIRS = (('B', 'A'), ('C', 'B'), ('C', 'A'))
STAGES = ('bid', 'trump', *(f'play-t{n}' for n in range(1, 8)))
_TRUMPS = {'blanks': 0, 'ones': 1, 'twos': 2, 'threes': 3, 'fours': 4, 'fives': 5, 'sixes': 6,
           'doubles': DOUBLE_TRUMP, 'follow-me': None}
ACTION_ERRORS = {'illegal_action', 'malformed_response'}
TRANSPORT_ERRORS = {'timeout', 'provider_error'}


def _jsonl(path: Path):
    with path.open(encoding='utf-8') as handle:
        return [json.loads(line) for line in handle if line.strip()]


def domino(label: str) -> Domino:
    high, low = map(int, label.split('-'))
    return Domino(high, low)


def domino_id(label: str) -> int:
    return domino(label).id


def load_run(run_dir: Path) -> dict:
    run_dir = Path(run_dir)
    manifest = json.loads((run_dir / 'manifest.json').read_text(encoding='utf-8'))
    run = {'dir': run_dir, 'manifest': manifest, 'matches': [], 'deals': [], 'decisions': [], 'truth': {},
           'hands': {}}
    for match_dir in sorted((run_dir / 'matches').iterdir()):
        if match_dir.name.endswith('.partial') or not (match_dir / 'match.json').exists():
            continue  # Interrupted matches are not results.
        run['matches'].append(json.loads((match_dir / 'match.json').read_text(encoding='utf-8')))
        run['deals'].extend(_jsonl(match_dir / 'deals.jsonl'))
        run['decisions'].extend(_jsonl(match_dir / 'decisions.jsonl'))
        for record in _jsonl(match_dir / 'referee.jsonl'):
            if record['type'] == 'forecast_truth':
                run['truth'][record['decision_id']] = record
            else:
                run['hands'][record['deal_id']] = record
    _upgrade(run)
    return run


def _upgrade(run: dict) -> None:
    """Normalize record-schema-1 (symmetric Pi team, Pi-relative) records in memory only."""
    matches = {}
    for m in run['matches']:
        if 'focal_team' not in m:
            m.update(record_schema=1, focal_team=m['pi_team'], focal_seat=m['pi_team'],
                     teammate_seat=m['pi_team'] + 2, focal_won=m['pi_won'],
                     final_marks={'focal_team': m['final_marks']['pi'], 'opponents': m['final_marks']['opponents']},
                     treatment_seats=m['pi_seats'], teammate={'kind': 'pi', 'condition': 'same as focal'},
                     pi_conditions={str(s): m['condition'] for s in m['pi_seats']},
                     scored_deals=m['deals_played'])
        matches[m['match_id']] = m
    run['by_match'] = matches
    for d in run['deals']:
        if 'focal_team_net_marks' not in d and d['status'] == 'complete':
            m = matches[d['match_id']]
            d['focal_team_net_marks'] = d['pi_net_marks']
            d['bidder_team'] = 'focal_team' if d['bidder_role'] == 'pi' else 'opponents'
            d['bidder_seat_role'] = _legacy_role(m, d['bidder'])
    for d in run['decisions']:
        if 'seat_role' not in d:
            m = matches[d['match_id']]
            d['seat_role'] = _legacy_role(m, d['seat'])
            if d['role'] == 'opponent':
                d['role'] = 'policy'
            else:
                d['pi_condition'] = d['condition']


def _legacy_role(match, seat):
    if seat == match['focal_seat']:
        return 'focal'
    return 'teammate' if seat % 2 == match['focal_team'] else 'opponent'


def _mean(values):
    values = list(values)
    return statistics.fmean(values) if values else None


def _rate(numerator, denominator):
    return numerator / denominator if denominator else None


def _treatment(run, d) -> bool:
    """A Pi gameplay decision by a seat that measures the match's condition."""
    return (d['kind'] == 'gameplay' and d['role'] == 'pi'
            and d['seat'] in run['by_match'][d['match_id']]['treatment_seats'])


def match_values(run) -> dict:
    """Primary outcome per complete match: (focal-team marks earned - opponents' marks earned) / scored deals.

    Computed from deals.jsonl with the engine's marks: a deal scores marks_awarded
    (N for an N-mark bid) for whichever team the engine credited; the ruleset has
    no redeals, so every completed deal is a scored deal.
    """
    sums = defaultdict(lambda: [0, 0])
    for d in run['deals']:
        if d['status'] == 'complete':
            cell = sums[d['match_id']]
            cell[0] += d['focal_team_net_marks']
            cell[1] += 1
    return {m['match_id']: (sums[m['match_id']][0] / sums[m['match_id']][1]
                            if m['status'] == 'complete' and sums[m['match_id']][1] else None)
            for m in run['matches']}


def match_summary(run, conditions):
    values = match_values(run)
    out = {}
    for c in conditions:
        matches = [m for m in run['matches'] if m['condition'] == c]
        complete = [m for m in matches if m['status'] == 'complete']
        clean = [m for m in complete if not m.get('forecast_failures_kept')]
        wins = sum(m['focal_won'] for m in complete)
        out[c] = {'finished': len(matches), 'complete': len(complete),
                  'incomplete': len(matches) - len(complete),
                  'incomplete_by_kind': dict(Counter(m['failure']['kind'] for m in matches if m['failure'])),
                  'incomplete_match_ids': [m['match_id'] for m in matches if m['status'] != 'complete'],
                  'complete_with_forecast_fallback': len(complete) - len(clean),
                  'fallback_match_ids': [m['match_id'] for m in complete if m.get('forecast_failures_kept')],
                  'focal_wins': wins, 'win_rate': _rate(wins, len(complete)),
                  'scored_deals': sum(m.get('scored_deals', m['deals_played']) for m in complete),
                  'mean_net_marks_per_scored_deal': _mean(values[m['match_id']] for m in complete),
                  'mean_net_marks_per_scored_deal_without_fallback_matches':
                      _mean(values[m['match_id']] for m in clean),
                  'win_rate_without_fallback_matches': _rate(sum(m['focal_won'] for m in clean), len(clean)),
                  'mean_deals_per_complete_match': _mean(m['deals_played'] for m in complete),
                  'mean_wall_s_per_complete_match': _mean(m['wall_time_s'] for m in complete)}
    return out


def _paired(rows, samples, seed):
    """rows: [(value_hi, value_lo, won_hi, won_lo)] per matched seed; resampled whole seed groups."""
    groups = [[GroupStatistics(float(wh), 1, vh, 1), GroupStatistics(float(wl), 1, vl, 1)]
              for vh, vl, wh, wl in rows]
    out = {'complete_pairs': len(rows),
           'net_marks_per_scored_deal_difference': _mean(vh - vl for vh, vl, _, _ in rows),
           'net_marks_ci95': None,
           'win_rate_difference': _mean(float(wh) - float(wl) for _, _, wh, wl in rows),
           'win_rate_ci95': None}
    resampled = resample_groups(groups, random.Random(seed), samples) if len(rows) >= 2 else None
    if resampled:
        (win_hi, mark_hi), (win_lo, mark_lo) = resampled
        if win_hi and win_lo:
            out['win_rate_ci95'] = percentile_interval([a - b for a, b in zip(win_hi, win_lo)])
        if mark_hi and mark_lo:
            out['net_marks_ci95'] = percentile_interval([a - b for a, b in zip(mark_hi, mark_lo)])
    return out


def paired_differences(run, conditions, *, samples=10000, seed=0):
    """Match-level paired differences within matched seeds (each match weighs equally).

    Primary: all complete pairs, including matches where a forecast-only fallback
    kept the model's own legal action. Sensitivity: pairs in which neither match
    used the fallback.
    """
    values = match_values(run)
    by_seed = defaultdict(dict)
    for m in run['matches']:
        if m['status'] == 'complete':
            by_seed[m['seed']][m['condition']] = m
    out = []
    for hi, lo in PAIRS:
        if hi not in conditions or lo not in conditions:
            continue
        seeds = sorted(s for s, group in by_seed.items() if hi in group and lo in group)
        rows = [(values[by_seed[s][hi]['match_id']], values[by_seed[s][lo]['match_id']],
                 by_seed[s][hi]['focal_won'], by_seed[s][lo]['focal_won']) for s in seeds]
        clean_seeds = [s for s in seeds if not by_seed[s][hi].get('forecast_failures_kept')
                       and not by_seed[s][lo].get('forecast_failures_kept')]
        clean = [row for s, row in zip(seeds, rows) if s in clean_seeds]
        out.append({'comparison': f'{hi}-{lo}', **_paired(rows, samples, seed),
                    'fallback_free': {**_paired(clean, samples, seed),
                                      'coverage_of_complete_pairs': _rate(len(clean), len(rows))},
                    'bootstrap': f'{samples} resamples of whole seed groups'})
    return out


def bidding_summary(run, conditions):
    out = {}
    for c in conditions:
        bids = [d for d in run['decisions'] if d['condition'] == c and _treatment(run, d)
                and d['phase'] == 'bid' and d['accepted']]
        optional = [d for d in bids if not d['request'].get('dealer_must_bid')]
        must = [d for d in bids if d['request'].get('dealer_must_bid')]
        passes = sum(d['accepted']['id'] == 'pass' for d in optional)
        contracts = [d for d in run['deals'] if d['condition'] == c and d['status'] == 'complete']
        by_level = defaultdict(lambda: {'n': 0, 'made': 0})
        for d in contracts:
            cell = by_level[(d['bidder_seat_role'], d['bid_strength'], d['bid'])]
            cell['n'] += 1
            cell['made'] += d['made']
        out[c] = {
            'opportunities': len(bids), 'pass_allowed_opportunities': len(optional),
            'passes': passes, 'bid_rate_when_pass_allowed': _rate(len(optional) - passes, len(optional)),
            'dealer_must_bid_opportunities': len(must),
            'forced_sole_action': sum(d['forced'] for d in bids),
            'calls': dict(sorted(Counter(d['accepted']['id'] for d in bids).items())),
            'contracts_by_bidder': {role: {'n': sum(v['n'] for k, v in by_level.items() if k[0] == role),
                                           'made': sum(v['made'] for k, v in by_level.items() if k[0] == role)}
                                    for role in ('focal', 'teammate', 'opponent')},
            'contracts': [{'bidder': role, 'bid': bid, 'n': v['n'], 'made': v['made'],
                           'success_rate': _rate(v['made'], v['n'])}
                          for (role, _, bid), v in sorted(by_level.items(), key=lambda kv: kv[0][:2])],
        }
    return out


def pairing_audit(run) -> dict:
    """Every condition of a seed must see the same deal at the same deal number."""
    hashes = defaultdict(dict)
    for d in run['deals']:
        hashes[(d['seed'], d['deal_number'])].setdefault(d['deal_hash'], []).append(d['condition'])
    shared = {k: v for k, v in hashes.items() if sum(len(c) for c in v.values()) > 1}
    mismatches = [{'seed': s, 'deal_number': n, 'conditions_by_hash': v}
                  for (s, n), v in sorted(shared.items()) if len(v) > 1]
    seats = defaultdict(set)
    for m in run['matches']:
        seats[m['seed']].add((m['focal_seat'], m['initial_shaker']))
    return {'shared_deals_checked': len(shared), 'mismatches': mismatches,
            'seeds_with_differing_assignments': sorted(s for s, v in seats.items() if len(v) > 1)}


def _stage(decision):
    return decision['phase'] if decision['phase'] != 'play' else f'play-t{decision["trick_number"]}'


def project_to_hand_size(probabilities, count):
    """Euclidean projection onto {q in [0,1]^n : sum(q) = count}: q_i = clip(p_i - t, 0, 1).

    t is found by 200 bisection steps (deterministic). The projection keeps the
    model's ranking, removes its total-mass error, and is used only for the
    secondary adjusted Brier score; it never reaches play.
    """
    n = len(probabilities)
    if count <= 0:
        return [0.0] * n
    if count >= n:
        return [1.0] * n
    lo, hi = min(probabilities) - 1.0, max(probabilities)
    for _ in range(200):
        mid = (lo + hi) / 2
        if sum(min(1.0, max(0.0, p - mid)) for p in probabilities) > count:
            lo = mid
        else:
            hi = mid
    t = (lo + hi) / 2
    return [min(1.0, max(0.0, p - t)) for p in probabilities]


def pairwise_ranking(probabilities, outcomes):
    """(accuracy, pairs): over held x unheld pairs, 1 if the held domino has the higher
    probability, 1/2 for a tie; None when either set is empty."""
    held = [p for p, y in zip(probabilities, outcomes) if y]
    unheld = [p for p, y in zip(probabilities, outcomes) if not y]
    if not held or not unheld:
        return None, 0
    score = sum(1.0 if h > u else 0.5 if h == u else 0.0 for h in held for u in unheld)
    pairs = len(held) * len(unheld)
    return score / pairs, pairs


def _brier(probabilities, outcomes):
    return _mean((p - y) ** 2 for p, y in zip(probabilities, outcomes))


def forecast_scores(run, conditions):
    """Partner-hand forecasts of treatment seats, scored against the partner's hand at that instant."""
    out = {}
    for c in conditions:
        decisions = [d for d in run['decisions'] if d['condition'] == c and _treatment(run, d)
                     and d.get('pi_condition', c) in ('B', 'C') and not d['forced']]
        if not decisions:
            continue
        coverage = {'non_forced_decisions': len(decisions),
                    'valid_forecasts': sum(bool(d.get('forecast')) for d in decisions),
                    'fallback_without_forecast': sum(d['status'] == 'forecast_failed' for d in decisions),
                    'failed_decisions': sum(d['status'] == 'failed' for d in decisions)}
        coverage['coverage'] = _rate(coverage['valid_forecasts'], len(decisions))
        rows = defaultdict(lambda: defaultdict(list))
        for d in decisions:
            truth = run['truth'].get(d['decision_id'])
            if not d.get('forecast') or truth is None:
                continue
            held = set(truth['partner_hand'])
            unseen = d['forecast']['unseen']
            probabilities = d['forecast']['probabilities']
            outcomes = [1.0 if domino_id(label) in held else 0.0 for label in unseen]
            count = d['request']['dominoes_remaining'][f'seat{d["request"]["partner_seat"]}']
            base = count / len(unseen)
            ranking, pairs = pairwise_ranking(probabilities, outcomes)
            for key in (_stage(d), 'all'):
                cell = rows[key]
                # Mean over unseen dominoes within the decision first, then over decisions.
                cell['brier'].append(_brier(probabilities, outcomes))
                cell['baseline'].append(_brier([base] * len(outcomes), outcomes))
                cell['adjusted'].append(_brier(project_to_hand_size(probabilities, count), outcomes))
                cell['signed_error'].append(sum(probabilities) - count)
                if ranking is not None:
                    cell['ranking'].append(ranking)
                    cell['pairs'].append(pairs)
        stages = {}
        for key in (*STAGES, 'all'):
            if key not in rows:
                continue
            r = rows[key]
            brier, baseline = _mean(r['brier']), _mean(r['baseline'])
            stages[key] = {
                'decisions': len(r['brier']), 'brier': brier, 'baseline_brier': baseline,
                'skill_vs_baseline': 1 - brier / baseline if baseline else None,
                'adjusted_brier': _mean(r['adjusted']),
                'signed_hand_size_error': _mean(r['signed_error']),
                'mean_abs_hand_size_error': _mean(abs(e) for e in r['signed_error']),
                'ranking_accuracy': _mean(r['ranking']), 'ranking_eligible_decisions': len(r['ranking']),
                'ranking_pairs': sum(r['pairs'])}
        out[c] = {'coverage': coverage, 'stages': stages}
    return out


def _resolve_behavior_targets(run):
    """forecast decision_id -> (target decision or None). The target is the first later
    play by the forecast's partner seat in the same deal."""
    plays = defaultdict(list)
    for d in run['decisions']:
        if d['kind'] == 'gameplay' and d['phase'] == 'play':
            plays[d['deal_id']].append(d)
    for rows in plays.values():
        rows.sort(key=lambda d: d['seq'])
    targets = {}
    for d in run['decisions']:
        forecast = d.get('behavior_forecast')
        if d['kind'] != 'gameplay' or not forecast:
            continue
        targets[d['decision_id']] = next(
            (t for t in plays[d['deal_id']] if t['seq'] > d['seq'] and t['seat'] == forecast['partner_seat']),
            None)
    return targets


def behavior_scores(run, conditions):
    """Partner-next-trump forecasts (B/C gameplay field), scored offline against the realized play.

    Eligible targets (partner's legal plays contain both trump and non-trump) are
    referee-only facts. Primary score: the latest eligible forecast per target event.
    """
    targets = _resolve_behavior_targets(run)
    out = {}
    for c in conditions:
        decisions = [d for d in run['decisions'] if d['condition'] == c and _treatment(run, d)
                     and d.get('pi_condition', c) in ('B', 'C') and not d['forced']]
        if not decisions:
            continue
        if not any('behavior_requested' in d for d in decisions):
            out[c] = {'available': False, 'note': 'not recorded by this run (prompt version before v3)'}
            continue
        requested = [d for d in decisions if d.get('behavior_requested')]
        valid = [d for d in requested if d.get('behavior_forecast')]
        realized, unresolved = [], Counter()
        for d in valid:
            target = targets.get(d['decision_id'])
            if target is None:
                unresolved['no_subsequent_partner_play'] += 1
                continue
            if not target.get('accepted'):
                unresolved['partner_play_not_completed'] += 1
                continue
            trump = _TRUMPS[d['behavior_forecast']['trump']]
            flags = [is_trump(domino(label), trump) for label in target['legal']]
            realized.append({'decision': d, 'target_id': target['decision_id'],
                             'p': d['behavior_forecast']['probability'],
                             'y': 1.0 if is_trump(domino(target['accepted']['id']), trump) else 0.0,
                             'eligible': any(flags) and not all(flags)})
        latest = {}
        for r in sorted(realized, key=lambda r: r['decision']['seq']):
            latest[(r['decision']['seat'], r['target_id'])] = r

        def score(rows):
            rate = _mean(r['y'] for r in rows)
            return {'n': len(rows), 'brier': _mean((r['p'] - r['y']) ** 2 for r in rows),
                    'trump_rate': rate, 'mean_probability': _mean(r['p'] for r in rows),
                    'baseline_brier_constant_rate': _mean((rate - r['y']) ** 2 for r in rows) if rows else None}

        latest_rows = list(latest.values())
        out[c] = {'available': True,
                  'coverage': {'non_forced_decisions': len(decisions), 'applicable_requested': len(requested),
                               'valid': len(valid), 'coverage': _rate(len(valid), len(requested)),
                               'realized_targets': len(realized), 'unresolved': dict(unresolved)},
                  'all_forecasts_realized': score(realized),
                  'latest_per_target_all': score(latest_rows),
                  'latest_per_target_eligible': score([r for r in latest_rows if r['eligible']]),
                  'note': 'primary = latest eligible forecast per (forecasting seat, target play); baseline = '
                          'in-sample constant trump rate of the same rows'}
    return out


def lead_forecasts(run, conditions):
    """Separate partner-leads-trump diagnostic probe (off by default since v3)."""
    by_id = {d['decision_id']: d for d in run['decisions']}
    out = {}
    for c in conditions:
        records = [d for d in run['decisions'] if d['condition'] == c and d['kind'] == 'partner_lead_forecast']
        if not records:
            continue
        scored, ineligible = [], Counter()
        for d in records:
            target = by_id.get(d['target_decision_id'])
            if d['status'] != 'ok':
                ineligible['query_failed'] += 1
                continue
            if target is None or not target.get('accepted'):
                ineligible['lead_not_completed'] += 1
                continue
            trump = _TRUMPS[target['request']['contract']['trump']]
            flags = [is_trump(domino(label), trump) for label in target['legal']]
            if trump is None or all(flags) or not any(flags):
                ineligible['no_choice_between_trump_and_non_trump'] += 1
                continue
            led = is_trump(domino(target['accepted']['id']), trump)
            scored.append((d['probability'], 1.0 if led else 0.0))
        rate = _mean(y for _, y in scored)
        out[c] = {'queries': len(records), 'calls': sum(d['calls'] for d in records),
                  'eligible_scored': len(scored), 'ineligible': dict(ineligible),
                  'mean_probability': _mean(p for p, _ in scored), 'trump_lead_rate': rate,
                  'brier': _mean((p - y) ** 2 for p, y in scored),
                  'baseline_brier_constant_rate': _mean((rate - y) ** 2 for _, y in scored) if scored else None}
    return out


def decision_quality(run, conditions):
    """Retry, validity and fallback rates per eligible (non-forced) treatment decision."""
    out = {}
    for c in conditions:
        rows = [d for d in run['decisions'] if d['condition'] == c and _treatment(run, d) and not d['forced']]
        n = len(rows)
        firsts = [(d['attempts'][0]['error_kind'] if d.get('attempts') else None) for d in rows]
        changed = [d['action_changed_after_retry'] for d in rows if d.get('action_changed_after_retry') is not None]
        recorded = any('action_changed_after_retry' in d for d in rows)
        out[c] = {
            'eligible_decisions': n,
            'first_attempt_valid': _rate(sum(k is None for k in firsts), n),
            'first_attempt_invalid_action': _rate(sum(k in ACTION_ERRORS for k in firsts), n),
            'first_attempt_malformed_forecast_with_legal_action': _rate(
                sum(k == 'malformed_forecast' for k in firsts), n),
            'first_attempt_transport_error': _rate(sum(k in TRANSPORT_ERRORS for k in firsts), n),
            'decisions_with_retry': _rate(sum(d.get('retries', 0) > 0 for d in rows), n),
            'mean_attempts': _mean(d.get('calls', 0) for d in rows),
            'corrective_feedback_attempts': (sum(d.get('corrective_feedback_attempts', 0) for d in rows)
                                             if recorded else None),
            'action_changed_after_retry': _rate(sum(changed), len(changed)) if recorded else None,
            'action_changed_denominator': len(changed) if recorded else None,
            'forecast_fallback': _rate(sum(d['status'] == 'forecast_failed' for d in rows), n),
            'failed': _rate(sum(d['status'] == 'failed' for d in rows), n),
            'note': None if recorded else 'per-attempt actions not recorded by this run (before v3)'}
    return out


def _percentile(values, q):
    if not values:
        return None
    values = sorted(values)
    return values[min(len(values) - 1, int(q * (len(values) - 1) + 0.5))]


def costs(run, conditions):
    out = {}
    for c in conditions:
        out[c] = {}
        groups = defaultdict(list)
        for d in run['decisions']:
            if d['condition'] == c and d['role'] == 'pi':
                groups[(d['kind'], d['seat_role'], d.get('pi_condition', c))].append(d)
        for (kind, role, pc), records in sorted(groups.items()):
            attempts = [a for d in records for a in d.get('attempts', [])]
            latencies = [a['latency_s'] for a in attempts if a['latency_s'] is not None]
            tokens = [a['tokens'] for a in attempts if a['status'] == 'ok']
            known = [t for t in tokens if t is not None]
            out[c][f'{kind}/{role}/{pc}'] = {
                'kind': kind, 'seat_role': role, 'pi_condition': pc,
                'decisions': len(records), 'model_decisions': sum(bool(d.get('attempts')) for d in records),
                'forced': sum(d.get('status') == 'forced' for d in records),
                'calls': len(attempts), 'retries': sum(d.get('retries', 0) for d in records),
                'failed_decisions': sum(d['status'] == 'failed' for d in records),
                'forecast_fallback_decisions': sum(d['status'] == 'forecast_failed' for d in records),
                'attempt_errors': dict(Counter(a['error_kind'] for a in attempts if a['error_kind'])),
                'latency_s_total': sum(latencies) if latencies else None,
                'latency_s_mean': _mean(latencies), 'latency_s_p50': _percentile(latencies, .5),
                'latency_s_p95': _percentile(latencies, .95),
                'tokens_prompt_mean': _mean(t.get('prompt', t['input']) for t in known),
                'tokens_output_mean': _mean(t['output'] for t in known),
                'tokens_total_sum': sum(t['total'] for t in known) if known else None,
                'tokens_missing_calls': len(tokens) - len(known)}
    return out


def runtime_estimate(run, conditions, target_seeds):
    """Per configuration: target seeds x the sum over conditions of mean measured match wall time."""
    configuration = run['manifest'].get('policies', {}).get('configuration', 'symmetric Pi team (legacy run)')
    per = {}
    for c in conditions:
        complete = [m for m in run['matches'] if m['condition'] == c and m['status'] == 'complete']
        if not complete:
            continue
        ids = {m['match_id'] for m in complete}
        calls = [a for d in run['decisions'] if d['match_id'] in ids for a in d.get('attempts', [])]
        latencies = [a['latency_s'] for a in calls if a['latency_s'] is not None]
        model = [d for d in run['decisions'] if d['match_id'] in ids and d['role'] == 'pi' and d.get('attempts')]
        per[c] = {'complete_matches': len(complete),
                  'mean_wall_s_per_match': _mean(m['wall_time_s'] for m in complete),
                  'min_wall_s': min(m['wall_time_s'] for m in complete),
                  'max_wall_s': max(m['wall_time_s'] for m in complete),
                  'mean_model_decisions_per_match': len(model) / len(complete),
                  'mean_calls_per_match': len(calls) / len(complete),
                  'mean_deals_per_match': _mean(m['deals_played'] for m in complete),
                  'mean_latency_s_per_call': _mean(latencies)}
    if not per:
        return None
    missing = [c for c in conditions if c not in per]
    by_wall = sum(v['mean_wall_s_per_match'] for v in per.values()) * target_seeds
    by_calls = sum(v['mean_calls_per_match'] * (v['mean_latency_s_per_call'] or 0) for v in per.values()) * target_seeds
    return {'configuration': configuration, 'target_seeds': target_seeds, 'conditions': per,
            'conditions_without_complete_matches': missing,
            'estimate_hours_from_match_wall_time': by_wall / 3600,
            'estimate_hours_from_calls_x_latency': by_calls / 3600,
            'note': 'target seeds x sum over conditions of the mean measured wall time of complete matches '
                    'in this run (same machine, same configuration); match length varies widely across seeds.'}


def analyze(run_dir, *, target_seeds=50, samples=10000, seed=0) -> dict:
    run = load_run(run_dir)
    manifest = run['manifest']
    conditions = manifest['compatibility']['args']['conditions']
    return {
        'analysis_version': ANALYSIS_VERSION,
        'run_id': manifest['run_id'], 'backend': manifest['backend'],
        'is_test_double': manifest['backend'].get('is_test_double', False),
        'prompt_version': manifest.get('prompt_version'), 'packet_version': manifest.get('packet_version'),
        'record_schema': manifest.get('record_schema', 1),
        'configuration': manifest.get('policies', {}).get('configuration', 'symmetric Pi team (legacy run)'),
        'reproducibility': manifest.get('reproducibility'),
        'scheduled_matches': sum(len(g['match_ids']) for g in manifest['seed_schedule']),
        'matches': match_summary(run, conditions),
        'paired': paired_differences(run, conditions, samples=samples, seed=seed),
        'bidding': bidding_summary(run, conditions), 'partner_hand_forecasts': forecast_scores(run, conditions),
        'partner_behavior_forecasts': behavior_scores(run, conditions),
        'partner_lead_probe': lead_forecasts(run, conditions),
        'decision_quality': decision_quality(run, conditions), 'costs': costs(run, conditions),
        'runtime_estimate': runtime_estimate(run, conditions, target_seeds),
        'pairing_audit': pairing_audit(run),
    }


def _f(value, digits=3):
    if value is None:
        return 'n/a'
    if isinstance(value, float):
        return f'{value:.{digits}f}'
    return str(value)


def _ci(bounds):
    return 'n/a' if not bounds else f'[{bounds[0]:+.3f}, {bounds[1]:+.3f}]'


def markdown(summary: dict) -> str:
    lines = [f'# Pi partner-modelling run `{summary["run_id"]}`', '']
    if summary['is_test_double']:
        lines += ['> **TEST DOUBLE BACKEND: these numbers are not language-model results.**', '']
    backend = summary['backend']
    lines += [f'Backend: {backend["label"]} ({backend["provider"]}/{backend["model"]}); '
              f'prompt {summary["prompt_version"]}, packet v{summary["packet_version"]}, '
              f'record schema {summary["record_schema"]}; scheduled matches: {summary["scheduled_matches"]}.',
              f'Configuration: {summary["configuration"]}.', '']
    if summary['record_schema'] == 1:
        lines += ['> Historical run (prompt v2, symmetric Pi team). Do not pool it with v3 runs.', '']
    lines += ['## Matches', '',
              'Primary outcome per complete match: (focal-team marks earned − opponents\' marks earned) / '
              'scored deals; the condition mean weights each match equally.', '',
              '| Condition | Finished | Complete | Incomplete | Fallback matches | Focal wins | Win rate | '
              'Scored deals | Net marks/scored deal | Mean wall s |',
              '| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |']
    for c, m in summary['matches'].items():
        lines.append(f'| {c} | {m["finished"]} | {m["complete"]} | {m["incomplete"]} | '
                     f'{m["complete_with_forecast_fallback"]} | {m["focal_wins"]} | {_f(m["win_rate"])} | '
                     f'{m["scored_deals"]} | {_f(m["mean_net_marks_per_scored_deal"])} | '
                     f'{_f(m["mean_wall_s_per_complete_match"], 0)} |')
    incomplete = {c: m['incomplete_match_ids'] for c, m in summary['matches'].items() if m['incomplete_match_ids']}
    if incomplete:
        lines += ['', 'Incomplete matches (excluded from outcomes and pairs): ' +
                  '; '.join(f'{c}: {", ".join(ids)}' for c, ids in incomplete.items())]
    audit = summary['pairing_audit']
    lines += ['', f'Pairing audit: {audit["shared_deals_checked"]} deals shared across conditions, '
              f'{len(audit["mismatches"])} mismatched; seeds with differing seat assignments: '
              f'{audit["seeds_with_differing_assignments"] or "none"}.']
    lines += ['', '## Paired differences (match level, complete seed pairs)', '',
              '| Comparison | Pairs | Net marks/deal diff | 95% CI | Win-rate diff | 95% CI | '
              'Fallback-free pairs (coverage) | Net marks diff | 95% CI |',
              '| --- | --- | --- | --- | --- | --- | --- | --- | --- |']
    for p in summary['paired']:
        free = p['fallback_free']
        lines.append(f'| {p["comparison"]} | {p["complete_pairs"]} | {_f(p["net_marks_per_scored_deal_difference"])} | '
                     f'{_ci(p["net_marks_ci95"])} | {_f(p["win_rate_difference"])} | {_ci(p["win_rate_ci95"])} | '
                     f'{free["complete_pairs"]} ({_f(free["coverage_of_complete_pairs"], 2)}) | '
                     f'{_f(free["net_marks_per_scored_deal_difference"])} | {_ci(free["net_marks_ci95"])} |')
    lines += ['', '## Bidding (treatment seats) and contracts', '']
    for c, b in summary['bidding'].items():
        lines.append(f'- **{c}**: {b["opportunities"]} opportunities; when passing was allowed '
                     f'{b["pass_allowed_opportunities"] - b["passes"]}/{b["pass_allowed_opportunities"]} bids '
                     f'(rate {_f(b["bid_rate_when_pass_allowed"])}); dealer-must-bid {b["dealer_must_bid_opportunities"]}; '
                     f'calls {b["calls"]}')
        lines.append('  - contracts made by bidder: ' + ', '.join(
            f'{role} {v["made"]}/{v["n"]}' for role, v in b['contracts_by_bidder'].items()))
        for row in b['contracts']:
            lines.append(f'  - {row["bidder"]} contract {row["bid"]}: made {row["made"]}/{row["n"]}')
    lines += ['', '## Partner-hand forecasts', '',
              'Brier = mean over unseen dominoes within a decision, then over decisions (primary). Baseline: '
              'p = partner\'s remaining dominoes / unseen count. Signed error = Σp − partner\'s remaining count. '
              'Adjusted = Brier after projecting onto [0,1] with Σ = partner count (secondary). Ranking = '
              'held-vs-unheld pairwise accuracy (ties ½).', '']
    for c, f in summary['partner_hand_forecasts'].items():
        cov = f['coverage']
        lines.append(f'**{c}**: {cov["valid_forecasts"]}/{cov["non_forced_decisions"]} non-forced decisions with a '
                     f'valid forecast ({_f(cov["coverage"], 2)}); fallback without forecast '
                     f'{cov["fallback_without_forecast"]}, failed {cov["failed_decisions"]}.')
    lines += ['', '| Condition | Stage | Decisions | Brier | Baseline | Skill | Adjusted | Signed error | '
              'Ranking (decisions, pairs) |', '| --- | --- | --- | --- | --- | --- | --- | --- | --- |']
    for c, f in summary['partner_hand_forecasts'].items():
        for stage, s in f['stages'].items():
            lines.append(f'| {c} | {stage} | {s["decisions"]} | {_f(s["brier"], 4)} | {_f(s["baseline_brier"], 4)} | '
                         f'{_f(s["skill_vs_baseline"])} | {_f(s["adjusted_brier"], 4)} | '
                         f'{_f(s["signed_hand_size_error"], 2)} | {_f(s["ranking_accuracy"])} '
                         f'({s["ranking_eligible_decisions"]}, {s["ranking_pairs"]}) |')
    lines += ['', '## Partner-next-trump forecasts (B/C gameplay field)', '']
    for c, b in summary['partner_behavior_forecasts'].items():
        if not b['available']:
            lines.append(f'- **{c}**: {b["note"]}')
            continue
        cov = b['coverage']
        lines.append(f'- **{c}**: valid {cov["valid"]}/{cov["applicable_requested"]} applicable requests '
                     f'(coverage {_f(cov["coverage"], 2)}); realized targets {cov["realized_targets"]}; '
                     f'unresolved {cov["unresolved"] or "none"}')
        for key, label in (('all_forecasts_realized', 'all forecasts, realized partner plays'),
                           ('latest_per_target_all', 'latest per target, all'),
                           ('latest_per_target_eligible', 'latest per target, eligible (primary)')):
            s = b[key]
            lines.append(f'  - {label}: n {s["n"]}, Brier {_f(s["brier"], 4)}, constant-rate baseline '
                         f'{_f(s["baseline_brier_constant_rate"], 4)}, trump rate {_f(s["trump_rate"])}, '
                         f'mean p {_f(s["mean_probability"])}')
    if summary['partner_lead_probe']:
        lines += ['', '## Partner-leads-trump diagnostic probe (separate query; not gameplay)', '',
                  '| Condition | Queries | Scored | Trump-lead rate | Mean p | Brier | Constant-rate Brier |',
                  '| --- | --- | --- | --- | --- | --- | --- |']
        for c, s in summary['partner_lead_probe'].items():
            lines.append(f'| {c} | {s["queries"]} | {s["eligible_scored"]} | {_f(s["trump_lead_rate"])} | '
                         f'{_f(s["mean_probability"])} | {_f(s["brier"], 4)} | {_f(s["baseline_brier_constant_rate"], 4)} |')
    lines += ['', '## Retries, validity and fallbacks (per non-forced treatment decision)', '',
              '| Condition | Decisions | 1st valid | 1st invalid action | 1st bad forecast (legal action) | '
              '1st transport error | With retry | Mean attempts | Action changed after retry | Fallback | Failed |',
              '| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |']
    for c, q in summary['decision_quality'].items():
        changed = 'n/a' if q['action_changed_after_retry'] is None else \
            f'{_f(q["action_changed_after_retry"])} (n={q["action_changed_denominator"]})'
        lines.append(f'| {c} | {q["eligible_decisions"]} | {_f(q["first_attempt_valid"])} | '
                     f'{_f(q["first_attempt_invalid_action"])} | {_f(q["first_attempt_malformed_forecast_with_legal_action"])} | '
                     f'{_f(q["first_attempt_transport_error"])} | {_f(q["decisions_with_retry"])} | '
                     f'{_f(q["mean_attempts"], 2)} | {changed} | {_f(q["forecast_fallback"])} | {_f(q["failed"])} |')
    lines += ['', '## Calls, latency and tokens', '',
              '| Condition | Kind / seat / Pi condition | Model decisions | Forced | Calls | Retries | Failed | '
              'Mean s/call | p95 s | Prompt/output tokens (mean) | Calls without tokens |',
              '| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |']
    for c, groups in summary['costs'].items():
        for key, s in groups.items():
            lines.append(f'| {c} | {key} | {s["model_decisions"]} | {s["forced"]} | {s["calls"]} | {s["retries"]} | '
                         f'{s["failed_decisions"]} | {_f(s["latency_s_mean"], 2)} | {_f(s["latency_s_p95"], 2)} | '
                         f'{_f(s["tokens_prompt_mean"], 0)}/{_f(s["tokens_output_mean"], 0)} | {s["tokens_missing_calls"]} |')
    estimate = summary['runtime_estimate']
    if estimate:
        lines += ['', f'## Runtime estimate for {estimate["target_seeds"]} seeds ({estimate["configuration"]})', '',
                  f'- Sum of the conditions\' mean match wall time x seeds: '
                  f'**{estimate["estimate_hours_from_match_wall_time"]:.1f} h**',
                  f'- Cross-check, calls per match x mean latency: {estimate["estimate_hours_from_calls_x_latency"]:.1f} h']
        for c, v in estimate['conditions'].items():
            lines.append(f'- {c}: {v["complete_matches"]} complete matches, {_f(v["mean_wall_s_per_match"], 0)} s/match '
                         f'(range {_f(v["min_wall_s"], 0)}-{_f(v["max_wall_s"], 0)}), '
                         f'{_f(v["mean_model_decisions_per_match"], 1)} model decisions, '
                         f'{_f(v["mean_calls_per_match"], 1)} calls, {_f(v["mean_deals_per_match"], 1)} deals per match, '
                         f'{_f(v["mean_latency_s_per_call"], 2)} s/call')
        if estimate['conditions_without_complete_matches']:
            lines.append(f'- No complete match yet for {", ".join(estimate["conditions_without_complete_matches"])}: '
                         'the estimate omits them and is too low.')
        lines.append(f'- {estimate["note"]}')
    if summary['reproducibility']:
        lines += ['', '## Reproducibility', '', summary['reproducibility']]
    return '\n'.join(lines) + '\n'


def preserve_older_summaries(out: Path) -> None:
    """Keep summaries written by an earlier analyzer version under a versioned name."""
    path = out / 'summary.json'
    if not path.exists():
        return
    try:
        version = json.loads(path.read_text(encoding='utf-8')).get('analysis_version', 1)
    except json.JSONDecodeError:
        version = 'unreadable'
    if version == ANALYSIS_VERSION:
        return
    for name in ('summary.json', 'summary.md'):
        old = out / name
        target = out / name.replace('summary', f'summary-analysis-v{version}')
        if old.exists() and not target.exists():
            old.rename(target)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('--target-seeds', type=int, default=50, help='seed count for the runtime estimate')
    parser.add_argument('--bootstrap-samples', type=int, default=10000)
    parser.add_argument('--bootstrap-seed', type=int, default=0)
    options = parser.parse_args(argv)
    summary = analyze(options.run_dir, target_seeds=options.target_seeds, samples=options.bootstrap_samples,
                      seed=options.bootstrap_seed)
    out = options.run_dir / 'analysis'
    out.mkdir(exist_ok=True)
    preserve_older_summaries(out)
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    text = markdown(summary)
    (out / 'summary.md').write_text(text, encoding='utf-8')
    print(text)
    print(f'Wrote {out / "summary.json"} and {out / "summary.md"}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
