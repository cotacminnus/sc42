"""Run the Pi partner-modelling experiment from a JSON input.

    python -m experiments.pi_agents.run --input pilot_5seed [--dry-run | --resume | --smoke-check]

The existing engine (texas42.episodes.EpisodeState / HandState) decides turn
order, legal bids, trump choices and plays, trick winners, contract results,
marks, deal rotation and match end. Deals for a seed are precomputed with
texas42.arena.generate_schedule, so every condition for that seed sees the same
deal sequence for as long as both last, independent of model replies, retries
and diagnostics. Each match is written to a private staging directory and
renamed into place only when it ends, which makes resume exact.
"""
from __future__ import annotations

if __package__ in (None, ''):  # Allow `python path/to/run.py` from any directory.
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = 'experiments.pi_agents'

import argparse
from collections import Counter
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

from texas42.actions import PLAY_ACTIONS
from texas42.agents.hybrid import VARIANTS, variant_factory
from texas42.arena import generate_schedule
from texas42.episodes import EpisodeState
from texas42.players import PlayView
from texas42.rulesets import RULESET_ID
from texas42.selfplay import observation_from_view

from . import config as cfg
from .backends import TEST_DOUBLE_LABEL, PiBackend, SetupError, TestDoubleBackend
from .packets import (
    PACKET_VERSION, action_label, behavior_forecast_applicable, bid_text, build_packet, legal_actions,
    observation_key, trump_label,
)
from .prompts import PROBABILITY_DECIMALS, PROMPT_VERSION, prompt_fingerprint
from .seats import DecisionFailure, PiSeat, retry_summary

MANIFEST_VERSION = 2
MATCHES = 'matches'
FILES = ('decisions.jsonl', 'deals.jsonl', 'referee.jsonl')
PROVIDER_FAILURES = {'timeout', 'provider_error'}


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def derived_seed(*parts) -> int:
    return int.from_bytes(hashlib.sha256(repr(('pi_agents', *parts)).encode()).digest()[:8], 'big')


def make_backend(exp: cfg.Experiment):
    args = exp.args
    if args['backend'] == 'test-double':
        return TestDoubleBackend()
    return PiBackend(agent_dir=cfg.repository_path(args['pi-agent-dir']), provider=args['provider'],
                     model=args['model'], timeout=args['request-timeout'], executable=args['pi-executable'])


def make_seat(seat: int, condition: str, backend, args: dict) -> PiSeat:
    return PiSeat(seat, condition, backend, max_retries=args['max-retries'], summary_limit=args['summary-max-chars'],
                  forecast_format=args['forecast-format'],
                  keep_action_on_forecast_failure=args['forecast-failure'] == 'keep-action')


def backend_label(backend) -> str:
    return backend.label


class MatchWriter:
    """Stage one match's records; publish them atomically when the match ends."""

    def __init__(self, run_dir: Path, match_id: str):
        self.final = run_dir / MATCHES / match_id
        if self.final.exists():
            raise RuntimeError(f'Refusing to overwrite finished match {match_id}')
        self.staging = run_dir / MATCHES / f'{match_id}.partial'
        if self.staging.exists():
            shutil.rmtree(self.staging)
        self.staging.mkdir(parents=True)
        self._files = {name.split('.')[0]: (self.staging / name).open('w', encoding='utf-8')
                       for name in FILES}

    def write(self, stream: str, record: dict) -> None:
        self._files[stream].write(json.dumps(record, separators=(',', ':')) + '\n')

    def finish(self, match: dict) -> None:
        for handle in self._files.values():
            handle.close()
        (self.staging / 'match.json').write_text(json.dumps(match, indent=2) + '\n', encoding='utf-8')
        self.staging.rename(self.final)

    def abandon(self) -> None:
        for handle in self._files.values():
            handle.close()


def public_deal_result(deal_number: int, dealer: int, result) -> dict:
    return {'deal': deal_number, 'dealer': dealer, 'bidder': result.bidder, 'bid': bid_text(result.bid),
            'trump': trump_label(result.trump), 'team_points': list(result.team_points),
            'scoring_team': result.scoring_team, 'marks_awarded': result.marks_awarded}


def _sum_tokens(attempts):
    tokens = [a['tokens'] for a in attempts]
    if not tokens or any(t is None for t in tokens):
        return None
    return {key: sum(t.get(key, 0) for t in tokens) for key in ('prompt', 'input', 'cached', 'output', 'total')}


def _attempt_summary(attempts) -> dict:
    latencies = [a['latency_s'] for a in attempts if a['latency_s'] is not None]
    return {'calls': len(attempts), 'retries': max(0, len(attempts) - 1),
            'latency_s': round(sum(latencies), 4) if latencies else None,
            'tokens': _sum_tokens(attempts), 'attempts': attempts}


RECORD_SCHEMA = 2  # v2: seat roles, focal-team scoring, retry fields, behaviour forecasts.


def make_teammate_factory(exp: cfg.Experiment):
    """Arena-style factory for a non-Pi teammate (None for a Pi teammate); loads frozen weights once."""
    teammate = exp.teammate
    if teammate.kind == 'variant':
        return variant_factory(teammate.variant)
    if teammate.kind == 'composite':
        try:
            from research.ppo.composition import CompositeAgentFactory
            factory = CompositeAgentFactory(teammate.composite_spec())
            factory.prepare()  # Verifies the checkpoint and that every neural phase was trained.
        except ImportError as exc:
            raise cfg.ConfigError(f'The frozen teammate needs the rl extra '
                                  f'(python -m pip install -e ".[rl]"): {exc}') from None
        except ValueError as exc:
            raise cfg.ConfigError(f'teammate policy: {exc}') from None
        return factory
    return None


def _policy_agents(spec: cfg.MatchSpec, exp: cfg.Experiment, teammate_factory) -> dict:
    """Simulator policies for every non-Pi seat, each with a seed derived from (match seed, role, seat)
    only, so opponents and policy teammates behave identically across conditions."""
    agents, labels = {}, {}
    opponents = [s for s in range(4) if s % 2 != spec.focal_team]
    for seat, variant in zip(opponents, exp.opponent_variants()):
        agents[seat] = variant_factory(variant)(seat, derived_seed(spec.seed, 'opponent', seat))
        labels[seat] = variant
    if spec.teammate.kind != 'pi':
        seat = spec.teammate_seat
        agents[seat] = teammate_factory(seat, derived_seed(spec.seed, 'teammate', seat))
        labels[seat] = spec.teammate.variant or spec.teammate.tag
    for seat, agent in agents.items():
        agent.reset(seat)
    return agents, labels


def _side(team: int, focal_team: int) -> str:
    return 'focal_team' if team == focal_team else 'opponents'


def play_match(spec: cfg.MatchSpec, exp: cfg.Experiment, backend, writer: MatchWriter,
               teammate_factory=None) -> dict:
    args = exp.args
    target = args['target-marks']
    started, clock = now(), time.perf_counter()
    schedule = generate_schedule(2 * target - 1, spec.seed, shaker=spec.initial_shaker)
    state = EpisodeState('match', target, spec.initial_shaker, RULESET_ID)
    # One isolated PiSeat (own condition, own summary) per Pi-controlled seat.
    seats = {s: make_seat(s, c, backend, args) for s, c in spec.pi_conditions.items()}
    agents, policy_labels = _policy_agents(spec, exp, teammate_factory)
    roles = spec.seat_roles(exp.opponent_variants())
    focal_team = spec.focal_team
    common = {'match_id': spec.match_id, 'condition': spec.condition, 'seed': spec.seed}
    behavior_enabled = args['behavior-forecast']
    counts = Counter()
    previous, failure, transition = [], None, None
    deals_played = 0
    for deal_number, deal in enumerate(schedule, start=1):
        deal_clock = time.perf_counter()
        state.deal([[PLAY_ACTIONS[i] for i in hand] for hand in deal.hands])
        hand = state.hand
        deal_id = f'{spec.match_id}/deal{deal_number:02d}'
        writer.write('referee', {'type': 'deal', **common, 'deal_id': deal_id, 'deal_number': deal_number,
                                 'dealer': deal.shaker, 'deal_hash': deal.deal_id,
                                 'hands': [list(h) for h in deal.hands]})
        for seat in seats.values():
            seat.new_deal()  # Condition C summaries never cross a deal boundary.
        seq = 0
        while hand.result is None:
            view = hand.view()
            actor = view.seat
            legal = legal_actions(view)
            seq += 1
            decision_id = f'{deal_id}/{seq:03d}'
            phase = str(hand.phase)
            trick_number = len(view.completed_tricks) + 1 if isinstance(view, PlayView) else None
            base = {'type': 'decision', **common, 'decision_id': decision_id, 'deal_id': deal_id,
                    'deal_number': deal_number, 'seq': seq, 'seat': actor, 'seat_role': roles[str(actor)]['role'],
                    'phase': phase, 'trick_number': trick_number, 'legal': legal}
            if actor not in seats:
                action_id = agents[actor].act(observation_from_view(view, ruleset_id=RULESET_ID))
                if type(action_id) is not int or action_id not in legal.values():
                    raise RuntimeError(f'Simulator policy returned illegal action {action_id!r}')
                writer.write('decisions', {**base, 'kind': 'gameplay', 'role': 'policy',
                                           'policy': policy_labels[actor], 'forced': len(legal) == 1,
                                           'status': 'ok', 'accepted': {'id': action_label(action_id)[0],
                                                                        'action_id': action_id}})
                counts['policy_decisions'] += 1
                transition = state.apply(action_id)
                continue
            pi = seats[actor]
            partner_seat = (actor + 2) % 4
            prober = seats.get(partner_seat)
            if (prober is not None and prober.condition in exp.lead_forecast_conditions
                    and isinstance(view, PlayView) and not view.trick and trick_number < 7):
                # Separate diagnostic probe (off by default): the leader's partner, from its own view.
                pview = replace(view, seat=partner_seat, hand=tuple(hand.hands[partner_seat]), legal_plays=())
                ppacket = build_packet(pview, dealer=hand.shaker, deal_number=deal_number,
                                       previous_deals=previous, include_legal=False)
                try:
                    outcome, status, kind = prober.forecast_partner_lead(ppacket), 'ok', None
                except DecisionFailure as exc:
                    outcome, status, kind = exc.outcome, 'failed', exc.kind
                counts['diagnostic_calls'] += len(outcome.attempts)
                writer.write('decisions', {
                    'type': 'decision', **common, 'kind': 'partner_lead_forecast', 'diagnostic_probe': True,
                    'decision_id': f'{decision_id}-lead', 'deal_id': deal_id, 'deal_number': deal_number,
                    'seq': seq, 'seat': partner_seat, 'seat_role': roles[str(partner_seat)]['role'],
                    'pi_condition': prober.condition, 'target_seat': actor, 'target_decision_id': decision_id,
                    'phase': 'play', 'trick_number': trick_number, 'role': 'pi', 'status': status,
                    'failure_kind': kind, 'request': ppacket, 'observation_key': observation_key(ppacket),
                    'summary_in': prober.summary if prober.condition == 'C' else None,
                    'probability': outcome.result['probability'] if outcome.result else None,
                    **_attempt_summary(outcome.attempts)})
            # The common observation: built once, identical for A, B and C on this snapshot.
            packet = build_packet(view, dealer=hand.shaker, deal_number=deal_number, previous_deals=previous)
            forecasting = pi.condition in ('B', 'C')
            behavior = behavior_enabled and forecasting and behavior_forecast_applicable(view)
            record = {**base, 'kind': 'gameplay', 'role': 'pi', 'pi_condition': pi.condition,
                      'request': packet, 'observation_key': observation_key(packet), 'forced': len(legal) == 1}
            if len(legal) == 1:
                # A sole legal action is applied without a model call.
                (label, action_id), = legal.items()
                summary = pi.summary if pi.condition == 'C' else None
                record.update(status='forced', failure_kind=None, accepted={'id': label, 'action_id': action_id},
                              required_fields=None, unseen=None, forecast=None, behavior_forecast=None,
                              summary_in=summary, summary_out=summary, **_attempt_summary([]),
                              **retry_summary([], None))
                counts['pi_forced'] += 1
            else:
                unseen = packet['unseen_dominoes']
                try:
                    outcome = pi.decide(packet, legal, unseen, behavior=behavior)
                except DecisionFailure as exc:
                    record.update(status='failed', failure_kind=exc.kind, accepted=None, required_fields=None,
                                  behavior_requested=behavior, unseen=unseen if forecasting else None,
                                  forecast=None, behavior_forecast=None,
                                  summary_in=pi.summary if pi.condition == 'C' else None, summary_out=None,
                                  **_attempt_summary(exc.outcome.attempts),
                                  **retry_summary(exc.outcome.attempts, None))
                    counts['pi_calls'] += len(exc.outcome.attempts)
                    writer.write('decisions', record)
                    failure = {'kind': exc.kind, 'decision_id': decision_id, 'seat': actor,
                               'seat_role': roles[str(actor)]['role'],
                               'message': exc.outcome.attempts[-1]['error']}
                    break
                result = outcome.result
                action_id = result['action_id']
                if result['forecast_failed']:
                    counts['pi_forecast_failures'] += 1
                record.update(status='forecast_failed' if result['forecast_failed'] else 'ok',
                              failure_kind='malformed_forecast' if result['forecast_failed'] else None,
                              accepted={'id': result['label'], 'action_id': action_id},
                              required_fields=result['required_fields'], behavior_requested=behavior,
                              extra_keys=result['extra_keys'], fallback_attempt=result.get('fallback_attempt'),
                              unseen=unseen if forecasting else None,
                              forecast=({'unseen': unseen, 'probabilities': result['probabilities'],
                                         'decimals': PROBABILITY_DECIMALS, 'format': args['forecast-format']}
                                        if forecasting and result['probabilities'] is not None else None),
                              behavior_forecast=({'target': 'partner_next_tile_trump', 'partner_seat': partner_seat,
                                                  'trump': packet['contract']['trump'],
                                                  'probability': result['behavior']}
                                                 if result.get('behavior') is not None else None),
                              summary_in=result['summary_in'] if pi.condition == 'C' else None,
                              summary_out=result['summary'] if pi.condition == 'C' else None,
                              **_attempt_summary(outcome.attempts), **retry_summary(outcome.attempts, result))
                counts['pi_decisions'] += 1
                counts['pi_calls'] += len(outcome.attempts)
                if forecasting and result['probabilities'] is not None:
                    writer.write('referee', {'type': 'forecast_truth', **common, 'decision_id': decision_id,
                                             'partner_seat': partner_seat,
                                             'partner_hand': sorted(d.id for d in hand.hands[partner_seat])})
            writer.write('decisions', record)
            transition = state.apply(action_id)
        if failure:
            writer.write('deals', {'type': 'deal', **common, 'deal_id': deal_id, 'deal_number': deal_number,
                                   'dealer': deal.shaker, 'deal_hash': deal.deal_id, 'status': 'incomplete'})
            break
        result = transition.hand_result
        bidding_team = result.bidder % 2
        deals_played += 1
        net = result.marks_awarded if result.scoring_team == focal_team else -result.marks_awarded
        writer.write('deals', {
            'type': 'deal', **common, 'deal_id': deal_id, 'deal_number': deal_number, 'status': 'complete',
            'dealer': deal.shaker, 'deal_hash': deal.deal_id, 'bidder': result.bidder,
            'bidder_seat_role': roles[str(result.bidder)]['role'], 'bidder_team': _side(bidding_team, focal_team),
            'bid': bid_text(result.bid), 'bid_strength': result.bid.strength,
            'points_needed': result.bid.target_points, 'trump': trump_label(result.trump),
            'team_points': list(result.team_points), 'made': result.scoring_team == bidding_team,
            'scoring_team': result.scoring_team, 'marks_awarded': result.marks_awarded,
            'marks_to': _side(result.scoring_team, focal_team), 'focal_team_net_marks': net,
            'marks_after': {'focal_team': state.marks[focal_team], 'opponents': state.marks[1 - focal_team]},
            'wall_time_s': round(time.perf_counter() - deal_clock, 3)})
        previous.append(public_deal_result(deal_number, deal.shaker, result))
        if transition.terminated:
            break
    complete = failure is None and transition is not None and transition.terminated
    marks = {'focal_team': state.marks[focal_team], 'opponents': state.marks[1 - focal_team]}
    return {
        'type': 'match', 'record_schema': RECORD_SCHEMA, **common, 'seed_index': spec.seed_index,
        'assignment': args['assignment'], 'focal_seat': spec.focal_seat, 'teammate_seat': spec.teammate_seat,
        'focal_team': focal_team, 'team_seats': list(spec.team_seats),
        'teammate': spec.teammate.describe(), 'opponents': {str(s): v for s, v in policy_labels.items()
                                                            if roles[str(s)]['role'] == 'opponent'},
        'seat_roles': roles, 'pi_seats': list(spec.pi_seats),
        'pi_conditions': {str(k): v for k, v in spec.pi_conditions.items()},
        'treatment_seats': list(spec.treatment_seats), 'initial_shaker': spec.initial_shaker,
        'target_marks': target, 'status': 'complete' if complete else 'incomplete', 'failure': failure,
        'winner_team': state.match_winner if complete else None,
        'focal_won': (state.match_winner == focal_team) if complete else None,
        'final_marks': marks, 'deals_played': deals_played, 'scored_deals': deals_played,
        # Primary outcome (analysis recomputes it from deals.jsonl): marks earned by the focal
        # team minus marks earned by the opponents, over deals that produced a scored result.
        'net_marks_per_scored_deal': ((marks['focal_team'] - marks['opponents']) / deals_played
                                      if complete and deals_played else None),
        'partner_lead_forecast': bool(set(spec.pi_conditions.values()) & set(exp.lead_forecast_conditions)),
        'behavior_forecast': behavior_enabled,
        'forecast_failures_kept': counts['pi_forecast_failures'],
        'counts': dict(counts), 'backend': backend_label(backend),
        'started_at': started, 'finished_at': now(), 'wall_time_s': round(time.perf_counter() - clock, 3),
    }


def git_revision() -> dict:
    try:
        commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=cfg.REPOSITORY, capture_output=True,
                                text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(['git', 'status', '--porcelain'], cwd=cfg.REPOSITORY,
                                    capture_output=True, text=True, check=True).stdout.strip())
        return {'commit': commit, 'dirty': dirty}
    except (OSError, subprocess.CalledProcessError):
        return {'commit': None, 'dirty': None}


def _relative(path: Path | None) -> str | None:
    if path is None:
        return None
    try:
        return str(path.resolve().relative_to(cfg.REPOSITORY))
    except ValueError:
        return str(path)


REPRODUCIBILITY = (
    'Seeded: deal sequences (generate_schedule per match seed, computed before play), seat and dealer '
    'assignment, and every simulator policy (opponents and policy teammates get seeds derived from the '
    'match seed, role and seat; HHH is deterministic). Not controlled: language-model sampling - the '
    'current Pi integration exposes no seed or temperature, so provider defaults apply. Every model '
    'decision is a fresh stateless request; only condition C\'s explicit seat-private summary persists, '
    'and only within a deal. Recorded actions can be replayed exactly; identical model outputs cannot be '
    'regenerated.')


def new_manifest(exp: cfg.Experiment, backend, preflight: dict) -> dict:
    schedule = {}
    for spec in exp.schedule():
        group = schedule.setdefault(spec.seed_index, {
            'seed_index': spec.seed_index, 'seed': spec.seed, 'focal_seat': spec.focal_seat,
            'teammate_seat': spec.teammate_seat, 'focal_team': spec.focal_team, 'pi_team': spec.focal_team,
            'pi_seats': list(spec.pi_seats), 'initial_shaker': spec.initial_shaker, 'match_ids': {},
            'pi_conditions': {}})
        group['match_ids'][spec.condition] = spec.match_id
        group['pi_conditions'][spec.condition] = {str(k): v for k, v in spec.pi_conditions.items()}
    teammate = exp.teammate
    return {
        'manifest_version': MANIFEST_VERSION, 'record_schema': RECORD_SCHEMA, 'experiment': cfg.EXPERIMENT,
        'run_id': exp.run_id, 'name': exp.name, 'description': exp.description, 'created_at': now(),
        'input_file': _relative(exp.source),
        'input_sha256': hashlib.sha256(exp.source.read_bytes()).hexdigest() if exp.source else None,
        'compatibility': exp.compatibility(), 'compatibility_sha256': exp.compatibility_hash(),
        'operational': {k: exp.args[k] for k in sorted(cfg.OPERATIONAL)},
        'ruleset_id': RULESET_ID, 'packet_version': PACKET_VERSION, 'prompt_version': PROMPT_VERSION,
        'prompt_sha256': prompt_fingerprint(exp.args['summary-max-chars'], exp.args['forecast-format']),
        'probability_decimals': PROBABILITY_DECIMALS,
        'backend': {'label': backend_label(backend), 'provider': backend.provider, 'model': backend.model,
                    'is_test_double': backend_label(backend) == TEST_DOUBLE_LABEL,
                    'pi_agent_dir': exp.args['pi-agent-dir'] if exp.args['backend'] == 'pi' else None,
                    'pi_version': preflight.get('pi_version'),
                    'resolved': {k: preflight[k] for k in ('resolved_provider', 'resolved_model', 'resolved_by')
                                 if k in preflight}},
        'policies': {'focal': f'one Pi seat, condition per match ({", ".join(exp.args["conditions"])})',
                     'teammate': teammate.describe(), 'teammate_policy': exp.teammate_policy,
                     'configuration': configuration_label(exp),
                     'opponents': {v: dict(zip(('bid', 'trump', 'play'), VARIANTS[v]))
                                   for v in sorted(set(exp.opponent_variants()))},
                     'opponent_order': 'lower opponent seat first'},
        'assignment': {'scheme': exp.args['assignment'], 'doc': cfg.Experiment.assignment.__doc__.strip()},
        'deal_schedule': 'texas42.arena.generate_schedule(2*target_marks-1, seed, shaker=initial_shaker)',
        'seed_schedule': list(schedule.values()),
        'primary_outcome': ('per complete match: (focal-team marks earned - opposing-team marks earned) / '
                            'scored deals; engine accounting (multi-mark bids award N marks; this ruleset '
                            'has no redeals: if three seats pass the dealer must bid)'),
        'reproducibility': REPRODUCIBILITY,
        'repository': git_revision(),
        'sessions': [],
    }


def configuration_label(exp: cfg.Experiment) -> str:
    teammate = exp.teammate
    if teammate.same_pi:
        mate = 'Pi teammate with the same condition (symmetric Pi team)'
    elif teammate.kind == 'pi':
        mate = f'Pi-{teammate.condition} teammate'
    elif teammate.kind == 'variant':
        mate = f'{teammate.variant} teammate'
    else:
        mate = f'policy teammate {teammate.tag}'
    return f'focal Pi + {mate} vs {"/".join(exp.opponent_variants())}'


def write_json(path: Path, value) -> None:
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')
    tmp.replace(path)


def finished_matches(run_dir: Path) -> dict[str, dict]:
    out = {}
    for path in sorted((run_dir / MATCHES).glob('*/match.json')):
        if not path.parent.name.endswith('.partial'):
            out[path.parent.name] = json.loads(path.read_text(encoding='utf-8'))
    return out


def prepare_run_dir(exp: cfg.Experiment, backend, preflight: dict, *, resume: bool,
                    retry_incomplete: bool, log) -> dict:
    run_dir = exp.run_dir
    manifest_path = run_dir / 'manifest.json'
    if run_dir.exists() and not manifest_path.exists() and any(run_dir.iterdir()):
        raise cfg.ConfigError(f'{run_dir} exists but has no manifest.json; choose another run_id')
    if manifest_path.exists():
        if not resume:
            raise cfg.ConfigError(f'Run {exp.run_id} already exists at {run_dir}. '
                                  'Use --resume to continue it, or choose a new --run-id.')
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        if manifest.get('compatibility_sha256') != exp.compatibility_hash():
            old, new = manifest.get('compatibility', {}), exp.compatibility()
            diff = sorted({k for k in set(old.get('args', {})) | set(new['args'])
                           if old.get('args', {}).get(k) != new['args'].get(k)}
                          | {k for k in new if k != 'args' and old.get(k) != new[k]})
            raise cfg.ConfigError(f'Refusing to mix incompatible configurations under run_id {exp.run_id}: '
                                  f'differs in {", ".join(diff) or "configuration"}. Use a new --run-id.')
        for partial in sorted((run_dir / MATCHES).glob('*.partial')):
            log(f'discarding interrupted match {partial.name[:-8]} (will be replayed from its start)')
            shutil.rmtree(partial)
        if retry_incomplete:
            for match_id, match in finished_matches(run_dir).items():
                if match['status'] == 'incomplete':
                    target = run_dir / 'superseded' / f'{match_id}.{datetime.now():%Y%m%dT%H%M%S}'
                    target.parent.mkdir(exist_ok=True)
                    (run_dir / MATCHES / match_id).rename(target)
                    log(f'retrying incomplete match {match_id} (previous attempt kept in {_relative(target)})')
    else:
        if resume:
            raise cfg.ConfigError(f'Nothing to resume: {manifest_path} does not exist')
        (run_dir / MATCHES).mkdir(parents=True, exist_ok=True)
        manifest = new_manifest(exp, backend, preflight)
    manifest['sessions'].append({'started_at': now(), 'resume': resume, 'retry_incomplete': retry_incomplete,
                                 'operational': {k: exp.args[k] for k in sorted(cfg.OPERATIONAL)},
                                 'pi_version': preflight.get('pi_version'),
                                 'repository': git_revision()})
    write_json(manifest_path, manifest)
    return manifest


def run_experiment(exp: cfg.Experiment, *, backend=None, resume=False, retry_incomplete=False,
                   max_matches=None, log=print) -> dict:
    backend = backend or make_backend(exp)
    is_double = backend_label(backend) == TEST_DOUBLE_LABEL
    if is_double != (exp.args['backend'] == 'test-double'):
        raise cfg.ConfigError('The backend in use must match the input\'s "backend" setting')
    preflight = backend.preflight()
    teammate_factory = make_teammate_factory(exp)
    if is_double:
        log(f'BACKEND: {TEST_DOUBLE_LABEL}. These outputs are not model results.')
    else:
        log(f'Pi {preflight["pi_version"]} resolved {preflight["resolved_provider"]}/'
            f'{preflight["resolved_model"]} from {preflight["agent_dir"]}')
    manifest = prepare_run_dir(exp, backend, preflight, resume=resume, retry_incomplete=retry_incomplete, log=log)
    done = finished_matches(exp.run_dir)
    pending = [spec for spec in exp.schedule() if spec.match_id not in done]
    if max_matches is not None:
        pending = pending[:max_matches]
    log(f'run {exp.run_id}: {len(done)} finished, {len(pending)} to play -> {exp.run_dir}')
    if pending and exp.args['warmup']:
        log(f'warm-up request: {backend.warmup():.1f} s')
    streak, played = 0, []
    for number, spec in enumerate(pending, start=1):
        writer = MatchWriter(exp.run_dir, spec.match_id)
        try:
            match = play_match(spec, exp, backend, writer, teammate_factory)
        except BaseException:
            writer.abandon()  # Staging stays on disk; resume discards and replays it.
            raise
        writer.finish(match)
        played.append(match)
        if match['status'] == 'complete':
            outcome = (('[forecast fallback used] ' if match['forecast_failures_kept'] else '')
                       + f'focal team {"won" if match["focal_won"] else "lost"} '
                       f'{match["final_marks"]["focal_team"]}-{match["final_marks"]["opponents"]}')
        else:
            outcome = f'INCOMPLETE ({match["failure"]["kind"]} at {match["failure"]["decision_id"]})'
        log(f'[{number}/{len(pending)}] {spec.match_id}: {outcome}; {match["deals_played"]} deals, '
            f'{match["counts"].get("pi_calls", 0)} gameplay + {match["counts"].get("diagnostic_calls", 0)} '
            f'diagnostic calls, {match["wall_time_s"]:.0f} s')
        incomplete_by_provider = match['status'] != 'complete' and match['failure']['kind'] in PROVIDER_FAILURES
        streak = streak + 1 if incomplete_by_provider else 0
        if streak >= 2:
            log('Stopping: two consecutive matches failed on timeouts/provider errors. Fix the backend, '
                'then rerun with --resume --retry-incomplete.')
            break
    manifest['sessions'][-1]['finished_at'] = now()
    manifest['sessions'][-1]['matches_played'] = len(played)
    write_json(exp.run_dir / 'manifest.json', manifest)
    return {'played': played, 'finished': len(finished_matches(exp.run_dir)), 'scheduled': len(exp.schedule())}


def smoke_check(exp: cfg.Experiment, *, backend=None, log=print) -> int:
    """Live check: resolve Pi and the model, then obtain one valid decision per condition."""
    backend = backend or make_backend(exp)
    preflight = backend.preflight()
    log(json.dumps({'backend': backend_label(backend), **preflight}, indent=2))
    log(f'warm-up request: {backend.warmup():.1f} s')
    spec = exp.schedule()[0]
    target = exp.args['target-marks']
    deal = generate_schedule(2 * target - 1, spec.seed, shaker=spec.initial_shaker)[0]
    state = EpisodeState('match', target, spec.initial_shaker, RULESET_ID)
    state.deal([[PLAY_ACTIONS[i] for i in hand] for hand in deal.hands])
    # Every other seat is driven by the first opponent variant; only the focal seat asks the model.
    agents = {}
    for seat in set(range(4)) - {spec.focal_seat}:
        agents[seat] = variant_factory(exp.opponent_variants()[0])(seat, derived_seed(spec.seed, 'smoke', seat))
        agents[seat].reset(seat)
    while state.hand.view().seat != spec.focal_seat or len(legal_actions(state.hand.view())) == 1:
        view = state.hand.view()
        if view.seat == spec.focal_seat:
            state.apply(next(iter(legal_actions(view).values())))
        else:
            state.apply(agents[view.seat].act(observation_from_view(view)))
    view = state.hand.view()
    packet = build_packet(view, dealer=state.hand.shaker, deal_number=1, previous_deals=[])
    ok = True
    for condition in exp.args['conditions']:
        seat = make_seat(view.seat, condition, backend, exp.args)
        try:
            outcome = seat.decide(packet, legal_actions(view), packet['unseen_dominoes'],
                                  behavior=exp.args['behavior-forecast'] and behavior_forecast_applicable(view))
            result = outcome.result
            log(json.dumps({'condition': condition, 'phase': packet['phase'], 'status': 'ok',
                            'action': result['label'], 'engine_action_id': result['action_id'],
                            'forecast_length': len(result['probabilities']) if result['probabilities'] else None,
                            'partner_next_trump': result.get('behavior'),
                            'summary': result['summary'], **_attempt_summary(outcome.attempts)}, indent=2))
        except DecisionFailure as exc:
            ok = False
            log(json.dumps({'condition': condition, 'status': 'failed', 'failure_kind': exc.kind,
                            **_attempt_summary(exc.outcome.attempts)}, indent=2))
    log('SMOKE CHECK ' + ('PASSED' if ok else 'FAILED') + f' ({backend_label(backend)})')
    return 0 if ok else 1


def dry_run(exp: cfg.Experiment, log=print) -> None:
    log(f'{exp.name}: {exp.description}')
    log(f'run directory: {exp.run_dir}')
    log(f'backend: {exp.args["backend"]} ({exp.args["provider"]}/{exp.args["model"]})')
    log(f'forecast format: {exp.args["forecast-format"]}; on malformed forecast: {exp.args["forecast-failure"]}')
    log(f'configuration: {configuration_label(exp)}; target marks: {exp.args["target-marks"]}; '
        f'assignment: {exp.args["assignment"]}')
    log(f'behaviour forecast (B/C partner_next_trump): {"on" if exp.args["behavior-forecast"] else "off"}; '
        f'separate partner-lead diagnostic probe: {", ".join(exp.lead_forecast_conditions) or "off"}')
    specs = exp.schedule()
    for spec in specs:
        pi = ', '.join(f'S{s}={c}' for s, c in spec.pi_conditions.items())
        log(f'  {spec.match_id}: seed {spec.seed}, focal seat {spec.focal_seat}, Pi seats {pi}, '
            f'initial dealer {spec.initial_shaker}')
    log(f'{len(specs)} matches over {len(exp.seeds)} matched seeds')


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--input', help='input JSON path, or a name in experiments/pi_agents/inputs/')
    parser.add_argument('--list-inputs', action='store_true', help='list the bundled inputs and exit')
    parser.add_argument('--run-id', help='override the input run_id (output directory name)')
    parser.add_argument('--output-root', help='override the output root (default experiments/pi_agents/outputs)')
    parser.add_argument('--set', action='append', default=[], metavar='KEY=VALUE',
                        help='override one args entry; VALUE is parsed as JSON when possible')
    parser.add_argument('--max-matches', type=int, help='play at most this many pending matches, then stop')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--dry-run', action='store_true', help='validate and print the schedule; no model calls')
    mode.add_argument('--resume', action='store_true', help='continue an existing run at match boundaries')
    mode.add_argument('--smoke-check', action='store_true',
                      help='resolve Pi and the model, then request one decision per condition; writes nothing')
    parser.add_argument('--retry-incomplete', action='store_true',
                        help='with --resume: replay matches that ended incomplete (old records kept in superseded/)')
    options = parser.parse_args(argv)
    if options.list_inputs:
        for path in cfg.list_inputs():
            print(_relative(path))
        return 0
    if not options.input:
        parser.error('--input is required')
    if options.retry_incomplete and not options.resume:
        parser.error('--retry-incomplete requires --resume')
    try:
        exp = cfg.load(cfg.resolve_input(options.input), overrides=[cfg.parse_override(s) for s in options.set],
                       run_id=options.run_id, output_root=options.output_root)
        if options.dry_run:
            dry_run(exp)
            return 0
        if options.smoke_check:
            return smoke_check(exp)
        summary = run_experiment(exp, resume=options.resume, retry_incomplete=options.retry_incomplete,
                                 max_matches=options.max_matches)
    except (cfg.ConfigError, SetupError) as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 2
    print(f'{summary["finished"]}/{summary["scheduled"]} matches finished in {exp.run_dir}. '
          f'Analyse with: python -m experiments.pi_agents.analyze {_relative(exp.run_dir)}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
