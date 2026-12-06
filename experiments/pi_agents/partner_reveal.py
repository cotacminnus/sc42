"""Paired experiment: does revealing the partner's remaining hand improve an LLM's next move?

Research question: in late-game Texas 42, if all four seats play HHH after the
LLM's single move, does showing the LLM its partner's remaining dominoes raise
the acting team's deal-win rate? Separate from training; nothing here learns.

Stages (each a subcommand; see docs/command_reference.md#partner-reveal-experiment):

  select   Freeze held-out positions BEFORE any model call or move evaluation.
           Deal seed = SPLIT_BASES[split] + index, so pilot, evaluation and smoke
           seeds are disjoint by construction. Each deal is bid and played by
           HHH (examples.endgame_oracle.seeded_deal, the same generator as the
           endgame tools) and contributes at most one decision: by default the
           FIRST play decision with 2-3 tricks remaining and at least 2 legal
           moves. "Tricks remaining" = 7 - completed tricks, so the trick in
           progress counts as remaining (trick 5 -> 3, trick 6 -> 2). The
           manifest stores the deal seed, the number of engine actions before
           the decision, a state fingerprint, the condition order, and every
           exclusion with its reason.
  run      For each position, two fresh-context requests to the same model with
           the same system prompt, settings and legal-move order; the reveal
           prompt's decision_packet has exactly one extra key,
           partner_remaining_hand. Order is counterbalanced (frozen in the
           manifest). Invalid replies get the same bounded corrective retries in
           both conditions (seats.bounded_attempts); a decision still invalid
           is recorded as a failure, never replaced by another move. Calls are
           appended to calls.jsonl as they finish, so a rerun resumes without
           repeating completed calls. Then every legal move is scored on the
           ACTUAL deal: an independent copy of the decision state, the move
           forced, HHH finishing the hand from ordinary observations
           (belief.simulate); win = the engine awards the hand to the acting team.
  report   Paired counts, win rates, move-change rate, the paired gain with a
           Newcombe hybrid-score interval, failures by condition, and the
           optional exact value-of-information diagnostic.

The hand reveal is the only privileged read, and it goes only into the reveal
prompt. Opponent hands, the deal seed, evaluator output and future plays never
enter either prompt.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time

from examples.endgame_oracle import seeded_deal
from texas42.actions import PLAY_ACTIONS
from texas42.agents import variant_factory
from texas42.belief import AllocationShortfall, evaluate_play_moves, simulate
from texas42.phases import Phase
from texas42.selfplay import observation_from_view

from .backends import PiBackend, TestDoubleBackend
from .packets import build_packet, domino_label, legal_actions, normalize_action_id
from .prompts import GAME_RULES, user_prompt, validate_decision
from .seats import DecisionFailure, bounded_attempts

EXPERIMENT = 'partner_reveal'
MANIFEST_SCHEMA = 1
RECORD_SCHEMA = 1
PROMPT_VERSION = 'partner-reveal-v1'
POSITION_POLICY = 'HHH'
CONTINUATION = 'HHH'
CONDITIONS = ('ordinary', 'reveal')
REVEAL_KEY = 'partner_remaining_hand'
SPLIT_BASES = {'pilot': 1_000_000_000, 'eval': 2_000_000_000, 'smoke': 3_000_000_000}
MAX_DEALS_PER_SPLIT = 1_000_000_000
TRICKS_REMAINING_DEFINITION = ('7 minus the number of completed tricks; the trick in progress counts as '
                               'remaining (any play in trick 5 has 3 remaining, in trick 6 has 2)')
DEFAULT_DIAGNOSTIC_CAP = 20_000
Z95 = 1.959963984540054

SYSTEM_PROMPT = GAME_RULES + """
TASK
This deal is already in progress and you choose your next domino. After your move, every later decision in this deal by all four seats, including your own later turns, is made by HHH, a fixed deterministic rule-based heuristic player. Choose the legal domino that maximizes the probability that YOUR TEAM WINS THIS DEAL: as the bidding team, by taking at least the bid; as defenders, by stopping the bidding team from taking its bid. The match score does not matter.

INPUT
You receive one JSON object. decision_packet contains what your seat can see: your seat, partner seat and opponent seats, the dealer, the auction, the contract (bidder, bid, points needed, trump), completed tricks with winners and points, the current trick, points each team has taken in this deal, how many dominoes each seat still holds, unseen_dominoes (every domino neither in your hand nor already played), your hand, and your legal actions. If decision_packet contains partner_remaining_hand, it lists exactly the dominoes your partner still holds; otherwise your partner's hand is unknown to you. Opponents' hands are never shown.

RESPONSE
Reply with ONLY one JSON object, no prose, no code fences:
{"action": "<id>"}
- action: an id copied exactly from decision_packet.legal_actions[*].id.
"""


def prompt_fingerprint() -> str:
    return hashlib.sha256(json.dumps([PROMPT_VERSION, SYSTEM_PROMPT]).encode()).hexdigest()[:16]


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()[:16]


# ---------------------------------------------------------------------------
# 1. Position selection (frozen before any model call or move evaluation)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Eligibility:
    """Which play decisions may be selected; at most one per deal.

    tricks remaining is counted as TRICKS_REMAINING_DEFINITION; plays_in_trick
    is how many dominoes are already in the current trick (0 = the actor leads).
    pick 'first' takes the earliest eligible decision; 'random' picks one
    eligible decision with a stream derived from the deal seed.
    """

    min_tricks_remaining: int = 2
    max_tricks_remaining: int = 3
    min_legal_moves: int = 2
    plays_in_trick: tuple[int, ...] = (0, 1, 2, 3)
    pick: str = 'first'

    def __post_init__(self):
        if not 1 <= self.min_tricks_remaining <= self.max_tricks_remaining <= 7:
            raise ValueError('need 1 <= min_tricks_remaining <= max_tricks_remaining <= 7')
        if self.min_legal_moves < 1 or not self.plays_in_trick or not set(self.plays_in_trick) <= {0, 1, 2, 3}:
            raise ValueError('min_legal_moves >= 1 and plays_in_trick within 0-3 are required')
        if self.pick not in ('first', 'random'):
            raise ValueError("pick must be 'first' or 'random'")

    def accepts(self, state) -> bool:
        if state.phase != Phase.PLAY or state.result is not None:
            return False
        remaining = 7 - len(state.completed)
        return (self.min_tricks_remaining <= remaining <= self.max_tricks_remaining
                and len(state.trick) in self.plays_in_trick
                and len(state.legal_action_ids()) >= self.min_legal_moves)


def state_fingerprint(state) -> str:
    """Hash of the full engine state at the decision (hidden hands included; never prompted)."""
    return _digest({'hands': [sorted(d.id for d in h) for h in state.hands],
                    'bids': [[s, repr(c)] for s, c in state.bid_history],
                    'completed': [[[s, d.id] for s, d in t] for t in state.completed],
                    'trick': [[s, d.id] for s, d in state.trick], 'points': list(state.points),
                    'seat': state.seat, 'legal': list(state.legal_action_ids())})


def _advance(state, agents) -> None:
    obs = observation_from_view(state.view(), ruleset_id=state.ruleset_id)
    state.apply(agents[obs.seat].act(obs))


def select_position(deal_seed: int, rule: Eligibility) -> tuple[dict | None, str | None]:
    """(position, None) or (None, exclusion reason) for one deal."""
    state, agents = seeded_deal(deal_seed, POSITION_POLICY)
    eligible: list[int] = []
    steps = 0
    while state.result is None:
        if rule.accepts(state):
            eligible.append(steps)
            if rule.pick == 'first':
                break
        _advance(state, agents)
        steps += 1
    if not eligible:
        return None, 'no eligible play decision'
    index = eligible[0] if rule.pick == 'first' else random.Random(f'pick-{deal_seed}').choice(eligible)
    state = restore(deal_seed, index)
    contract = state.contract
    seat = state.seat
    return {
        'deal_seed': deal_seed, 'decision_index': index, 'seat': seat, 'team': seat % 2,
        'role': 'declarer' if contract.bidder % 2 == seat % 2 else 'defender',
        'bidder': contract.bidder, 'bid': str(contract.bid),
        'tricks_remaining': 7 - len(state.completed), 'plays_in_trick': len(state.trick),
        'legal_action_ids': list(state.legal_action_ids()),
        'legal_labels': [domino_label(a) for a in state.legal_action_ids()],
        'state_fingerprint': state_fingerprint(state),
    }, None


def restore(deal_seed: int, decision_index: int, fingerprint: str | None = None):
    """A fresh engine state at the frozen decision, by deterministic HHH replay."""
    state, agents = seeded_deal(deal_seed, POSITION_POLICY)
    for _ in range(decision_index):
        _advance(state, agents)
    if fingerprint is not None and state_fingerprint(state) != fingerprint:
        raise ValueError(f'deal {deal_seed}: replay does not reproduce the frozen decision state')
    return state


def build_manifest(split: str, deals: int, rule: Eligibility, *, start: int = 0) -> dict:
    if split not in SPLIT_BASES:
        raise ValueError(f'split must be one of {tuple(SPLIT_BASES)}')
    if deals < 1 or start < 0 or start + deals > MAX_DEALS_PER_SPLIT:
        raise ValueError('deal range must stay inside the split')
    positions, exclusions = [], []
    for index in range(start, start + deals):
        seed = SPLIT_BASES[split] + index
        position, reason = select_position(seed, rule)
        if position is None:
            exclusions.append({'deal_seed': seed, 'reason': reason})
        else:
            positions.append({'position_id': f'{split}-{index:06d}', **position})
    # Counterbalanced, frozen condition order: exactly balanced (+-1), seeded shuffle.
    orders = [CONDITIONS if i % 2 == 0 else CONDITIONS[::-1] for i in range(len(positions))]
    random.Random(f'order-{split}-{start}-{deals}').shuffle(orders)
    for position, order in zip(positions, orders):
        position['condition_order'] = list(order)
    body = {
        'schema': MANIFEST_SCHEMA, 'experiment': EXPERIMENT, 'split': split,
        'seed_rule': f'deal seed = {SPLIT_BASES[split]} + index; index {start}..{start + deals - 1}',
        'deal_seeds': [SPLIT_BASES[split] + start, SPLIT_BASES[split] + start + deals - 1],
        'position_policy': POSITION_POLICY,
        'eligibility': {**asdict(rule), 'plays_in_trick': list(rule.plays_in_trick)},
        'tricks_remaining_definition': TRICKS_REMAINING_DEFINITION,
        'counts': {'deals_attempted': deals, 'eligible_positions': len(positions),
                   'excluded': len(exclusions),
                   'exclusion_reasons': dict(Counter(e['reason'] for e in exclusions)),
                   'by_role': dict(Counter(p['role'] for p in positions)),
                   'by_tricks_remaining': dict(Counter(str(p['tricks_remaining']) for p in positions)),
                   'by_plays_in_trick': dict(Counter(str(p['plays_in_trick']) for p in positions))},
        'positions': positions, 'exclusions': exclusions,
    }
    body['manifest_hash'] = _digest(body)
    return body


def load_manifest(path: Path) -> dict:
    manifest = json.loads(Path(path).read_text())
    expected = manifest.pop('manifest_hash', None)
    if manifest.get('experiment') != EXPERIMENT or _digest(manifest) != expected:
        raise ValueError(f'{path} is not an unmodified {EXPERIMENT} manifest')
    manifest['manifest_hash'] = expected
    return manifest


# ---------------------------------------------------------------------------
# 2. Prompts: one builder, the reveal adds exactly one packet key
# ---------------------------------------------------------------------------

def decision_packet(state, *, reveal: bool) -> dict:
    """The seat-visible packet (packets.build_packet) for this single-deal task.

    Match context is dropped (the objective is this deal). With reveal=True the
    actual partner hand is inserted after your_hand; nothing else changes.
    """
    view = state.view()
    packet = build_packet(view, dealer=state.shaker, deal_number=1, previous_deals=[])
    for key in ('match', 'deal_number'):
        packet.pop(key)
    if not reveal:
        return packet
    partner = (state.seat + 2) % 4
    out = {}
    for key, value in packet.items():
        out[key] = value
        if key == 'your_hand':
            out[REVEAL_KEY] = [domino_label(d) for d in sorted(state.hands[partner], reverse=True)]
    return out


def build_user_prompt(state, *, reveal: bool, rejection: str | None = None) -> str:
    return user_prompt(decision_packet(state, reveal=reveal), fields=['action'], rejection=rejection)


def ask(backend, state, *, reveal: bool, max_retries: int) -> dict:
    """One condition's decision: {'status', 'action_id', 'label', 'attempts', 'failure_kind'}."""
    legal = legal_actions(state.view())

    def validate(reply):
        return validate_decision(reply, condition='A', legal=legal, unseen=[], summary_limit=0,
                                 normalize=normalize_action_id)

    try:
        outcome = bounded_attempts(backend, max_retries, SYSTEM_PROMPT,
                                   lambda rejection: build_user_prompt(state, reveal=reveal, rejection=rejection),
                                   validate)
    except DecisionFailure as exc:
        return {'status': 'failed', 'action_id': None, 'label': None, 'failure_kind': exc.kind,
                'attempts': exc.outcome.attempts}
    return {'status': 'valid', 'action_id': outcome.result['action_id'], 'label': outcome.result['label'],
            'extra_keys': outcome.result['extra_keys'], 'failure_kind': None, 'attempts': outcome.attempts}


# ---------------------------------------------------------------------------
# 3. Scoring on the actual deal, and the optional exact diagnostic
# ---------------------------------------------------------------------------

def score_moves(state) -> dict[int, dict]:
    """Every legal move on the ACTUAL deal: independent copy, move forced, HHH to the end.

    belief.simulate copies the state (the source is untouched) and gives each
    HHH seat its ordinary observation. Returns {action_id: {'win', 'team_points'}}.
    """
    team = state.seat % 2
    legal = state.legal_action_ids()
    policies = (variant_factory(CONTINUATION),) * 4
    out = {}
    for index, action_id in enumerate(legal):
        rollout = simulate(state, rng=random.Random(0), choices=(index,), policies=policies,
                           until='hand', track_probability=False)
        result = rollout.hand_result
        out[action_id] = {'win': result.scoring_team == team, 'team_points': result.team_points[team]}
    return out


def partner_information_value(allocations, win_outcomes: dict[int, tuple[float, ...]], partner: int) -> dict:
    """Value of perfect partner-hand information for an ideal chooser.

    allocations[i] is a feasible deal (uniform prior); win_outcomes[move][i] its
    HHH win outcome. best fixed move = max_m mean_i win[m][i]. With the
    partner's hand known, group allocations by it, take the best move inside
    each group, and weight groups by size: sum_g max_m sum_{i in g} win[m][i] / N.
    The difference is >= 0 by construction.
    """
    n = len(allocations)
    if n == 0 or any(len(v) != n for v in win_outcomes.values()):
        raise ValueError('win outcomes must align with allocations')
    groups: dict[tuple, list[int]] = {}
    for i, world in enumerate(allocations):
        groups.setdefault(tuple(sorted(world.hands[partner])), []).append(i)
    fixed = {m: sum(v) / n for m, v in win_outcomes.items()}
    best_fixed = max(fixed.values())
    informed = sum(max(sum(win_outcomes[m][i] for i in members) for m in win_outcomes)
                   for members in groups.values()) / n
    return {'allocations': n, 'partner_hand_groups': len(groups), 'best_fixed_move_win_rate': best_fixed,
            'best_fixed_moves': sorted(m for m, v in fixed.items() if math.isclose(v, best_fixed, abs_tol=1e-12)),
            'informed_win_rate': informed, 'value_of_partner_information': informed - best_fixed,
            'move_win_rates': {str(m): v for m, v in sorted(fixed.items())}}


def exact_diagnostic(state, cap: int) -> dict:
    """Exhaustive HHH evaluation from the actor's information set; skipped above `cap` allocations.

    Uses texas42.belief.evaluate_play_moves (aligned per-allocation outcomes).
    Also reports each move's win rate within the group of the ACTUAL partner
    hand (what an ideal chooser who saw that hand would face). Never used to
    select or exclude positions.
    """
    obs = observation_from_view(state.view(), ruleset_id=state.ruleset_id)
    try:
        evaluation = evaluate_play_moves(obs, allocations=cap, seed=0, sampling='exhaustive',
                                         continuation=CONTINUATION)
    except AllocationShortfall as exc:
        return {'status': 'skipped', 'reason': str(exc)}
    partner = (state.seat + 2) % 4
    outcomes = {r.action_id: r.win_outcomes for r in evaluation.rows}
    result = partner_information_value(evaluation.allocations, outcomes, partner)
    actual = tuple(sorted(d.id for d in state.hands[partner]))
    members = [i for i, w in enumerate(evaluation.allocations) if tuple(sorted(w.hands[partner])) == actual]
    result['actual_partner_group'] = {
        'allocations': len(members),
        'move_win_rates': {str(m): sum(v[i] for i in members) / len(members) for m, v in sorted(outcomes.items())}}
    return {'status': 'computed', **result}


# ---------------------------------------------------------------------------
# 4. Paired statistics
# ---------------------------------------------------------------------------

def _wilson(successes: int, n: int, z: float = Z95) -> tuple[float, float]:
    p = successes / n
    denominator = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return max(0.0, centre - half), min(1.0, centre + half)


def paired_summary(both_win: int, helped: int, hurt: int, both_lose: int) -> dict:
    """Paired binary outcomes (reveal vs ordinary on the same positions).

    gain = (helped - hurt) / n. 95% interval: Newcombe's hybrid score interval
    for a difference of paired proportions (Newcombe 1998, method 10; as given
    by Fagerland, Lydersen & Laake 2014, BMC Med Res Methodol 14:132), built
    from Wilson intervals of both marginal rates and their correlation phi.
    As in Newcombe, phi's numerator is max(ad - bc - n/2, 0) when ad > bc
    (a continuity correction), and phi = 0 when a margin is empty. This
    reproduces the published example (1, 1, 7, 12): -0.286, (-0.507, -0.026).
    It stays inside [-1, 1] and has a non-zero width when there are no
    discordant pairs. Also: the exact conditional McNemar
    p-value (two-sided binomial on discordant pairs; 1.0 when there are none).
    """
    n = both_win + helped + hurt + both_lose
    out = {'valid_pairs': n, 'both_win': both_win, 'helped': helped, 'hurt': hurt, 'both_lose': both_lose}
    if n == 0:
        return {**out, 'gain_pp': None, 'ci95_pp': None, 'note': 'no valid pairs: no estimate'}
    p_reveal, p_ordinary = (both_win + helped) / n, (both_win + hurt) / n
    l1, u1 = _wilson(both_win + helped, n)
    l2, u2 = _wilson(both_win + hurt, n)
    margins = (both_win + helped) * (hurt + both_lose) * (both_win + hurt) * (helped + both_lose)
    cross = both_win * both_lose - helped * hurt
    if cross > 0:
        cross = max(cross - n / 2, 0.0)
    phi = 0.0 if margins == 0 else cross / math.sqrt(margins)
    diff = p_reveal - p_ordinary
    lower = diff - math.sqrt(max(0.0, (p_reveal - l1) ** 2 - 2 * phi * (p_reveal - l1) * (u2 - p_ordinary)
                                 + (u2 - p_ordinary) ** 2))
    upper = diff + math.sqrt(max(0.0, (u1 - p_reveal) ** 2 - 2 * phi * (u1 - p_reveal) * (p_ordinary - l2)
                                 + (p_ordinary - l2) ** 2))
    discordant = helped + hurt
    if discordant == 0:
        p_value = 1.0
    else:
        k = min(helped, hurt)
        p_value = min(1.0, 2 * sum(math.comb(discordant, i) for i in range(k + 1)) / 2 ** discordant)
    notes = []
    if discordant == 0:
        notes.append('no discordant pairs: the gain is exactly 0 in this sample; the interval reflects only n')
    if n < 30:
        notes.append(f'small sample (n={n}): the interval is wide; treat the estimate as a pilot')
    return {**out, 'ordinary_win_rate': p_ordinary, 'reveal_win_rate': p_reveal,
            'gain_pp': 100 * diff, 'ci95_pp': [100 * max(-1.0, lower), 100 * min(1.0, upper)],
            'ci_method': 'Newcombe hybrid score (method 10), 95%', 'discordant_pairs': discordant,
            'mcnemar_exact_p': p_value, 'note': '; '.join(notes) or None}


# ---------------------------------------------------------------------------
# 5. Running, resuming and reporting
# ---------------------------------------------------------------------------

def make_backend(args):
    if args.backend == 'scripted':
        return TestDoubleBackend()
    return PiBackend(agent_dir=Path(args.pi_agent_dir), provider=args.provider, model=args.model,
                     timeout=args.timeout, executable=args.pi_executable)


def backend_label(backend) -> str:
    """'pi:<provider>/<model>' for the real Pi backend; any other responder keeps its own label."""
    return f'pi:{backend.provider}/{backend.model}' if isinstance(backend, PiBackend) else backend.label


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def run_settings(manifest: dict, backend, max_retries: int) -> dict:
    return {'experiment': EXPERIMENT, 'manifest_hash': manifest['manifest_hash'], 'split': manifest['split'],
            'backend': backend_label(backend), 'provider': backend.provider, 'model': backend.model,
            'prompt_version': PROMPT_VERSION, 'prompt_fingerprint': prompt_fingerprint(),
            'max_retries': max_retries, 'continuation': CONTINUATION,
            'sampling_settings': 'provider defaults (the Pi integration exposes no seed or temperature)'}


def run(manifest: dict, output: Path, backend, *, max_retries: int = 2, diagnostic_cap: int | None = DEFAULT_DIAGNOSTIC_CAP,
        limit: int | None = None, log=None) -> dict:
    """Query (or resume), score and report. Returns the summary."""
    log = log or (lambda message: print(message, flush=True))
    output.mkdir(parents=True, exist_ok=True)
    settings = run_settings(manifest, backend, max_retries)
    settings_path = output / 'run.json'
    if settings_path.exists():
        previous = json.loads(settings_path.read_text())
        if previous['settings'] != settings:
            raise ValueError(f'{output} holds a run with different settings; use a new output directory')
    else:
        preflight = backend.preflight()
        settings_path.write_text(json.dumps({'settings': settings, 'preflight': preflight,
                                             'system_prompt': SYSTEM_PROMPT}, indent=2) + '\n')
    calls_path = output / 'calls.jsonl'
    calls = {(c['position_id'], c['condition']): c for c in _read_jsonl(calls_path)}
    positions = manifest['positions'][:limit]
    pending = sum((p['position_id'], c) not in calls for p in positions for c in CONDITIONS)
    log(f'{len(positions)} positions, {pending} model calls to make ({len(calls)} cached) -> {output}')
    if pending and isinstance(backend, PiBackend):
        log(f'warm-up request: {backend.warmup():.1f} s')
    records = []
    for number, position in enumerate(positions, start=1):
        state = restore(position['deal_seed'], position['decision_index'], position['state_fingerprint'])
        for condition in position['condition_order']:
            key = (position['position_id'], condition)
            if key in calls:
                continue
            start = time.perf_counter()
            decision = ask(backend, state, reveal=condition == 'reveal', max_retries=max_retries)
            calls[key] = {'position_id': key[0], 'condition': condition, **decision,
                          'wall_s': round(time.perf_counter() - start, 3)}
            with calls_path.open('a') as handle:
                handle.write(json.dumps(calls[key]) + '\n')
            log(f'[{number}/{len(positions)}] {key[0]} {condition}: '
                f'{decision["label"] or "FAILED " + str(decision["failure_kind"])} '
                f'({len(decision["attempts"])} attempt(s))')
        records.append(score_position(position, state, calls, diagnostic_cap))
    with (output / 'records.jsonl').open('w') as handle:
        for record in records:
            handle.write(json.dumps(record) + '\n')
    summary = summarize(records, settings, manifest)
    write_report(output, summary)
    return summary


def score_position(position: dict, state, calls: dict, diagnostic_cap: int | None) -> dict:
    before = state_fingerprint(state)
    outcomes = score_moves(state)
    if state_fingerprint(state) != before:
        raise RuntimeError('scoring modified the decision state')
    record = {'schema': RECORD_SCHEMA, **{k: position[k] for k in (
        'position_id', 'deal_seed', 'decision_index', 'seat', 'team', 'role', 'bid', 'tricks_remaining',
        'plays_in_trick', 'legal_action_ids', 'legal_labels', 'condition_order')},
        'actual_outcomes': {str(a): v for a, v in outcomes.items()}}
    for condition in CONDITIONS:
        call = calls[(position['position_id'], condition)]
        action = call['action_id']
        record[condition] = {
            'status': call['status'], 'action_id': action, 'label': call['label'],
            'failure_kind': call['failure_kind'], 'attempts': len(call['attempts']),
            'first_attempt_valid': call['attempts'][0]['status'] == 'ok',
            'win': None if action is None else outcomes[action]['win'],
            'team_points': None if action is None else outcomes[action]['team_points']}
    record['valid_pair'] = all(record[c]['status'] == 'valid' for c in CONDITIONS)
    record['same_move'] = record['valid_pair'] and record['ordinary']['action_id'] == record['reveal']['action_id']
    record['diagnostic'] = (None if diagnostic_cap is None else exact_diagnostic(state, diagnostic_cap))
    return record


def paired_counts(records: list[dict]) -> tuple[int, int, int, int]:
    """(both win, helped = reveal only wins, hurt = ordinary only wins, both lose) over valid pairs."""
    cells = Counter((r['reveal']['win'], r['ordinary']['win']) for r in records if r['valid_pair'])
    return cells[True, True], cells[True, False], cells[False, True], cells[False, False]


def summarize(records: list[dict], settings: dict, manifest: dict) -> dict:
    valid = [r for r in records if r['valid_pair']]
    failures = {c: {'valid': sum(r[c]['status'] == 'valid' for r in records),
                    'failed': sum(r[c]['status'] == 'failed' for r in records),
                    'failure_kinds': dict(Counter(r[c]['failure_kind'] for r in records if r[c]['failure_kind'])),
                    'first_attempt_valid': sum(r[c]['first_attempt_valid'] for r in records),
                    'retries_used': sum(r[c]['attempts'] - 1 for r in records)} for c in CONDITIONS}
    by_role = {role: paired_summary(*paired_counts([r for r in records if r['role'] == role]))
               for role in ('declarer', 'defender')}
    diagnostics = [r['diagnostic'] for r in records if r['diagnostic'] and r['diagnostic']['status'] == 'computed']
    skipped = sum(1 for r in records if r['diagnostic'] and r['diagnostic']['status'] == 'skipped')
    mean = (lambda key: sum(d[key] for d in diagnostics) / len(diagnostics)) if diagnostics else (lambda key: None)
    return {
        'settings': settings,
        'pipeline_verification_only': not settings['backend'].startswith('pi:'),
        'manifest': {'split': manifest['split'], 'manifest_hash': manifest['manifest_hash'],
                     **manifest['counts']},
        'positions_scored': len(records), 'valid_pairs': len(valid),
        'paired_coverage': len(valid) / len(records) if records else None,
        'move_change_rate': (sum(not r['same_move'] for r in valid) / len(valid)) if valid else None,
        'primary': paired_summary(*paired_counts(records)),
        'by_role': by_role, 'failures_by_condition': failures,
        'condition_order': dict(Counter('-'.join(r['condition_order']) for r in records)),
        'exact_diagnostic': {
            'description': 'uniform feasible-allocation model from the actor\'s information set, HHH continuation; '
                           'value of perfect partner-hand information for an IDEAL chooser. Not the LLM gain.',
            'computed': len(diagnostics), 'skipped': skipped,
            'mean_best_fixed_move_win_rate': mean('best_fixed_move_win_rate'),
            'mean_informed_win_rate': mean('informed_win_rate'),
            'mean_value_of_partner_information': mean('value_of_partner_information')},
    }


def _pp(value) -> str:
    return 'n/a' if value is None else f'{value:+.1f} pp'


def write_report(output: Path, summary: dict) -> None:
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    p = summary['primary']
    lines = []
    if summary['pipeline_verification_only']:
        lines += [f'**PIPELINE VERIFICATION ONLY ({summary["settings"]["backend"]}). '
                  'These numbers say nothing about language models.**', '']
    m = summary['manifest']
    lines += [f'# Partner-hand reveal: {m["split"]} split', '',
              f'Backend: {summary["settings"]["backend"]}; prompt {summary["settings"]["prompt_version"]} '
              f'({summary["settings"]["prompt_fingerprint"]}); max retries {summary["settings"]["max_retries"]}; '
              f'{summary["settings"]["sampling_settings"]}.',
              f'Manifest {m["manifest_hash"]}: {m["deals_attempted"]} deals attempted, {m["eligible_positions"]} '
              f'eligible, {m["excluded"]} excluded'
              + (f' ({", ".join(f"{k}: {v}" for k, v in m["exclusion_reasons"].items())})' if m['excluded'] else '')
              + f'; selected decisions by tricks remaining {m["by_tricks_remaining"]}, by plays already in the '
              f'trick {m["by_plays_in_trick"]}, by role {m["by_role"]}.',
              f'Positions scored: {summary["positions_scored"]}; valid pairs: {summary["valid_pairs"]} '
              f'(paired coverage {summary["paired_coverage"]:.1%}).' if summary['paired_coverage'] is not None
              else 'No positions scored.', '']
    lines += ['| Condition | Valid | Failed | Failure kinds | First attempt valid | Retries used |',
              '| --- | ---: | ---: | --- | ---: | ---: |']
    for condition, f in summary['failures_by_condition'].items():
        lines.append(f'| {condition} | {f["valid"]} | {f["failed"]} | {f["failure_kinds"] or "-"} | '
                     f'{f["first_attempt_valid"]} | {f["retries_used"]} |')
    lines += ['', f'## Primary result (valid pairs, n = {p["valid_pairs"]})', '']
    if p['gain_pp'] is not None:
        lines += [f'- Ordinary win rate: {p["ordinary_win_rate"]:.3f}; reveal win rate: {p["reveal_win_rate"]:.3f}',
                  f'- Move-change rate: {summary["move_change_rate"]:.3f}',
                  f'- Both win {p["both_win"]}, reveal only wins (helped) {p["helped"]}, '
                  f'ordinary only wins (hurt) {p["hurt"]}, both lose {p["both_lose"]}',
                  f'- **Paired win-rate gain: {_pp(p["gain_pp"])}**, 95% CI '
                  f'[{p["ci95_pp"][0]:+.1f}, {p["ci95_pp"][1]:+.1f}] pp ({p["ci_method"]}); '
                  f'exact McNemar p = {p["mcnemar_exact_p"]:.3g}']
        if p['note']:
            lines.append(f'- Note: {p["note"]}')
    else:
        lines.append(f'- {p["note"]}')
    lines += ['', '| Role | n | Helped | Hurt | Gain | 95% CI |', '| --- | ---: | ---: | ---: | ---: | --- |']
    for role, r in summary['by_role'].items():
        ci = 'n/a' if r['ci95_pp'] is None else f'[{r["ci95_pp"][0]:+.1f}, {r["ci95_pp"][1]:+.1f}]'
        lines.append(f'| {role} | {r["valid_pairs"]} | {r["helped"]} | {r["hurt"]} | {_pp(r["gain_pp"])} | {ci} |')
    d = summary['exact_diagnostic']
    lines += ['', '## Exact diagnostic (separate from the observed gain)', '', d['description'], '',
              f'Computed for {d["computed"]} positions; skipped (enumeration cap) {d["skipped"]}.']
    if d['computed']:
        lines += [f'Mean best fixed-move win rate {d["mean_best_fixed_move_win_rate"]:.3f}; mean informed-chooser '
                  f'win rate {d["mean_informed_win_rate"]:.3f}; mean value of partner information '
                  f'{100 * d["mean_value_of_partner_information"]:+.1f} pp.']
    (output / 'summary.md').write_text('\n'.join(lines) + '\n')


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    select = sub.add_parser('select', help='freeze held-out positions into a manifest')
    select.add_argument('--split', choices=tuple(SPLIT_BASES), required=True)
    select.add_argument('--deals', type=int, required=True, help='deals attempted (one decision at most per deal)')
    select.add_argument('--start', type=int, default=0, help='first deal index inside the split')
    select.add_argument('--min-tricks-remaining', type=int, default=2)
    select.add_argument('--max-tricks-remaining', type=int, default=3)
    select.add_argument('--min-legal-moves', type=int, default=2)
    select.add_argument('--plays-in-trick', type=int, nargs='+', default=[0, 1, 2, 3],
                        help='dominoes already in the current trick (0 = actor leads)')
    select.add_argument('--pick', choices=('first', 'random'), default='first')
    select.add_argument('--output', type=Path, required=True)
    go = sub.add_parser('run', help='query the model for both conditions (resumable), score and report')
    go.add_argument('--manifest', type=Path, required=True)
    go.add_argument('--output-dir', type=Path, required=True)
    go.add_argument('--backend', choices=('scripted', 'pi'), required=True)
    go.add_argument('--provider', default='ollama')
    go.add_argument('--model', default='qwen2.5-coder:7b')
    go.add_argument('--pi-agent-dir', default='.pi-agent')
    go.add_argument('--pi-executable', default='pi')
    go.add_argument('--timeout', type=float, default=180)
    go.add_argument('--max-retries', type=int, default=2)
    go.add_argument('--limit', type=int, help='only the first N manifest positions (pilot)')
    go.add_argument('--diagnostic-cap', type=int, default=DEFAULT_DIAGNOSTIC_CAP,
                    help='skip the exact diagnostic above this many allocations')
    go.add_argument('--no-diagnostic', action='store_true')
    report = sub.add_parser('report', help='print summary.md of a finished run')
    report.add_argument('output_dir', type=Path)
    args = parser.parse_args(argv)

    if args.command == 'select':
        rule = Eligibility(args.min_tricks_remaining, args.max_tricks_remaining, args.min_legal_moves,
                           tuple(sorted(set(args.plays_in_trick))), args.pick)
        if args.output.exists():
            print(f'error: {args.output} exists; manifests are frozen, choose a new path', file=sys.stderr)
            return 2
        manifest = build_manifest(args.split, args.deals, rule, start=args.start)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(manifest, indent=1) + '\n')
        print(json.dumps({'manifest': str(args.output), 'manifest_hash': manifest['manifest_hash'],
                          **manifest['counts']}, indent=2))
        return 0
    if args.command == 'run':
        manifest = load_manifest(args.manifest)
        summary = run(manifest, args.output_dir, make_backend(args), max_retries=args.max_retries,
                      diagnostic_cap=None if args.no_diagnostic else args.diagnostic_cap, limit=args.limit)
        print((args.output_dir / 'summary.md').read_text())
        return 0 if summary['valid_pairs'] else 1
    print((args.output_dir / 'summary.md').read_text())
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
