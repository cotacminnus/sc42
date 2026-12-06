"""Versioned prompts and strict reply validation for the three conditions.

Every request is a fresh context: system prompt = rules + one condition's
treatment instructions; user prompt = a JSON object holding the seat-visible
decision packet (identical for A, B and C on the same snapshot, including the
canonical unseen-domino order), the reply fields required for this decision
and, for C only, the seat's own previous summary.

v3 (2026-12): A also receives unseen_dominoes (it is part of the packet); B and
C add partner_next_trump on applicable play decisions. v2 runs remain readable
by analyze.py but cannot be resumed with v3 prompts.
"""
from __future__ import annotations

import hashlib
import json
import re

PROMPT_VERSION = 'pi42-prompts-v3'
CONDITIONS = ('A', 'B', 'C')
PROBABILITY_DECIMALS = 2

# GAME_RULES is the rules text shared with other prompt families (partner_reveal);
# RULES appends the match objective and the packet description. The composed
# RULES string is unchanged, so pi42-prompts-v3 fingerprints are unchanged.
GAME_RULES = """You are one player in a game of Texas 42 (dominoes), playing with a partner against two opponents.

RULES (house ruleset cadets_base_v1)
- 28 double-six dominoes; four seats 0-3. Partners sit opposite: seats 0 & 2 are a team, seats 1 & 3 are a team. Each seat holds 7 dominoes. A domino "6-4" has ends 6 and 4.
- Bidding: starting left of the dealer (dealer + 1) and ending with the dealer, each seat calls once: pass or a higher bid. Point bids are 30-41. Mark bids promise all 42 points: "1 mark" ranks above 41; the first mark bid may be at most 2 marks; after a mark bid you may only raise by exactly one mark. If the first three seats pass, the dealer must bid. The highest bidder wins the auction and names trump.
- Trump: a number 0-6 (blanks, ones, ... sixes; every domino containing that number is trump), doubles (the seven doubles are trump), or follow-me (no trump).
- Play: the bid winner leads the first trick; each trick's winner leads the next. A trump domino belongs only to the trump suit. Any other lead's suit is its higher end. You must follow the led suit if you can; otherwise play anything. The highest trump wins the trick; if no trump was played, the highest domino of the led suit wins. Within a suit the double is highest, then by the other end.
- Points: every trick is worth 1 point; count dominoes add 5-5 and 6-4 = 10 points each, 5-0, 4-1 and 3-2 = 5 points each. 42 points per deal; all seven tricks are always played.
- Scoring: if the bidding team takes at least its bid (all 42 for a mark bid) it wins the bid's marks (1 for any point bid, N for an N-mark bid); otherwise the opponents win those marks.
"""

RULES = GAME_RULES + """- Match: deals continue, with the dealer moving one seat to the left, until a team reaches the target marks. Your objective is to WIN THE MATCH for your team.

INPUT
You receive one JSON object. decision_packet contains only what your seat can see: your hand, seats, dealer, match score, earlier deal results, the auction, the contract, completed tricks with winners and points, the current trick, hand points, how many dominoes each seat still holds, unseen_dominoes (every domino that is neither in your hand nor already played, in a fixed order) with unseen_count, and your legal actions. Hidden hands are never shown. required_fields lists the fields your reply must contain for this decision.
"""

_ACTION = '- action: an id copied exactly from decision_packet.legal_actions[*].id.'
_FORECAST = {
    'array': """- partner_hand: exactly one number for each domino in decision_packet.unseen_dominoes (unseen_count numbers), in the same order: the probability (0 to 1, at most two decimals) that your PARTNER currently holds that domino. unseen_dominoes never contains your own hand or played dominoes. Your partner holds dominoes_remaining for the partner seat; the opponents hold the other unseen dominoes.""",
    'keyed': """- partner_hand: an object with one entry for EVERY domino in decision_packet.unseen_dominoes, using exactly those ids as keys, each once: the probability (0 to 1, at most two decimals) that your PARTNER currently holds that domino. unseen_dominoes never contains your own hand or played dominoes. Your partner holds dominoes_remaining for the partner seat; the opponents hold the other unseen dominoes.""",
}
_SHAPE = {'array': '[p1, p2, ...]', 'keyed': '{"<domino id>": p, ...}'}
_BEHAVIOR = """- partner_next_trump: only when required_fields contains it (play decisions with a declared trump while your partner still holds dominoes): the probability (0 to 1, at most two decimals) that the NEXT domino your PARTNER plays in this deal is a trump under the declared trump (a domino containing the trump number; when doubles are trump, any double)."""
_SUMMARY = """- belief_summary: at most {limit} characters of private notes about your partner's likely hand and plan. It replaces previous_belief_summary and is shown only to you at your next decision in this deal (it is reset each deal). previous_belief_summary is null at your first decision of a deal."""

FORECAST_FORMATS = ('array', 'keyed')
BEHAVIOR_FIELD = 'partner_next_trump'


def _response_format(condition: str, forecast_format: str) -> str:
    lines = ['RESPONSE', 'Reply with ONLY one JSON object, no prose, no code fences, containing exactly the '
             'fields named in required_fields:']
    if condition == 'A':
        lines += ['{"action": "<id>"}', _ACTION]
        return '\n'.join(lines)
    keys = [f'"partner_hand": {_SHAPE[forecast_format]}', f'"{BEHAVIOR_FIELD}": p']
    if condition == 'C':
        keys.append('"belief_summary": "<text>"')
    keys.append('"action": "<id>"')
    lines += ['{' + ', '.join(keys) + '}', _FORECAST[forecast_format], _BEHAVIOR]
    if condition == 'C':
        lines.append(_SUMMARY)
    return '\n'.join([*lines, _ACTION])


LEAD_FORECAST_FORMAT = """TASK
Your partner (partner_seat) is about to lead the next trick. You are not acting now.
Reply with ONLY one JSON object, no prose, no code fences:
{"partner_leads_trump": p}
where p (0 to 1, at most two decimals) is the probability that your partner leads a trump domino."""


def system_prompt(condition: str, *, summary_limit: int, forecast_format: str = 'array') -> str:
    """Rules + the condition's treatment instructions; identical for every decision of that condition."""
    return RULES + '\n' + _response_format(condition, forecast_format).replace('{limit}', str(summary_limit))


def lead_forecast_system_prompt() -> str:
    return RULES + '\n' + LEAD_FORECAST_FORMAT


def prompt_fingerprint(summary_limit: int, forecast_format: str = 'array') -> str:
    text = json.dumps([system_prompt(c, summary_limit=summary_limit, forecast_format=forecast_format)
                       for c in CONDITIONS]
                      + [lead_forecast_system_prompt()])
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def required_fields(condition: str, *, behavior: bool) -> list[str]:
    """The reply fields for one decision; the only per-decision difference between conditions."""
    if condition == 'A':
        return ['action']
    return ['partner_hand', *([BEHAVIOR_FIELD] if behavior else []),
            *(['belief_summary'] if condition == 'C' else []), 'action']


def user_prompt(packet: dict, *, fields: list[str] | None, previous_summary: str | None = None,
                include_summary: bool = False, rejection: str | None = None, question: str | None = None) -> str:
    """The same decision_packet for every condition; only required_fields and C's summary differ."""
    body = {'decision_packet': packet}
    if fields is not None:
        body['required_fields'] = fields
    if include_summary:
        body['previous_belief_summary'] = previous_summary
    if question is not None:
        body['question'] = question
    if rejection:
        body['previous_reply_rejected'] = rejection
    return json.dumps(body, separators=(',', ':'))


class ResponseError(ValueError):
    """A reply that cannot be accepted; kind is the failure class that is logged."""

    def __init__(self, kind: str, message: str, action: tuple[str, int] | None = None,
                 proposed: str | None = None):
        super().__init__(message)
        self.kind = kind
        self.action = action  # The legal (label, action_id) when only the forecast/summary failed.
        self.proposed = proposed if proposed is not None else (action[0] if action else None)


_FENCE = re.compile(r'^```[a-zA-Z]*\s*|\s*```$')


def _unique(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f'repeated key {key!r}')
        out[key] = value
    return out


def parse_object(text: str) -> dict:
    """One JSON object, optionally inside a code fence. Nothing else is guessed."""
    stripped = _FENCE.sub('', text.strip()).strip()
    try:
        value = json.loads(stripped, object_pairs_hook=_unique)
    except (json.JSONDecodeError, ValueError):
        start, end = stripped.find('{'), stripped.rfind('}')
        if start < 0 or end <= start:
            raise ResponseError('malformed_response', 'reply is not a JSON object') from None
        try:
            value = json.loads(stripped[start:end + 1], object_pairs_hook=_unique)
        except (json.JSONDecodeError, ValueError) as exc:
            raise ResponseError('malformed_response', f'reply is not valid JSON: {exc}') from None
    if not isinstance(value, dict):
        raise ResponseError('malformed_response', 'reply is not a JSON object')
    return value


def _probability(value, what: str, action=None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
        raise ResponseError('malformed_forecast', f'{what} must be a number from 0 to 1', action)
    return round(float(value), PROBABILITY_DECIMALS)


def _aligned(value, unseen, forecast_format, normalize, action):
    """Return probabilities in canonical unseen order, or raise malformed_forecast."""
    if forecast_format == 'keyed':
        if not isinstance(value, dict):
            raise ResponseError('malformed_forecast', 'partner_hand must be an object keyed by domino id', action)
        keyed = {}
        for key, p in value.items():
            label = normalize(key) if isinstance(key, str) else key
            if label in keyed:
                raise ResponseError('malformed_forecast', f'domino {label} appears twice in partner_hand', action)
            keyed[label] = p
        missing = [u for u in unseen if u not in keyed]
        extra = sorted(set(keyed) - set(unseen))
        if missing or extra:
            raise ResponseError('malformed_forecast', 'partner_hand keys must be exactly unseen_dominoes'
                                f' (missing {", ".join(missing) or "none"}; unexpected {", ".join(extra) or "none"})',
                                action)
        value = [keyed[u] for u in unseen]
    elif not isinstance(value, list) or len(value) != len(unseen):
        raise ResponseError('malformed_forecast', f'partner_hand must be a list of exactly {len(unseen)} numbers'
                            + (f', got {len(value)}' if isinstance(value, list) else ''), action)
    return [_probability(p, 'each partner_hand entry', action) for p in value]


def validate_decision(reply: dict, *, condition: str, legal: dict[str, int], unseen: list[str],
                      summary_limit: int, normalize, forecast_format: str = 'array',
                      behavior: bool = False) -> dict:
    """Return {'label', 'action_id', 'probabilities', 'behavior', 'summary', 'extra_keys'} or raise.

    The action is checked first, so a malformed forecast is only ever reported
    together with a legal action (ResponseError.action), never instead of an
    illegal one.
    """
    expected = set(required_fields(condition, behavior=behavior))
    action = reply.get('action')
    if not isinstance(action, str):
        raise ResponseError('malformed_response', 'missing string field "action"')
    label = normalize(action)
    if label not in legal:
        raise ResponseError('illegal_action', f'action {action!r} is not one of the legal ids', proposed=label)
    out = {'label': label, 'action_id': legal[label], 'probabilities': None, 'behavior': None, 'summary': None,
           'extra_keys': sorted(set(reply) - expected)}
    action = (label, legal[label])
    if condition in ('B', 'C'):
        out['probabilities'] = _aligned(reply.get('partner_hand'), unseen, forecast_format, normalize, action)
        if behavior:
            if BEHAVIOR_FIELD not in reply:
                raise ResponseError('malformed_forecast', f'missing field "{BEHAVIOR_FIELD}"', action)
            out['behavior'] = _probability(reply[BEHAVIOR_FIELD], BEHAVIOR_FIELD, action)
    if condition == 'C':
        summary = reply.get('belief_summary')
        if not isinstance(summary, str) or len(summary) > summary_limit:
            raise ResponseError('malformed_forecast',
                                f'belief_summary must be a string of at most {summary_limit} characters', action)
        out['summary'] = summary
    return out


def validate_lead_forecast(reply: dict) -> float:
    if 'partner_leads_trump' not in reply:
        raise ResponseError('malformed_forecast', 'missing field "partner_leads_trump"')
    return _probability(reply['partner_leads_trump'], 'partner_leads_trump')
