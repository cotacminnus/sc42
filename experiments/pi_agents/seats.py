"""One Pi-controlled seat: a single decision interface for conditions A, B and C.

A seat owns only its own state: condition C's belief summary, which is reset at
every deal. Every request is a fresh model context built from the seat-visible
packet. Failures are never turned into passes or heuristic moves: after the
bounded retries the seat raises DecisionFailure and the runner stops the match.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .backends import BackendError
from .packets import normalize_action_id
from .prompts import (
    ResponseError, lead_forecast_system_prompt, parse_object, required_fields, system_prompt, user_prompt,
    validate_decision, validate_lead_forecast,
)


@dataclass
class Outcome:
    attempts: list = field(default_factory=list)
    result: dict | None = None


class DecisionFailure(RuntimeError):
    def __init__(self, kind: str, outcome: Outcome):
        super().__init__(f'decision failed after {len(outcome.attempts)} attempts: {kind}')
        self.kind = kind
        self.outcome = outcome


def bounded_attempts(backend, max_retries: int, system: str, build_user, validate, *,
                     keep_action: bool = False) -> Outcome:
    """Bounded retries in fresh contexts. Each attempt records the proposed action,
    whether it was legal, whether the forecast part was valid, and the corrective
    feedback it was given (None on the first attempt). Raises DecisionFailure
    after max_retries + 1 failed attempts; nothing is substituted, except the
    labelled keep_action fallback (the model's own legal action) described below."""
    outcome = Outcome()
    rejection = None
    rejected_action = None
    for attempt in range(1, max_retries + 2):
        user = build_user(rejection)
        record = {'attempt': attempt, 'status': 'ok', 'error_kind': None, 'error': None,
                  'feedback': rejection, 'action': None, 'action_legal': None, 'forecast_valid': None,
                  'latency_s': None, 'tokens': None, 'reply_text': None}
        try:
            reply = backend.complete(system, user)
            record.update(latency_s=reply.latency_s, tokens=reply.tokens, reply_text=reply.text)
            outcome.result = validate(parse_object(reply.text))
            record.update(action=outcome.result.get('label'), action_legal=True if 'label' in outcome.result
                          else None, forecast_valid=True if outcome.result.get('probabilities') is not None
                          else None)
            outcome.attempts.append(record)
            return outcome
        except BackendError as exc:
            record.update(status='failed', error_kind=exc.kind, error=str(exc), latency_s=exc.latency_s)
            rejection = None
        except ResponseError as exc:
            record.update(status='failed', error_kind=exc.kind, error=str(exc), action=exc.proposed)
            if exc.kind == 'illegal_action':
                record['action_legal'] = False
            elif exc.kind == 'malformed_forecast':
                record.update(action_legal=True, forecast_valid=False)
            rejection = f'{exc.kind}: {exc}'
            if exc.action is not None:
                rejected_action = (attempt, *exc.action)
        outcome.attempts.append(record)
    kind = outcome.attempts[-1]['error_kind']
    if keep_action and rejected_action is not None:
        # Labelled fallback: the model's own legal action from its latest reply whose only
        # defect was the forecast/summary; that decision has no forecast.
        attempt, label, action_id = rejected_action
        outcome.result = {'label': label, 'action_id': action_id, 'probabilities': None, 'behavior': None,
                          'summary': None, 'extra_keys': [], 'forecast_failed': True,
                          'fallback_attempt': attempt}
        return outcome
    raise DecisionFailure(kind, outcome)


class PiSeat:
    def __init__(self, seat: int, condition: str, backend, *, max_retries: int, summary_limit: int,
                 forecast_format: str = 'array', keep_action_on_forecast_failure: bool = False):
        if condition not in ('A', 'B', 'C'):
            raise ValueError(f'Unknown condition {condition!r}')
        self.seat = seat
        self.condition = condition
        self.backend = backend
        self.max_retries = max_retries
        self.summary_limit = summary_limit
        self.forecast_format = forecast_format
        self.keep_action = keep_action_on_forecast_failure
        self.summary: str | None = None  # Condition C only; private to this seat.
        self._system = system_prompt(condition, summary_limit=summary_limit, forecast_format=forecast_format)

    def new_deal(self) -> None:
        self.summary = None

    def _attempts(self, system, build_user, validate, *, keep_action=False) -> Outcome:
        return bounded_attempts(self.backend, self.max_retries, system, build_user, validate,
                                keep_action=keep_action)

    def decide(self, packet: dict, legal: dict[str, int], unseen: list[str], *, behavior: bool = False) -> Outcome:
        """One model request per attempt; returns the validated action (and forecast).

        packet is the shared seat-visible observation (identical across
        conditions). behavior asks B/C for partner_next_trump; A ignores it.
        """
        forecast = self.condition in ('B', 'C')
        behavior = behavior and forecast
        summary_in = self.summary
        fields = required_fields(self.condition, behavior=behavior)

        def build(rejection):
            return user_prompt(packet, fields=fields, previous_summary=summary_in,
                               include_summary=self.condition == 'C', rejection=rejection)

        def validate(reply):
            result = validate_decision(reply, condition=self.condition, legal=legal, unseen=unseen,
                                       summary_limit=self.summary_limit, normalize=normalize_action_id,
                                       forecast_format=self.forecast_format, behavior=behavior)
            result['forecast_failed'] = False
            return result

        outcome = self._attempts(self._system, build, validate, keep_action=forecast and self.keep_action)
        outcome.result['summary_in'] = summary_in
        outcome.result['required_fields'] = fields
        if self.condition == 'C':
            if outcome.result['forecast_failed']:
                outcome.result['summary'] = summary_in  # No valid replacement: the old summary stays.
            self.summary = outcome.result['summary']  # Replacement, not accumulation.
        return outcome

    def forecast_partner_lead(self, packet: dict) -> Outcome:
        """Isolated diagnostic probe; never changes this seat's summary or gameplay context."""
        include = self.condition == 'C'

        def build(rejection):
            return user_prompt(packet, fields=None, previous_summary=self.summary, include_summary=include,
                               rejection=rejection, question='partner_leads_trump')

        return self._attempts(lead_forecast_system_prompt(), build,
                              lambda reply: {'probability': validate_lead_forecast(reply)})


def retry_summary(attempts: list[dict], result: dict | None) -> dict:
    """Decision-level retry/validity facts derived from the attempt log."""
    first = attempts[0] if attempts else None
    accepted = result['label'] if result else None
    first_legal = first is not None and first.get('action_legal') is True
    return {
        'first_attempt': None if first is None else {
            'error_kind': first['error_kind'],
            'action_valid': first.get('action_legal') is True,
            'forecast_valid': first.get('forecast_valid'),
            'action': first.get('action')},
        'corrective_feedback_attempts': sum(a.get('feedback') is not None for a in attempts),
        'action_changed_after_retry': (accepted != first['action']) if (first_legal and len(attempts) > 1
                                                                        and accepted is not None) else None,
        'fallback_used': bool(result and result.get('forecast_failed')),
    }
