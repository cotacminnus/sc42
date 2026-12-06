"""Seat-visible decision packets and readable model-facing action IDs.

Everything here is derived from one engine decision view (BidView, TrumpView or
PlayView), which already holds only the acting seat's own hand plus public
state. Legality comes from texas42.legality and trick results from
texas42.rules; nothing here re-implements a rule. Hidden hands, deal seeds and
other seats' model output never reach these functions.
"""
from __future__ import annotations

import hashlib
import json

from texas42.actions import ACTION_REGISTRY, PLAY_ACTIONS
from texas42.legality import legal_action_ids
from texas42.models import DOUBLE_TRUMP, Bid, ContractDeclaration, Domino, trump_name
from texas42.players import BidView, PlayView, TrumpView
from texas42.rules import trick_points, trick_winner

PACKET_VERSION = 2  # v2: unseen_dominoes/unseen_count are part of every condition's packet.
_TRUMP_IDS = ('blanks', 'ones', 'twos', 'threes', 'fours', 'fives', 'sixes')


def domino_label(domino: Domino | int) -> str:
    domino = PLAY_ACTIONS[domino] if isinstance(domino, int) else domino
    return f'{domino.high}-{domino.low}'


def bid_text(bid: Bid | None) -> str:
    if bid is None:
        return 'pass'
    if bid.points is not None:
        return f'{bid.points} points'
    return f'{bid.marks} mark{"s" if bid.marks != 1 else ""} (all 42 points)'


def trump_label(trump) -> str:
    if trump is None:
        return 'follow-me'
    if trump == DOUBLE_TRUMP:
        return 'doubles'
    return _TRUMP_IDS[trump]


def action_label(action_id: int) -> tuple[str, str]:
    """Stable (model-facing id, meaning) for one permanent engine action ID."""
    entry = ACTION_REGISTRY[action_id]
    value = entry.value
    if entry.phase == 'play':
        return domino_label(value), f'play {value}'
    if entry.phase == 'bid':
        if value is None:
            return 'pass', 'pass'
        if isinstance(value, Bid):
            if value.points is not None:
                return f'bid-{value.points}', f'bid {bid_text(value)}'
            return (f'bid-{value.marks}-mark{"s" if value.marks != 1 else ""}',
                    f'bid {bid_text(value)}')
        if isinstance(value, ContractDeclaration):  # Future rulesets; IDs 55-57 are illegal today.
            return f'declare-{value.name}', f'declare {value.name}'
    if entry.phase == 'trump':
        return f'trump-{trump_label(value)}', f'name trump: {trump_name(value)}'
    return entry.key, entry.key


def legal_actions(view) -> dict[str, int]:
    """Readable id -> engine action ID for exactly the engine's legal choices."""
    mapping = {}
    for action_id in legal_action_ids(view):
        label, _ = action_label(action_id)
        if label in mapping:
            raise ValueError(f'Ambiguous model-facing action id {label!r}')
        mapping[label] = action_id
    return mapping


def normalize_action_id(text: str) -> str:
    """Case/space-insensitive; a domino may be written low-high ("4-6")."""
    value = text.strip().lower().replace(' ', '').strip('[]').replace('|', '-')
    parts = value.split('-')
    if len(parts) == 2 and all(p.isdigit() and len(p) == 1 for p in parts):
        high, low = sorted(map(int, parts), reverse=True)
        return f'{high}-{low}'
    return value


def _plays(trick) -> list[dict]:
    return [{'seat': seat, 'domino': domino_label(domino)} for seat, domino in trick]


def played_dominoes(view) -> tuple[Domino, ...]:
    if not isinstance(view, PlayView):
        return ()
    return tuple(d for trick in (*view.completed_tricks, view.trick) for _, d in trick)


def unseen_dominoes(view) -> list[str]:
    """Canonical (permanent-ID order) dominoes not in the actor's hand and not yet played."""
    known = {d.id for d in view.hand} | {d.id for d in played_dominoes(view)}
    return [domino_label(i) for i in range(28) if i not in known]


def remaining_counts(view) -> dict[str, int]:
    played = [0] * 4
    if isinstance(view, PlayView):
        for trick in (*view.completed_tricks, view.trick):
            for seat, _ in trick:
                played[seat] += 1
    return {f'seat{seat}': 7 - played[seat] for seat in range(4)}


def behavior_forecast_applicable(view) -> bool:
    """Whether "partner's next domino is trump" is a meaningful public question here.

    Only on play decisions under a declared trump (not follow-me) while the
    partner still holds a domino; derived from public state only.
    """
    if not isinstance(view, PlayView) or view.trump is None:
        return False
    return remaining_counts(view)[f'seat{(view.seat + 2) % 4}'] > 0


def build_packet(view, *, dealer: int, deal_number: int, previous_deals: list[dict],
                 include_legal: bool = True) -> dict:
    """The complete seat-visible observation, built once and shared by every condition.

    previous_deals holds public results of earlier deals in absolute seats
    (see runner.public_deal_result); they are re-expressed from this seat's side.
    """
    if not isinstance(view, (BidView, TrumpView, PlayView)):
        raise TypeError('Expected an engine decision view')
    seat = view.seat
    team = seat % 2
    phase = 'bid' if isinstance(view, BidView) else 'trump' if isinstance(view, TrumpView) else 'play'
    packet = {
        'packet_version': PACKET_VERSION,
        'deal_number': deal_number,
        'phase': phase,
        'your_seat': seat,
        'partner_seat': (seat + 2) % 4,
        'opponent_seats': sorted(((seat + 1) % 4, (seat + 3) % 4)),
        'dealer': dealer,
        'match': {
            'target_marks': view.target_marks,
            'your_team_marks': view.match_marks[team],
            'opponent_marks': view.match_marks[1 - team],
            'previous_deals': [_deal_from_side(result, team) for result in previous_deals],
        },
        'your_hand': [domino_label(d) for d in sorted(view.hand, reverse=True)],
        'auction': [{'seat': s, 'call': action_label(ACTION_REGISTRY.encode('bid', call))[0]}
                    for s, call in view.bid_history],
    }
    if isinstance(view, BidView):
        packet['high_bid'] = (None if view.current_bid is None else
                              {'seat': view.current_bidder, 'bid': bid_text(view.current_bid)})
        packet['dealer_must_bid'] = view.forced
    contract = view.contract
    packet['contract'] = None if contract is None else {
        'bidder': contract.bidder, 'bid': bid_text(contract.bid),
        'points_needed': contract.bid.target_points,
        'trump': trump_label(view.trump) if isinstance(view, PlayView) else None,
    }
    if isinstance(view, PlayView):
        packet['completed_tricks'] = [
            {'number': n, 'plays': _plays(trick), 'winner': trick_winner(trick, view.trump),
             'points': trick_points(trick)}
            for n, trick in enumerate(view.completed_tricks, start=1)]
        packet['current_trick'] = _plays(view.trick)
        packet['trick_number'] = len(view.completed_tricks) + 1
        packet['hand_points'] = {'your_team': view.team_points[team],
                                 'opponents': view.team_points[1 - team]}
    packet['dominoes_remaining'] = remaining_counts(view)
    unseen = unseen_dominoes(view)
    packet['unseen_dominoes'] = unseen
    packet['unseen_count'] = len(unseen)
    if include_legal:
        packet['legal_actions'] = [{'id': label, 'meaning': action_label(action_id)[1]}
                                   for label, action_id in legal_actions(view).items()]
    return packet


def _deal_from_side(result: dict, team: int) -> dict:
    bidding_team = result['bidder'] % 2
    return {
        'deal': result['deal'], 'dealer': result['dealer'], 'bidder': result['bidder'],
        'bid': result['bid'], 'trump': result['trump'],
        'bidding_team': 'yours' if bidding_team == team else 'opponents',
        'bidding_team_points': result['team_points'][bidding_team],
        'made': result['scoring_team'] == bidding_team,
        'marks_awarded': result['marks_awarded'],
        'marks_to': 'your team' if result['scoring_team'] == team else 'opponents',
    }


def observation_key(packet: dict) -> str:
    """Fingerprint of the shared observation, used to align conditions offline."""
    return hashlib.sha256(json.dumps(packet, sort_keys=True, separators=(',', ':')).encode()).hexdigest()[:16]
