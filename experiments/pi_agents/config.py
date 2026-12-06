"""Experiment input files: format, validation, defaults and the match schedule.

The layout follows configs/pipelines/*.json (schema_version, name, description,
output_root, kebab-case args, policy variants such as "HHH"), but this is a
separate format with its own discovery directory and output root, and it is
deliberately rejected by examples.run_pipeline (it has no "steps").
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
import hashlib
import json
from pathlib import Path
import re

from texas42.agents.hybrid import VARIANTS
from texas42.rulesets import RULESET_ID

from .packets import PACKET_VERSION
from .prompts import CONDITIONS, FORECAST_FORMATS, PROMPT_VERSION, prompt_fingerprint

SCHEMA_VERSION = 2          # v2 adds teammate, focal-seat, rotate-focal and behavior-forecast.
SCHEMA_VERSIONS = (1, 2)    # v1 inputs (symmetric Pi teams) still parse with the v1 defaults below.
EXPERIMENT = 'pi_agents'
PACKAGE_DIR = Path(__file__).resolve().parent
REPOSITORY = PACKAGE_DIR.parents[1]
INPUT_DIR = PACKAGE_DIR / 'inputs'
DEFAULT_OUTPUT_ROOT = PACKAGE_DIR / 'outputs'
TOP_LEVEL = {'schema_version', 'experiment', 'name', 'description', 'run_id', 'output_root', 'args'}
RUN_ID = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_.-]*$')

DEFAULTS = {
    'conditions': ['A', 'B', 'C'],
    'seed': 20261205,          # First match seed of a contiguous range ...
    'match-seeds': 5,          # ... of this many seeds; or give "seed-list" instead.
    'seed-list': None,
    'assignment': 'balanced',  # "balanced" (legacy team rotation), "rotate-focal", or "fixed"
    'pi-team': 0,              # fixed assignment, legacy symmetric runs: Pi team 0 (seats 0 & 2) or 1
    'focal-seat': None,        # fixed assignment: the focal Pi seat 0-3 (default: pi-team)
    'initial-shaker': 0,
    'teammate': 'pi-same',     # pi-same | pi-A | pi-B | pi-C | a variant (HHH, ...) | {"checkpoint": ..., phases}
    'opponents': 'HHH',        # One variant for both opponent seats, or "X,Y" (lower seat first).
    'target-marks': 7,
    'backend': 'pi',           # or "test-double" (offline; clearly labelled)
    'provider': 'ollama',
    'model': 'qwen2.5-coder:7b',
    'pi-agent-dir': '.pi-agent',
    'pi-executable': 'pi',
    'request-timeout': 180,
    'max-retries': 2,
    'partner-lead-forecast': False,  # Separate diagnostic probe (v2 behaviour); off unless requested.
    'behavior-forecast': True,       # B/C gameplay field partner_next_trump on applicable plays.
    'summary-max-chars': 400,
    'forecast-format': 'array',        # or "keyed"; both are stored as the canonical aligned array
    'forecast-failure': 'incomplete',  # or "keep-action" (labelled; see README)
    'warmup': True,
}
V2_ARGS = {'teammate', 'focal-seat', 'behavior-forecast'}
# Operational settings that may change on --resume without changing results' meaning.
OPERATIONAL = {'request-timeout', 'pi-executable', 'warmup'}


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class Teammate:
    """Who sits opposite the focal Pi seat.

    kind 'pi': an independent Pi seat with its own condition (None = the focal
    condition, i.e. the legacy symmetric Pi team); 'variant': an existing
    texas42.agents.hybrid variant such as HHH; 'composite': an existing
    research.ppo.composition policy (frozen checkpoint phases, heuristic,
    random or PIMC), as in evaluate_agent_vs_agent's partner options.
    """
    kind: str
    condition: str | None = None
    variant: str | None = None
    policy: tuple = ()

    @property
    def same_pi(self) -> bool:
        return self.kind == 'pi' and self.condition is None

    def condition_for(self, focal: str) -> str | None:
        if self.kind != 'pi':
            return None
        return self.condition or focal

    @property
    def tag(self) -> str | None:
        """Match-id component; None keeps the legacy symmetric id format."""
        if self.same_pi:
            return None
        if self.kind == 'pi':
            return f'pi{self.condition}'
        if self.kind == 'variant':
            return self.variant
        digest = hashlib.sha256(json.dumps(self.policy).encode()).hexdigest()[:8]
        return f'policy{digest}'

    def describe(self) -> dict:
        if self.kind == 'pi':
            return {'kind': 'pi', 'condition': self.condition or 'same as focal'}
        if self.kind == 'variant':
            return {'kind': 'variant', 'variant': self.variant,
                    'phases': dict(zip(('bid', 'trump', 'play'), VARIANTS[self.variant]))}
        return {'kind': 'composite', **dict(self.policy)}

    def composite_spec(self):
        """research.ppo.composition.CompositePolicySpec (checkpoint identity includes its sha256)."""
        from research.ppo.composition import resolve_policy_spec
        options = dict(self.policy)
        checkpoint = options.get('checkpoint')
        return resolve_policy_spec('teammate', tuple(options[p] for p in ('bid', 'trump', 'play')),
                                   checkpoint=repository_path(checkpoint) if checkpoint else None)


COMPOSITE_KEYS = ('checkpoint', 'bid', 'trump', 'play')


def parse_teammate(value) -> Teammate:
    if value == 'pi-same':
        return Teammate('pi')
    if isinstance(value, str) and value.startswith('pi-') and value[3:] in CONDITIONS:
        return Teammate('pi', condition=value[3:])
    if isinstance(value, str) and value in VARIANTS:
        return Teammate('variant', variant=value)
    if isinstance(value, dict):
        unknown = set(value) - set(COMPOSITE_KEYS)
        if unknown:
            raise ConfigError(f'teammate policy has unknown keys {sorted(unknown)}; allowed: {COMPOSITE_KEYS}')
        options = {'checkpoint': value.get('checkpoint')}
        for phase in ('bid', 'trump', 'play'):
            options[phase] = value.get(phase, 'neural')
        if options['checkpoint'] is not None and not isinstance(options['checkpoint'], str):
            raise ConfigError('teammate checkpoint must be a path string')
        return Teammate('composite', policy=tuple(options.items()))
    raise ConfigError('teammate must be "pi-same", "pi-A", "pi-B", "pi-C", a variant from '
                      f'{", ".join(VARIANTS)}, or {{"checkpoint": PATH, "bid": .., "trump": .., "play": ..}}')


@dataclass(frozen=True)
class MatchSpec:
    condition: str          # The focal seat's condition (the treatment).
    seed_index: int
    seed: int
    focal_seat: int
    initial_shaker: int
    teammate: Teammate = Teammate('pi')

    @property
    def match_id(self) -> str:
        if self.teammate.same_pi:  # Legacy format, unchanged for symmetric Pi teams.
            return f'{self.condition}-s{self.seed}-pi{self.focal_team}-d{self.initial_shaker}'
        return f'{self.condition}+{self.teammate.tag}-s{self.seed}-f{self.focal_seat}-d{self.initial_shaker}'

    @property
    def focal_team(self) -> int:
        return self.focal_seat % 2

    @property
    def pi_team(self) -> int:  # Legacy name.
        return self.focal_team

    @property
    def teammate_seat(self) -> int:
        return (self.focal_seat + 2) % 4

    @property
    def team_seats(self) -> tuple[int, int]:
        return tuple(sorted((self.focal_seat, self.teammate_seat)))

    @property
    def pi_conditions(self) -> dict[int, str]:
        """Pi-controlled seats and each seat's own condition."""
        out = {self.focal_seat: self.condition}
        if self.teammate.kind == 'pi':
            out[self.teammate_seat] = self.teammate.condition_for(self.condition)
        return dict(sorted(out.items()))

    @property
    def pi_seats(self) -> tuple[int, ...]:
        return tuple(self.pi_conditions)

    @property
    def treatment_seats(self) -> tuple[int, ...]:
        """Seats whose decisions measure the condition: both seats of a symmetric
        Pi team, otherwise the focal seat only."""
        return self.team_seats if self.teammate.same_pi else (self.focal_seat,)

    def seat_roles(self, opponents: tuple[str, str]) -> dict[str, dict]:
        roles = {}
        opponent_seats = [s for s in range(4) if s % 2 != self.focal_team]
        for seat in range(4):
            if seat == self.focal_seat:
                roles[str(seat)] = {'role': 'focal', 'controller': 'pi', 'condition': self.condition}
            elif seat == self.teammate_seat:
                if self.teammate.kind == 'pi':
                    roles[str(seat)] = {'role': 'teammate', 'controller': 'pi',
                                        'condition': self.teammate.condition_for(self.condition)}
                else:
                    roles[str(seat)] = {'role': 'teammate', 'controller': 'policy',
                                        'policy': self.teammate.tag if self.teammate.kind == 'composite'
                                        else self.teammate.variant}
            else:
                roles[str(seat)] = {'role': 'opponent', 'controller': 'policy',
                                    'policy': opponents[opponent_seats.index(seat)]}
        return roles


@dataclass(frozen=True)
class Experiment:
    name: str
    description: str
    run_id: str
    output_root: Path
    args: dict
    source: Path | None

    @property
    def run_dir(self) -> Path:
        return self.output_root / self.run_id

    @property
    def seeds(self) -> list[int]:
        if self.args['seed-list'] is not None:
            return list(self.args['seed-list'])
        return list(range(self.args['seed'], self.args['seed'] + self.args['match-seeds']))

    @cached_property
    def teammate(self) -> Teammate:
        return parse_teammate(self.args['teammate'])

    def assignment(self, index: int) -> tuple[int, int]:
        """(focal_seat, initial_shaker), identical for every condition of a seed.

        balanced     legacy: Pi team index % 2 (focal = its lower seat), dealer
                     (index // 2) % 4; all 8 team/dealer combinations every 8 seeds.
        rotate-focal focal seat index % 4, dealer (index // 4) % 4: the focal
                     seat's position relative to the dealer takes all four values
                     in every 4 consecutive seeds; all 16 combinations every 16.
        fixed        focal-seat (or pi-team) and initial-shaker for every seed.
        A symmetric Pi team (teammate pi-same) uses the lower seat as focal.
        """
        scheme = self.args['assignment']
        if scheme == 'fixed':
            focal = self.args['focal-seat'] if self.args['focal-seat'] is not None else self.args['pi-team']
            focal, shaker = focal, self.args['initial-shaker']
        elif scheme == 'rotate-focal':
            focal, shaker = index % 4, (index // 4) % 4
        else:
            focal, shaker = index % 2, (index // 2) % 4
        return (focal % 2 if self.teammate.same_pi else focal), shaker

    def schedule(self) -> list[MatchSpec]:
        """Seed-major order, so an interrupted run leaves whole matched groups."""
        specs = []
        for index, seed in enumerate(self.seeds):
            focal, shaker = self.assignment(index)
            specs.extend(MatchSpec(c, index, seed, focal, shaker, self.teammate) for c in self.args['conditions'])
        return specs

    def opponent_variants(self) -> tuple[str, str]:
        names = self.args['opponents'].split(',')
        return (names[0], names[-1])

    @property
    def lead_forecast_conditions(self) -> tuple[str, ...]:
        value = self.args['partner-lead-forecast']
        if value is True:
            return tuple(self.args['conditions'])
        return tuple(value or ())

    @cached_property
    def teammate_policy(self) -> dict | None:
        """Resolved composite teammate (checkpoint path and sha256), else None."""
        if self.teammate.kind != 'composite':
            return None
        return self.teammate.composite_spec().to_dict()

    def compatibility(self) -> dict:
        """Everything that defines comparable results; resume refuses any difference."""
        out = {'experiment': EXPERIMENT, 'name': self.name, 'ruleset_id': RULESET_ID,
               'prompt_version': PROMPT_VERSION, 'packet_version': PACKET_VERSION,
               'prompt_sha256': prompt_fingerprint(self.args['summary-max-chars'], self.args['forecast-format']),
               'args': {k: v for k, v in self.args.items() if k not in OPERATIONAL}}
        if self.teammate_policy is not None:
            out['teammate_policy'] = self.teammate_policy
        return out

    def compatibility_hash(self) -> str:
        text = json.dumps(self.compatibility(), sort_keys=True, separators=(',', ':'))
        return hashlib.sha256(text.encode()).hexdigest()


def repository_path(value) -> Path:
    path = Path(value)
    return (path if path.is_absolute() else REPOSITORY / path).resolve()


def resolve_input(value: str | Path) -> Path:
    """A path, or a bare name looked up in experiments/pi_agents/inputs/."""
    path = Path(value)
    candidates = [path] if path.suffix else [path, path.with_suffix('.json')]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
        if not candidate.is_absolute() and (INPUT_DIR / candidate).is_file():
            return (INPUT_DIR / candidate).resolve()
    raise ConfigError(f'Input {value!r} not found (looked in the current directory and {INPUT_DIR})')


def list_inputs() -> list[Path]:
    return sorted(INPUT_DIR.glob('*.json'))


def parse_override(text: str) -> tuple[str, object]:
    if '=' not in text:
        raise ConfigError(f'--set expects KEY=VALUE, got {text!r}')
    key, raw = text.split('=', 1)
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        value = raw
    return key.strip(), value


def load(path, *, overrides=(), run_id=None, output_root=None) -> Experiment:
    path = Path(path)
    try:
        config = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigError(f'Cannot read experiment input {path}: {exc}') from exc
    return parse(config, source=path, overrides=overrides, run_id=run_id, output_root=output_root)


def _int(value, name, low=None):
    if type(value) is not int or (low is not None and value < low):
        raise ConfigError(f'{name} must be an integer' + (f' >= {low}' if low is not None else ''))
    return value


def parse(config, *, source=None, overrides=(), run_id=None, output_root=None) -> Experiment:
    if not isinstance(config, dict):
        raise ConfigError('An experiment input must be a JSON object')
    unknown = set(config) - TOP_LEVEL
    if unknown:
        raise ConfigError(f'Unknown top-level fields: {", ".join(sorted(unknown))}')
    if config.get('schema_version') not in SCHEMA_VERSIONS:
        raise ConfigError(f'schema_version must be one of {SCHEMA_VERSIONS}')
    if config.get('experiment') != EXPERIMENT:
        raise ConfigError(f'"experiment" must be {EXPERIMENT!r}')
    name = config.get('name')
    if not isinstance(name, str) or not name.strip():
        raise ConfigError('name must be a nonempty string')
    raw_args = config.get('args', {})
    if not isinstance(raw_args, dict):
        raise ConfigError('args must be a JSON object')
    args = dict(DEFAULTS)
    for key, value in [*raw_args.items(), *overrides]:
        if key not in DEFAULTS:
            raise ConfigError(f'Unknown argument {key!r}; allowed: {", ".join(DEFAULTS)}')
        args[key] = value
    if 'seed-list' in raw_args and ('seed' in raw_args or 'match-seeds' in raw_args):
        raise ConfigError('Give either seed-list or seed/match-seeds, not both')
    if config['schema_version'] == 1:
        new = sorted(k for k, _ in [*raw_args.items(), *overrides] if k in V2_ARGS)
        if new:
            raise ConfigError(f'{", ".join(new)} need schema_version 2')
        if 'partner-lead-forecast' not in raw_args:
            args['partner-lead-forecast'] = True  # The v1 default.
    _validate(args)
    run_id = run_id or config.get('run_id') or name
    if not isinstance(run_id, str) or not RUN_ID.match(run_id):
        raise ConfigError(f'run_id must match {RUN_ID.pattern}')
    root = repository_path(output_root or config.get('output_root') or DEFAULT_OUTPUT_ROOT)
    return Experiment(name, config.get('description', ''), run_id, root, args,
                      Path(source).resolve() if source else None)


def _validate(args):
    conditions = args['conditions']
    if (not isinstance(conditions, list) or not conditions or len(set(conditions)) != len(conditions)
            or any(c not in CONDITIONS for c in conditions)):
        raise ConfigError(f'conditions must be a nonempty list of distinct values from {CONDITIONS}')
    if args['seed-list'] is not None:
        seeds = args['seed-list']
        if (not isinstance(seeds, list) or not seeds or len(set(seeds)) != len(seeds)
                or any(type(s) is not int or s < 0 for s in seeds)):
            raise ConfigError('seed-list must be a nonempty list of distinct nonnegative integers')
    else:
        _int(args['seed'], 'seed', 0)
        _int(args['match-seeds'], 'match-seeds', 1)
    if args['assignment'] not in ('balanced', 'rotate-focal', 'fixed'):
        raise ConfigError('assignment must be "balanced", "rotate-focal" or "fixed"')
    if _int(args['pi-team'], 'pi-team') not in (0, 1):
        raise ConfigError('pi-team must be 0 (seats 0 & 2) or 1 (seats 1 & 3)')
    if args['focal-seat'] is not None and _int(args['focal-seat'], 'focal-seat') not in range(4):
        raise ConfigError('focal-seat must be a seat 0-3')
    teammate = parse_teammate(args['teammate'])
    if teammate.kind == 'composite':
        try:
            teammate.composite_spec()
        except OSError as exc:
            raise ConfigError(f'teammate checkpoint cannot be read: {exc}') from None
        except ValueError as exc:
            raise ConfigError(f'teammate policy: {exc}') from None
    if type(args['behavior-forecast']) is not bool:
        raise ConfigError('behavior-forecast must be true or false')
    if _int(args['initial-shaker'], 'initial-shaker') not in range(4):
        raise ConfigError('initial-shaker must be a seat 0-3')
    names = args['opponents'].split(',') if isinstance(args['opponents'], str) else []
    if not 1 <= len(names) <= 2 or any(n not in VARIANTS for n in names):
        raise ConfigError(f'opponents must be one or two comma-separated variants from {", ".join(VARIANTS)}')
    _int(args['target-marks'], 'target-marks', 1)
    if args['backend'] not in ('pi', 'test-double'):
        raise ConfigError('backend must be "pi" or "test-double"')
    for key in ('provider', 'model', 'pi-agent-dir', 'pi-executable'):
        if not isinstance(args[key], str) or not args[key]:
            raise ConfigError(f'{key} must be a nonempty string')
    timeout = args['request-timeout']
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0:
        raise ConfigError('request-timeout must be a positive number of seconds')
    _int(args['max-retries'], 'max-retries', 0)
    if args['max-retries'] > 10:
        raise ConfigError('max-retries must be at most 10')
    lead = args['partner-lead-forecast']
    if not (type(lead) is bool or isinstance(lead, list)
            and all(c in conditions for c in lead)):
        raise ConfigError('partner-lead-forecast must be true, false, or a list of selected conditions')
    _int(args['summary-max-chars'], 'summary-max-chars', 50)
    if args['forecast-format'] not in FORECAST_FORMATS:
        raise ConfigError(f'forecast-format must be one of {", ".join(FORECAST_FORMATS)}')
    if args['forecast-failure'] not in ('incomplete', 'keep-action'):
        raise ConfigError('forecast-failure must be "incomplete" or "keep-action"')
    if type(args['warmup']) is not bool:
        raise ConfigError('warmup must be true or false')
