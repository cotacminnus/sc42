"""Model transports: the real Pi CLI and an explicitly labelled test double.

PiBackend runs one fresh, tool-free Pi process per request with
PI_CODING_AGENT_DIR pointing at the repository's .pi-agent/ directory (Pi
0.87 reads models.json, auth.json and settings.json from there). Requests are
serialized with a lock for the single-GPU setup. Only the assistant's text
reply and token counts are kept; provider metadata and any thinking blocks are
discarded.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import tempfile
import threading
import time

TEST_DOUBLE_LABEL = 'test-double (deterministic fake; NOT a language model)'


class BackendError(RuntimeError):
    """Transport failure; kind is 'timeout' or 'provider_error'."""

    def __init__(self, kind: str, message: str, latency_s: float | None = None):
        super().__init__(message)
        self.kind = kind
        self.latency_s = latency_s


class SetupError(RuntimeError):
    """Pi, its configuration or the requested model cannot be resolved."""


@dataclass(frozen=True)
class Reply:
    text: str
    latency_s: float
    tokens: dict | None  # {'input', 'output', 'total'} or None when unavailable


def _tokens(usage) -> dict | None:
    if not isinstance(usage, dict):
        return None
    values = {'input': usage.get('input'), 'output': usage.get('output'),
              'cached': usage.get('cacheRead', 0), 'total': usage.get('totalTokens')}
    if not all(type(v) is int for v in values.values()) or values['total'] <= 0:
        return None  # Pi reports zeros when the provider returned no usage.
    # Ollama reuses a cached prompt prefix; Pi then reports only uncached prompt tokens as input.
    values['prompt'] = values['input'] + values['cached']
    return values


class PiBackend:
    label = 'pi'

    def __init__(self, *, agent_dir: Path, provider: str, model: str, timeout: float,
                 executable: str = 'pi'):
        self.agent_dir = Path(agent_dir).resolve()
        self.provider = provider
        self.model = model
        self.timeout = timeout
        self.executable = executable
        self._lock = threading.Lock()
        # Empty working directory: Pi injects its cwd into the system prompt, and
        # nothing from the repository may be discoverable from there.
        self._workdir = tempfile.mkdtemp(prefix='pi42-')

    def _env(self) -> dict:
        env = dict(os.environ)
        env['PI_CODING_AGENT_DIR'] = str(self.agent_dir)
        return env

    def _run(self, args, *, stdin='', timeout):
        return subprocess.run([self.executable, *args], input=stdin, capture_output=True, text=True,
                              timeout=timeout, env=self._env(), cwd=self._workdir, check=False)

    def preflight(self) -> dict:
        """Fail early, with an actionable message, before any match starts."""
        if shutil.which(self.executable) is None:
            raise SetupError(f'Pi executable {self.executable!r} not found on PATH. Install Pi '
                             '(npm install -g @earendil-works/pi-coding-agent) or set "pi-executable".')
        if not (self.agent_dir / 'models.json').is_file():
            raise SetupError(f'Pi configuration directory {self.agent_dir} has no models.json; '
                             'set "pi-agent-dir" to the repository .pi-agent/ directory.')
        try:
            version = self._run(['--version'], timeout=30).stdout.strip()
            listing = self._run(['--list-models', self.model], timeout=60)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise SetupError(f'Could not run Pi: {type(exc).__name__}') from None
        rows = [line.split() for line in listing.stdout.splitlines()[1:] if line.strip()]
        if not any(row[:2] == [self.provider, self.model] for row in rows):
            raise SetupError(
                f'Pi did not resolve model {self.provider}/{self.model} with '
                f'PI_CODING_AGENT_DIR={self.agent_dir}. Check that models.json in that directory '
                f'registers provider {self.provider!r} with model {self.model!r} '
                f'(`PI_CODING_AGENT_DIR={self.agent_dir} pi --list-models`).')
        return {'pi_version': version, 'agent_dir': str(self.agent_dir),
                'resolved_provider': self.provider, 'resolved_model': self.model,
                'resolved_by': 'pi --list-models with PI_CODING_AGENT_DIR'}

    def complete(self, system: str, user: str) -> Reply:
        args = ['--print', '--mode', 'json', '--no-session', '--no-tools', '--no-extensions',
                '--no-skills', '--no-prompt-templates', '--no-context-files', '--no-themes',
                '--no-approve', '--provider', self.provider, '--model', self.model,
                '--system-prompt', system]
        with self._lock:  # One request at a time on the shared endpoint.
            start = time.perf_counter()
            try:
                result = self._run(args, stdin=user, timeout=self.timeout)
            except subprocess.TimeoutExpired:
                raise BackendError('timeout', f'no reply within {self.timeout} s',
                                   time.perf_counter() - start) from None
            except OSError as exc:
                raise BackendError('provider_error', f'could not start Pi: {type(exc).__name__}',
                                   time.perf_counter() - start) from None
            latency = time.perf_counter() - start
        if result.returncode != 0:
            tail = (result.stderr.strip().splitlines() or [''])[-1][:200]
            raise BackendError('provider_error', f'Pi exited with status {result.returncode}: {tail}',
                               latency)
        message = None
        for line in result.stdout.splitlines():
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if (event.get('type') == 'message_end'
                    and event.get('message', {}).get('role') == 'assistant'):
                message = event['message']
        if message is None:
            raise BackendError('provider_error', 'Pi returned no assistant message', latency)
        if message.get('stopReason') in ('error', 'aborted'):
            detail = str(message.get('errorMessage', ''))[:200]
            raise BackendError('provider_error', f'provider stopped with {message["stopReason"]}: {detail}',
                               latency)
        if (message.get('provider'), message.get('model')) != (self.provider, self.model):
            raise BackendError('provider_error', 'Pi answered with a different provider/model', latency)
        text = ''.join(part.get('text', '') for part in message.get('content', [])
                       if isinstance(part, dict) and part.get('type') == 'text')
        return Reply(text, latency, _tokens(message.get('usage')))

    def warmup(self) -> float:
        """Load the model before timing starts; Ollama then keeps it resident between requests."""
        return self.complete('Reply with the single word ok.', 'ok').latency_s


class TestDoubleBackend:
    """Deterministic fake model for offline tests and dry integration runs.

    It reads the same user prompt a model would, picks a legal id by hashing the
    prompt, and returns exactly the required_fields: a uniform partner forecast,
    a hashed partner_next_trump probability and a numbered summary. faults maps
    a 0-based call index to 'illegal', 'malformed', 'bad_forecast', 'timeout'
    or 'provider_error' to exercise the failure paths.
    """
    label = TEST_DOUBLE_LABEL
    provider = 'test-double'
    model = 'test-double'

    def __init__(self, faults: dict[int, str] | None = None):
        self.faults = dict(faults or {})
        self.calls = 0
        self.requests: list[tuple[str, str]] = []

    def preflight(self) -> dict:
        return {'backend': self.label}

    def warmup(self) -> float:
        return 0.0

    def complete(self, system: str, user: str) -> Reply:
        index = self.calls
        self.calls += 1
        self.requests.append((system, user))
        fault = self.faults.get(index)
        if fault in ('timeout', 'provider_error'):
            raise BackendError(fault, f'injected {fault}', 0.0)
        body = json.loads(user)
        packet = body['decision_packet']
        rng = random.Random(hashlib.sha256(user.encode()).digest())
        if body.get('question') == 'partner_leads_trump':
            return Reply(json.dumps({'partner_leads_trump': round(rng.random(), 2)}), 0.0, None)
        legal = [action['id'] for action in packet['legal_actions']]
        fields = body.get('required_fields', ['action'])
        reply = {'action': 'not-a-legal-id' if fault == 'illegal' else rng.choice(legal)}
        if 'partner_hand' in fields:
            unseen = packet['unseen_dominoes']
            count = packet['dominoes_remaining'][f'seat{packet["partner_seat"]}']
            values = [round(count / len(unseen), 2)] * (len(unseen) - (fault == 'bad_forecast'))
            keyed = 'object with one entry' in system
            reply['partner_hand'] = dict(zip(unseen, values)) if keyed else values
        if 'partner_next_trump' in fields:
            reply['partner_next_trump'] = round(rng.random(), 2)
        if 'belief_summary' in fields:
            previous = body['previous_belief_summary']
            n = 1 if previous is None else int(previous.split('#')[1].split()[0]) + 1
            reply['belief_summary'] = f'note #{n} seat{packet["your_seat"]} deal{packet["deal_number"]}'
        text = 'this is not json' if fault == 'malformed' else json.dumps(reply)
        return Reply(text, 0.0, None)
