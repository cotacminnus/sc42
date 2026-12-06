# Pi-agent partner-modelling experiment

A standalone sidequest. Language-model players run through Pi
(`qwen2.5-coder:7b` via the repository's `.pi-agent/` configuration) and play
complete first-to-7-mark Texas 42 matches in the existing engine against fixed
simulator opponents.

**Research question (revised, prompt v3).** Does asking an LLM player to model
its partner explicitly improve its team's results? Explicit modelling means
forecasting the partner's hidden hand and the partner's next move, and in C also
keeping a private belief summary. The main comparison is a **focal Pi seat**
in condition A, B or C, partnered with the same fixed **HHH** heuristic teammate,
against the same HHH opposing pair. The teammate is identical across conditions,
so a difference between conditions comes from the focal seat's behaviour. A
second configuration repeats the comparison with a fixed **Pi-A** teammate. The
earlier symmetric design, two Pi teammates in the same condition, is still
available.

| Condition | The focal seat's reply on each non-forced decision | Carried between decisions |
| --- | --- | --- |
| **A**: action only | `action` | nothing |
| **B**: fresh partner model | `partner_hand` forecast, `partner_next_trump` (applicable plays), `action`, in one request | nothing (each forecast is discarded) |
| **C**: persistent partner model | as B, plus `belief_summary` | the seat's own summary, within the deal only |

**What is equal across conditions.** On a given snapshot, all three conditions
receive one identical seat-visible `decision_packet`, built once. It holds the
own hand, seat and partner, dealer, match score and target, earlier deal
results, the full auction, the contract and trump, completed tricks, the current
trick, public points, dominoes remaining per seat, the canonical ordered
`unseen_dominoes` list with `unseen_count`, and the legal actions. Only three
things differ: the treatment instructions in the system prompt, the
`required_fields` of the reply, and, in C only, the seat's own
`previous_belief_summary`. Before v3, A did not receive the unseen list. v3
removes that information confound.

A second, single-move experiment asks whether revealing the partner's
remaining hand improves the LLM's next move; see
[Partner-hand reveal experiment](#partner-hand-reveal-experiment).

This experiment is not part of `examples.run_pipeline`. It has its own entry
point, input directory (`experiments/pi_agents/inputs/`) and output root
(`experiments/pi_agents/outputs/`, git-ignored). It changes no shared code.

## Outcomes

- **Primary**, per complete match: (focal-team marks earned − opposing-team marks
  earned) / scored deals. Marks follow the engine's accounting. A point bid
  awards 1 mark and an N-mark bid awards N, credited to whichever team the
  engine scores. The denominator counts every deal that produced a hand result.
  This ruleset has no redeals (if three seats pass, the dealer must bid), so
  that is every completed deal. Each match weighs equally. Conditions are
  compared within matched seeds: the mean paired **B−A** and **C−B**
  difference (plus C−A), a 95% bootstrap interval over whole seed groups
  (`texas42.statistics.resample_groups`), and the number of complete pairs.
- **Secondary**: match win rate (same pairing); bid opportunities and calls;
  contract outcomes by bidder (focal, teammate, opponent) and bid level, with
  counts.
- **Beliefs**: partner-hand Brier score (primary), compared with a hand-size
  baseline; the partner-next-trump Brier score; coverage and failure counts.
  See [Analysis](#analysis).
- **Sensitivity**: the same paired comparison restricted to pairs in which
  neither match used the forecast fallback. The analysis also reports how many
  pairs remain and what share of the complete pairs they are.

## Inputs

| Input | Configuration | Matches |
| --- | --- | --- |
| `focal_hhh_pilot_5seed.json` | **Main pilot.** Focal Pi A/B/C + HHH teammate vs HHH, HHH; `rotate-focal` | 15 |
| `focal_hhh_full_50seed.json` | Same, 50 seeds | 150 |
| `focal_piA_pilot_5seed.json` | Same comparison with a fixed **Pi-A** teammate (same seeds and assignments) | 15 (+ teammate calls) |
| `symmetric_pilot_5seed.json` | Earlier symmetric design: A+A, B+B, C+C Pi teams; `balanced` | 15 |
| `symmetric_full_50seed.json` | Same, 50 seeds | 150 |
| `offline_test_double.json` | Offline plumbing check mirroring the main pilot, with the test double (not model results) | 6 |

All inputs use seeds starting at `20261205`. Seed *i* therefore has the same
deals, focal seat and dealer in every focal input, and the HHH and Pi-A runs
are comparable seed by seed.

## Commands

Run from the repository root. Data paths resolve from the package, so the
scripts also work from any directory by absolute path, for example
`python /path/to/sc42/experiments/pi_agents/run.py --input focal_hhh_pilot_5seed --dry-run`.

```bash
# Bundled inputs and the plan (no model calls)
python -m experiments.pi_agents.run --list-inputs
python -m experiments.pi_agents.run --input focal_hhh_pilot_5seed --dry-run

# Live smoke check: resolve Pi + model from .pi-agent/, then one real focal decision per condition (writes nothing)
python -m experiments.pi_agents.run --input focal_hhh_pilot_5seed --smoke-check

# Main pilot: focal Pi A/B/C + HHH teammate, 5 seeds, 15 matches
#   -> experiments/pi_agents/outputs/focal-hhh-pilot-5seed/
python -m experiments.pi_agents.run --input focal_hhh_pilot_5seed
# Resume after an interruption: completed matches are kept, a half-played match is replayed from its start
python -m experiments.pi_agents.run --input focal_hhh_pilot_5seed --resume
# ...also replay matches that ended incomplete (old records move to superseded/)
python -m experiments.pi_agents.run --input focal_hhh_pilot_5seed --resume --retry-incomplete
# Offline analysis (never contacts Pi); --target-seeds sets the runtime projection
python -m experiments.pi_agents.analyze experiments/pi_agents/outputs/focal-hhh-pilot-5seed --target-seeds 50

# Where two conditions diverged on an identical observation; one full decision; one deal
python -m experiments.pi_agents.replay experiments/pi_agents/outputs/focal-hhh-pilot-5seed --divergences --pair B,A
python -m experiments.pi_agents.replay experiments/pi_agents/outputs/focal-hhh-pilot-5seed --decision 'B+HHH-s20261205-f0-d0/deal01/002'
python -m experiments.pi_agents.replay experiments/pi_agents/outputs/focal-hhh-pilot-5seed --deal 'B+HHH-s20261205-f0-d0/deal01'

# Same comparison with a fixed Pi-A teammate -> experiments/pi_agents/outputs/focal-piA-pilot-5seed/
python -m experiments.pi_agents.run --input focal_piA_pilot_5seed
python -m experiments.pi_agents.analyze experiments/pi_agents/outputs/focal-piA-pilot-5seed

# 50-seed run, 150 matches -> experiments/pi_agents/outputs/focal-hhh-full-50seed/
python -m experiments.pi_agents.run --input focal_hhh_full_50seed
python -m experiments.pi_agents.run --input focal_hhh_full_50seed --resume
python -m experiments.pi_agents.analyze experiments/pi_agents/outputs/focal-hhh-full-50seed

# Earlier symmetric design -> experiments/pi_agents/outputs/symmetric-pilot-5seed/
python -m experiments.pi_agents.run --input symmetric_pilot_5seed

# Offline counterfactual: every focal-Pi "1 mark" contract replayed from the opening lead with HHH play in
# all seats -> experiments/pi_agents/outputs/focal-hhh-pilot-5seed-hhh-play-audit/ (contracts.csv, summary.md)
python -m experiments.pi_agents.hhh_play_audit experiments/pi_agents/outputs/focal-hhh-pilot-5seed

# Offline plumbing check with the test double (seconds; NOT model results)
python -m experiments.pi_agents.run --input offline_test_double --run-id offline-check-v3
python -m experiments.pi_agents.analyze experiments/pi_agents/outputs/offline-check-v3
python -m unittest tests.test_pi_agents -v
```

Other flags: `--run-id ID` and `--output-root DIR` override the input,
`--set KEY=VALUE` overrides one `args` entry (VALUE is parsed as JSON when
possible, for example `--set teammate=pi-A` or `--set 'conditions=["C"]'`), and
`--max-matches N` stops after N pending matches. A run directory that already
exists requires `--resume`. A different configuration, prompt version or packet
version is refused under the same run ID.

## Partner-hand reveal experiment

A second, independent experiment (`partner_reveal.py`). **Question:** does
revealing the partner's remaining hand to an LLM improve its next-move choice in
late-game Texas 42, when HHH controls every seat afterwards, the LLM's own
later turns included? **Primary result:** the change in the acting team's
deal-win rate caused by the reveal, paired on the same positions. Nothing here
trains anything.

**Design.**
1. *Held-out positions, frozen first.* Deal seed = `1_000_000_000 + i`
   (pilot), `2_000_000_000 + i` (evaluation) or `3_000_000_000 + i` (offline
   smoke), so the splits are disjoint by construction. HHH bids and plays each
   deal (the same `seeded_deal` generator as `examples.endgame_oracle`), and
   each deal gives at most one decision. Default rule: the **first** play
   decision with **2 or 3 tricks remaining** and **at least 2 legal moves**.
   *Tricks remaining* = 7 − completed tricks; the trick in progress counts
   (any play in trick 5 has 3 remaining, in trick 6 has 2). Under this default
   every selected decision is the **lead of trick 5**: a leader with three
   dominoes always has 2+ legal moves. To sample follows instead, use
   `--plays-in-trick 1 2 3` or `--pick random`. The manifest stores, per
   position, the deal seed, the number of engine actions before the decision,
   a state fingerprint (checked on every restore), role, legal moves and the
   counterbalanced condition order. It also records deals attempted, eligible
   positions and every exclusion with its reason, and a hash that `run` checks.
   It is written before any model call or move evaluation and is never
   overwritten.
2. *Two fresh-context prompts per position.* Both conditions use the same
   system prompt: the shared rules text (`prompts.GAME_RULES`), the
   win-this-deal-under-HHH task and a one-field reply `{"action": "<id>"}`.
   The user prompt is the seat-visible `decision_packet` from
   `packets.build_packet`: seats, dealer, auction, contract and trump,
   completed tricks, the current trick, the points each team has taken this
   deal, remaining counts, unseen dominoes, own hand and the legal moves in
   engine order. The match block is removed because the objective is this
   deal. The reveal packet adds exactly one key, `partner_remaining_hand`, the
   partner's actual remaining dominoes. Opponent hands, the deal seed,
   evaluator output and future plays are in neither prompt (tested). The model,
   settings and retry policy are the same in both conditions
   (`seats.bounded_attempts`, `--max-retries`, corrective feedback). A reply
   still invalid after the retries is recorded as a failure, never replaced by
   HHH or another move. The condition order per position is counterbalanced
   (balanced to ±1, seeded shuffle) and frozen in the manifest.
3. *Scoring on the actual deal.* After both calls, every legal move is scored:
   `belief.simulate` copies the restored decision state, forces the move and
   lets HHH finish the hand, each seat acting on its ordinary observation.
   A *win* means the engine awards the hand to the acting team: declarers make
   the bid, defenders set it. When both conditions choose the same move they
   share its outcome. The original state is checked unchanged.
4. *Report.* Over valid pairs it gives: ordinary and reveal win rates, the
   move-change rate, and both-win / helped (only reveal wins) / hurt (only
   ordinary wins) / both-lose counts. The **gain** is 100 × (helped − hurt) /
   valid pairs, in percentage points, with a 95% **Newcombe hybrid score**
   interval for paired proportions (Newcombe 1998, method 10, with its
   continuity-corrected φ; it reproduces the Fagerland et al. 2014 example)
   and the exact McNemar p-value. A sample with zero discordant pairs gives a
   gain of exactly 0 and an interval that reflects n only; a note says so, and
   another note flags n < 30. Also: role breakdown, failures by condition
   (kinds, first-attempt validity, retries) beside the valid-pair denominator,
   and paired coverage.
5. *Optional exact diagnostic* (`--diagnostic-cap`, `--no-diagnostic`). From
   the actor's information set, `belief.evaluate_play_moves` lists every
   feasible allocation exhaustively and gives aligned HHH outcomes per move.
   It reports:
   - the **best fixed move**'s win rate;
   - the **informed** win rate: allocations grouped by the partner's exact
     hand, the best move taken per group, groups weighted by allocation count;
   - their difference, the **value of perfect partner-hand information for an
     ideal chooser under the uniform-allocation model**;
   - each move's win rate within the actual partner hand's group.

   This is a model quantity, separate from the observed LLM gain on the actual
   deals. A position over the cap is still in the primary experiment; only its
   diagnostic is marked `skipped`.

**Commands.**
```bash
# Offline smoke test: scripted test double, NOT a language model (pipeline verification, ~30 s)
python -m experiments.pi_agents.partner_reveal select --split smoke --deals 12 \
    --output experiments/pi_agents/outputs/partner-reveal-smoke-manifest.json
python -m experiments.pi_agents.partner_reveal run --backend scripted \
    --manifest experiments/pi_agents/outputs/partner-reveal-smoke-manifest.json \
    --output-dir experiments/pi_agents/outputs/partner-reveal-smoke

# Frozen manifests (already committed; select refuses to overwrite a manifest)
python -m experiments.pi_agents.partner_reveal select --split pilot --deals 40 \
    --output experiments/pi_agents/manifests/partner_reveal_pilot.json
python -m experiments.pi_agents.partner_reveal select --split eval --deals 500 \
    --output experiments/pi_agents/manifests/partner_reveal_eval.json

# Small real-model pilot (Pi + .pi-agent/, about 5 minutes for 40 positions)
python -m experiments.pi_agents.partner_reveal run --backend pi --model qwen2.5-coder:7b \
    --manifest experiments/pi_agents/manifests/partner_reveal_pilot.json \
    --output-dir experiments/pi_agents/outputs/partner-reveal-pilot-qwen7b

# Held-out manifest actually run: one decision drawn uniformly from ALL eligible decisions of each deal
# (leads and follows). Fingerprint 3132decaf9886e24; 500 attempted, 500 eligible.
python -m experiments.pi_agents.partner_reveal select --split eval --deals 500 --pick random \
    --min-tricks-remaining 2 --max-tricks-remaining 3 --min-legal-moves 2 --plays-in-trick 0 1 2 3 \
    --output experiments/pi_agents/manifests/partner_reveal_eval_random.json
python -m experiments.pi_agents.partner_reveal run --backend pi --provider ollama --model qwen2.5-coder:7b \
    --pi-agent-dir .pi-agent --timeout 180 --max-retries 2 --diagnostic-cap 20000 \
    --manifest experiments/pi_agents/manifests/partner_reveal_eval_random.json \
    --output-dir experiments/pi_agents/outputs/partner-reveal-eval-random-qwen7b

# Held-out evaluation on the first-rule manifest (trick-5 leads only; not run).
# Rerunning the same command resumes: completed model calls are never repeated;
# changed settings are refused.
python -m experiments.pi_agents.partner_reveal run --backend pi --model qwen2.5-coder:7b \
    --manifest experiments/pi_agents/manifests/partner_reveal_eval.json \
    --output-dir experiments/pi_agents/outputs/partner-reveal-eval-qwen7b

# Print the summary of a run
python -m experiments.pi_agents.partner_reveal report experiments/pi_agents/outputs/partner-reveal-pilot-qwen7b
```

**Outputs** (in `--output-dir`):

| File | Contents |
| --- | --- |
| `run.json` | Settings (manifest hash, backend, model, prompt version and fingerprint, max retries), the Pi preflight, the system prompt |
| `calls.jsonl` | One line per (position, condition), appended as soon as the call completes: chosen label and action ID, status, failure kind, every attempt with its reply text, latency and feedback. This is the resume cache |
| `records.jsonl` | One line per position: deal seed, decision index, seat, role, bid, tricks remaining, legal moves, condition order, each condition's move, validity, attempts and outcome, `same_move`, every legal move's actual outcome, and the diagnostic |
| `summary.json`, `summary.md` | The aggregate report above. A non-Pi backend is labelled pipeline verification only |

The Pi integration exposes no seed or temperature, so provider defaults apply.
The model is not bit-for-bit reproducible, and the saved calls are what make
the aggregate reproducible.

## Files

| Path | Role |
| --- | --- |
| `run.py` | Entry point. Match driver over `texas42.episodes.EpisodeState`, seat roles, per-match atomic storage, resume, dry run, live smoke check. |
| `seats.py` | One Pi seat: the shared A/B/C decision interface, bounded retries with per-attempt validity, C's summary, the optional lead probe. |
| `packets.py` | The common seat-visible packet, readable action IDs (`pass`, `bid-31`, `bid-2-marks`, `trump-fives`, `trump-follow-me`, `6-4`) mapped to permanent engine action IDs, and the public applicability test for `partner_next_trump`. |
| `prompts.py` | Versioned rules prompt (`pi42-prompts-v3`), per-condition treatment instructions, `required_fields`, strict reply validation. |
| `backends.py` | `PiBackend` (Pi CLI) and `TestDoubleBackend` (deterministic fake, labelled in every output). |
| `config.py` | Input format, teammate parsing, defaults, seed schedule and seat/dealer assignment. |
| `analyze.py` | Offline summary of a run directory, v2 and v3 runs alike. |
| `replay.py` | Divergence finder, single-decision dump and deal replay. |
| `partner_reveal.py` | The [partner-hand reveal experiment](#partner-hand-reveal-experiment): position selection and manifests, the two prompts, resumable model calls, actual-deal scoring, paired statistics, exact diagnostic. |
| `manifests/` | Frozen partner-reveal manifests: `partner_reveal_pilot.json` (40 deals, first rule: trick-5 leads), `partner_reveal_eval.json` (500 deals, first rule; kept, not run) and `partner_reveal_eval_random.json` (500 deals, `--pick random`: leads and follows; the held-out run). Committed, never regenerated in place. |
| `hhh_play_audit.py` | Offline counterfactual for focal 1-mark contracts: reconstructs each deal, validates it against the log, then replays the play with HHH in all seats. |

Reused repository code:
- `EpisodeState`/`HandState` decide turn order, legality, forced passes, trick
  winners, contracts, marks, dealer rotation and match end.
- `legality.legal_action_ids` and `ACTION_REGISTRY` supply the legal choices.
- `arena.generate_schedule` precomputes deals.
- `agents.hybrid.variant_factory` builds variant opponents and teammates.
- `research.ppo.composition` (`resolve_policy_spec`, `CompositeAgentFactory`)
  builds frozen-policy teammates.
- `rules.trick_winner`/`trick_points`/`is_trump` label tricks and trumps.
- `statistics.resample_groups`/`percentile_interval` compute the paired
  bootstrap.

## Pi configuration

Pi 0.87.1 reads `models.json`, `auth.json` and `settings.json` from the
directory named by `PI_CODING_AGENT_DIR` (default `~/.pi/agent`). The backend
sets that variable to the resolved `pi-agent-dir` (default `<repo>/.pi-agent`)
for each Pi process. Without the variable, `pi --list-models` reports no models
on this machine; with it, Pi lists `ollama  qwen2.5-coder:7b`. The preflight
runs the same check and stops with an actionable message if Pi, `models.json`
or the model cannot be resolved. Every reply must also report the expected
provider and model.

Each request runs:

```text
PI_CODING_AGENT_DIR=<repo>/.pi-agent pi --print --mode json --no-session --no-tools --no-extensions \
  --no-skills --no-prompt-templates --no-context-files --no-themes --no-approve \
  --provider ollama --model qwen2.5-coder:7b --system-prompt <rules + treatment>   # request JSON on stdin
```

- Pi runs in an empty temporary working directory, because Pi includes its cwd
  in the system prompt.
- Requests are serialized by a lock (one GPU).
- A warm-up request loads the model before the first match.
- Only the assistant text and token counts are kept from a reply.
- `.pi-agent/` is only read, never written.
- The manifest records the Pi version and the resolved provider/model, never
  endpoints, keys or the raw `models.json`.

## Input format

The input follows `configs/pipelines/*.json` conventions: `schema_version`,
`name`, `description`, `output_root`, kebab-case argument names, `seed`,
`target-marks`, and policies named by their existing identifiers (`HHH`, `CHH`,
…). It differs from a pipeline input:
- it has `"experiment": "pi_agents"` and a single `args` object instead of
  `steps`;
- it has a `run_id`, and outputs go to `output_root/run_id`;
- the unit of work is a matched match seed.

`examples.run_pipeline` rejects these files, and this runner rejects pipeline
files. `schema_version` 2 adds `teammate`, `focal-seat`, `rotate-focal` and
`behavior-forecast`. Schema-1 files still parse as symmetric Pi teams with the
v1 defaults.

| Arg | Default | Meaning |
| --- | --- | --- |
| `conditions` | `["A","B","C"]` | Focal conditions played for every seed. |
| `teammate` | `pi-same` | `HHH` or another variant; `pi-A`/`pi-B`/`pi-C` (an independent Pi seat with that fixed condition and its own state); `pi-same` (symmetric Pi team, the earlier design); or a frozen policy `{"checkpoint": "runs/x/checkpoints/best.pt", "bid": "heuristic", "trump": "heuristic", "play": "neural"}` (strategies as in `evaluate_agent_vs_agent`, default `neural`; untrained neural phases are refused; needs the `rl` extra). |
| `opponents` | `HHH` | One variant for both opponent seats, or `X,Y` (lower seat first). |
| `seed`, `match-seeds` | `20261205`, `5` | Seed range `seed … seed+match-seeds-1`; or give `seed-list` instead. |
| `assignment` | `balanced` | See [Pairing](#pairing-assignment-and-reproducibility). `rotate-focal` in the focal inputs. |
| `focal-seat`, `pi-team`, `initial-shaker` | `null`, `0`, `0` | Used by `assignment: fixed`. |
| `target-marks` | `7` | Match target (any positive integer the engine accepts). |
| `behavior-forecast` | `true` | B/C gameplay field `partner_next_trump` on applicable plays. |
| `partner-lead-forecast` | `false` | Separate diagnostic probe (below): `true` (all conditions), `false`, or a list of conditions. |
| `backend` | `pi` | `pi`, or `test-double` (offline, labelled). |
| `provider`, `model` | `ollama`, `qwen2.5-coder:7b` | Must be registered in `pi-agent-dir`/`models.json`. |
| `pi-agent-dir` | `.pi-agent` | Relative to the repository root. |
| `request-timeout` | `180` | Seconds per request. |
| `max-retries` | `2` (inputs: `4`) | Extra attempts per decision, the same for every condition. |
| `summary-max-chars` | `400` | Condition C summary limit; a longer summary is a malformed forecast. |
| `forecast-format` | `array` (inputs: `keyed`) | Reply shape for B and C's hand forecast. It is stored as the same aligned array either way. |
| `forecast-failure` | `incomplete` (inputs: `keep-action`) | What happens when a forecast is still malformed after all retries. |

`request-timeout`, `pi-executable` and `warmup` are operational and may change
on `--resume`. Any other difference refuses to resume under the same run ID.

## Pairing, assignment and reproducibility

Match IDs:
- Focal configurations: `<condition>+<teammate>-s<seed>-f<focal seat>-d<initial dealer>`,
  for example `B+HHH-s20261206-f1-d0` or `C+piA-…`.
- Symmetric teams keep the earlier format, `<condition>-s<seed>-pi<team>-d<dealer>`.

For a seed, every condition shares the same:
- focal seat and teammate seat;
- initial dealer;
- opponent and teammate policies, each seeded from (match seed, role, seat);
- deal sequence, `generate_schedule(2*target-1, seed, shaker=dealer)`.

The deal sequence is computed before play, so model replies, retries and
diagnostics cannot change it. When conditions play different numbers of deals,
they share the deals both reached. Realized hands go to the referee file, and
`analyze` checks that every shared deal has the same hash in every condition
and that the seat assignment is identical. Matches run seed-major (A, B and C of
seed 1, then seed 2, …), so an interruption leaves whole matched groups.

Assignments:
- `rotate-focal`: the focal seat is `seed_index % 4` and the initial dealer
  `(seed_index // 4) % 4`. The focal seat's position relative to the dealer
  therefore takes all four values in every four consecutive seeds, and all 16
  seat and dealer combinations occur every 16 seeds. The five-seed pilot covers
  relative positions 0, 1, 2, 3, 3.
- `balanced` (symmetric design): the Pi team is `seed_index % 2` and the dealer
  `(seed_index // 2) % 4`.
- `fixed`: uses `focal-seat` (or `pi-team`) and `initial-shaker` for every seed.

Reproducibility:
- Seeded wherever the code allows: deals, seats, dealers, and every stochastic
  simulator policy. HHH is deterministic.
- Model sampling is not controlled: the current Pi integration exposes no seed
  or temperature, so the provider's defaults apply.
- Every decision is a fresh stateless request. The only model-generated text
  that persists is C's explicit seat-private summary, and only within a deal;
  the two teammates' states never mix.
- Recorded actions can be replayed exactly: `replay --deal`, or the referee
  hands plus `decisions.jsonl`. Re-running a seed regenerates the same deals and
  simulator moves, but not identical model outputs.

## Decisions, retries and the forecast fallback

- **Forced moves.** When the engine offers exactly one legal action, it is
  applied without a model call and logged as `forced`. The next request still
  shows it in the public history.
- **Validation order.** The action is checked first. A reply with an illegal
  action is `illegal_action` and never counts as a forecast failure.
  `malformed_forecast` (wrong keys or length, a value outside 0–1, a missing
  `partner_next_trump`, a missing or too-long summary) always comes with a legal
  action. Other failure classes: `malformed_response` (not one JSON object, or
  no `action`), `timeout` and `provider_error`.
- **Retries.** A retry is a fresh request that adds `previous_reply_rejected`,
  the referee's reason; the rejected reply is never included. Every attempt
  records its proposed action, whether that action was legal, whether the
  forecast was valid, the feedback it received, latency and tokens.
  - A decision adds `first_attempt` (action valid, forecast valid, error kind),
    `corrective_feedback_attempts`, `action_changed_after_retry` (only when the
    first attempt had a legal action) and `fallback_used`.
- **After all retries.** A failure never becomes a pass or a heuristic move. The
  match is saved as `incomplete` with the failing decision, and analysis lists
  it separately. Two consecutive matches that end in timeouts or provider errors
  stop the run; fix the backend, then use `--resume --retry-incomplete`.
- **Forecast fallback.** With `forecast-failure: keep-action`, the bundled
  inputs' setting, applies when no attempt was fully valid but at least one
  attempt's only defect was the forecast or summary. The decision then applies
  that attempt's legal action, using the latest such attempt (recorded in
  `fallback_attempt`), with `status: forecast_failed` and no forecast. In C the
  previous summary is kept. Such matches carry `forecast_failures_kept` and stay
  in the primary gameplay analysis; the fallback-free paired results are shown
  next to them.

## Forecasts

**Partner hand (B, C).** The model returns one probability per entry of the
packet's `unseen_dominoes`: every domino not in the actor's hand and not yet
played, in permanent-ID order (`0-0, 1-0, 1-1, 2-0, …`). With `keyed` it returns
`{"6-6": p, …}` with every unseen ID exactly once (`4-6` is accepted for `6-4`);
with `array` it returns an aligned list. Either way the forecast is stored as
`{"unseen": [...], "probabilities": [...], "decimals": 2, "format": ...}`,
rounded to two decimals in both conditions. The partner's actual hand at that
instant goes only to `referee.jsonl`.

**Partner's next move (B, C, in the gameplay reply).** `partner_next_trump` is
the probability that the next domino the partner plays in this deal is a trump
under the declared trump, as classified by `texas42.rules.is_trump` (doubles
trump: any double). It is required only on non-forced play decisions with a
declared trump while the partner still holds a domino; whether it applies is
decided from public state. It is not requested during bidding, trump
declaration, follow-me contracts (no trump class) or after the partner's last
domino. A never sees it. Its outcome is computed offline from the first later
play by that partner in the same deal (`target`). A forecast whose target never
happens (the match stopped mid-deal) is unresolved.

**Separate diagnostic probe** (`partner-lead-forecast`, off in every bundled
input). This is the v2 "will my partner lead trump" query: an isolated request
before the partner leads. It is labelled `diagnostic_probe` and counted
separately, and never enters the gameplay path.

Why the inputs use `keyed` + `keep-action`: measured live on this machine
(2026-12-05, prompt v2), 10 decisions per cell, up to 3 attempts each.

| Format | Cond. | Valid first try | Valid within 3 | s/call |
| --- | --- | --- | --- | --- |
| array | B | 0/10 | 9/10 | 2.3 |
| array | C | 2/10 | 7/10 | 2.9 |
| keyed | B | 6/10 | 10/10 | 4.0 |
| keyed | C | 5/10 | 8/10 | 4.5 |

## Outputs

```text
experiments/pi_agents/outputs/<run_id>/
├── manifest.json        sanitized config + compatibility hash, ruleset, prompt/packet versions and hash,
│                        teammate/opponent policies (frozen checkpoints with sha256), assignment scheme,
│                        seed schedule with seat roles, primary-outcome definition, reproducibility note,
│                        Pi version, git commit, sessions
├── matches/<match_id>/  written to <match_id>.partial/ and renamed when the match ends
│   ├── match.json       status, failure, focal/teammate seats, seat_roles, Pi conditions, focal_won,
│   │                    final marks (focal team, opponents), scored deals, net marks per scored deal,
│   │                    counts, wall time
│   ├── deals.jsonl      per deal: dealer, deal hash, contract, bidder seat role, points, made/set,
│   │                    focal_team_net_marks
│   ├── decisions.jsonl  every seat's decisions; Pi records add the request (packet), observation_key,
│   │                    required_fields, legal map, accepted action, forecast, behavior_forecast,
│   │                    summary in/out, retry fields, attempts with reply text, latency, tokens
│   └── referee.jsonl    REFEREE ONLY: realized hands; partner hand at each forecast
├── superseded/          earlier attempts of matches replayed with --retry-incomplete
└── analysis/summary.{json,md}   (a summary from an older analyzer version is kept as summary-analysis-vN.*)
```

Decision IDs are `<match_id>/dealNN/SSS`. Every decision record has `seat_role`
(`focal`, `teammate`, `opponent`) and `role` (`pi` or `policy`); Pi records also
have `pi_condition`. Token counts are `null` when the provider reports none.
`prompt` counts input plus cache-read tokens, because Ollama reuses the cached
rules prefix.

## Analysis

`analyze` reads only saved outputs. Decision-level metrics use the **treatment
seats**: the focal seat, or both seats of a symmetric Pi team. A Pi teammate
with a fixed condition is costed separately.

- **Matches**: finished, complete, incomplete (by failure kind), fallback
  matches, focal wins, win rate, scored deals, mean primary outcome, mean wall
  time.
- **Paired differences**: primary outcome and win rate, all complete pairs and
  fallback-free pairs (with coverage).
- **Bidding**: opportunities, bids when passing was allowed, dealer-must-bid
  opportunities and calls; contract success by bidder seat role and bid level.
- **Partner-hand forecasts**, by stage (`bid`, `trump`, `play-t1` … `play-t7`)
  and overall, over the same set of valid forecasts:
  - raw Brier (primary): the mean of (p − held)² over unseen dominoes within a
    decision, then over decisions;
  - the remaining-hand-size baseline, p = partner's remaining dominoes / unseen
    count, and skill relative to it;
  - signed hand-size error, Σp − partner's remaining count;
  - hand-size-adjusted Brier (secondary): Brier after the Euclidean projection
    of p onto {q ∈ [0,1]ⁿ : Σq = partner count}, i.e. q = clip(p − t, 0, 1),
    with t found deterministically by bisection. It keeps the ranking, removes
    the mass error, and is computed offline only;
  - within-decision pairwise ranking accuracy, held vs unheld (ties ½), with
    eligible decision and pair counts.

  Coverage lists valid forecasts, fallbacks without a forecast, and failed
  decisions separately.
- **Partner-next-trump forecasts**:
  - coverage over applicable requests and unresolved targets;
  - Brier over all forecasts with a realized partner play;
  - Brier over the latest forecast per target play (by the same seat);
  - **primary**: the latest per target on the referee-only eligible subset,
    where the partner's legal plays contained both a trump and a non-trump.

  Each comes with an in-sample constant-rate baseline.
- **Retries and validity**, per non-forced treatment decision: first attempt
  valid, invalid action, malformed forecast with a legal action, transport
  error, decisions with a retry, mean attempts, action changed after retry,
  fallback and failure rates.
- **Calls, latency and tokens** by condition, seat role and Pi condition
  (gameplay and probe counted separately).
- **Runtime estimate for `--target-seeds`**: seeds × the sum of the A, B and C
  mean measured match wall times for this run's configuration, with a
  calls × latency cross-check and per-condition decisions, calls and deals.
- **Pairing audit**.

### Runtime

The only live full match so far ran on 2026-12-05 (RTX 3060 Ti), with prompt v2
and the symmetric design: a C+C Pi team with two Pi seats. It took 776 s for 6
deals, 68 model decisions and 34 forced moves, using 175 gameplay calls (107
retries) and 20 probe calls. The fallback applied on 10 of 68 decisions. It is
preliminary. A focal-Pi + HHH match has one Pi seat per deal instead of two, and
A needs no forecast. Do not extrapolate the focal workload from that match:
estimate the 50-seed run from the pilot's own `analyze` runtime section.

## Historical runs (prompt v2)

Runs in `outputs/` made before this revision are `live-check-C-1match`,
`live-check-C-1match-v2`, `offline-test-double` and `offline-check`. They used
prompt v2, packet v1 and record schema 1: a symmetric Pi team, and A without
the unseen list. `analyze` and `replay` still read them. Missing quantities,
such as behaviour forecasts and per-attempt actions, are shown as unavailable.
They cannot be resumed with v3; resume refuses on `prompt_version`. Analyse each
run separately and never pool v2 and v3 runs.

## Limitations

- Earlier deals appear in the packet as public results (dealer, bidder, bid,
  trump, points, marks), not trick by trick. The current deal's auction,
  contract and tricks are complete.
- Ruleset `cadets_base_v1` has no special contracts. Declaration action IDs
  55–57 stay illegal, so no declaration labels are ever offered. If a future
  ruleset enables them, `packets.action_label` produces `declare-<name>`.
- `partner_next_trump` is undefined under follow-me and after the partner's
  last domino. The eligible subset depends on the partner's actual legal
  choices, which are known only to the referee.
- Five seeds give very wide intervals; the pilot is for timing and plumbing,
  not for conclusions.
- The test double only exercises plumbing. Every output it produces is labelled
  `test-double (deterministic fake; NOT a language model)`.
