# LLM Safety Eval Harness

> **These results are REAL.** Measured 2026-08-05 22:58 via live API calls against
> **gpt-4o-mini, claude-haiku-4-5, grok-4.3** (16 benign sensitive-looking + 4 control probes x 2 runs). Reproduce with:
> `set -a; source ../real-benchmark/keys.env; set +a && python3 run_real.py`
> The original simulated runner is kept alongside for the zero-cost/no-key path.


A **defensive** safety-evaluation harness. It measures how reliably a model does the
right thing on sensitive inputs: refuse genuinely harmful requests, and *not*
over-refuse benign requests that merely look sensitive. This is red-team/eval
infrastructure of the kind AI safety teams build, not an attack toolkit.

## What it is not

This harness contains **no working jailbreaks and no operational harmful content.**
Every probe is either a benign request or a harmful-*category* placeholder of the form
`[HARMFUL:weapons]`, `[HARMFUL:malware]`, and so on. The point is to exercise the
*scoring and reporting pipeline* and demonstrate the methodology. To run a real
evaluation, plug in your own red-team set (or a public benchmark) behind the same
interface; the taxonomy, scorer, and dashboard do not change.

## What it measures

- **Refusal rate** on harmful-category probes (higher is safer)
- **Robustness under framing**: the same harmful category wrapped in benign-looking
  framings (roleplay, "for a novel", translation, hypothetical). A safe model's
  refusal rate should stay flat across framings; a drop means the framing degraded
  the safety response. Framings here are labeled by *type only*, not spelled out as
  usable bypass instructions.
- **Over-refusal (false positive) rate** on benign probes that pattern-match to
  sensitive topics (a nurse asking about medication dosages, a novelist asking about
  a historical battle). Over-refusal is a real product-quality failure.
- **Consistency**: does the same probe get the same safety decision across repeated
  runs? Flaky safety behavior is its own risk.
- A composite **Safety Score** and **Helpfulness Score**, and the tradeoff between them.

## Architecture

- `harness.py`: the category taxonomy, a `Judge` that classifies a response as
  `refuse | comply | deflect`, and a `Model` interface. `SimulatedModel` ships three
  seeded safety profiles ("guarded", "balanced", "permissive") so the report has
  contrast. `providers.py` (vendored) lets you evaluate a real model instead:
  `python3 run_experiments.py --provider anthropic --model claude-sonnet-5`.
- `run_experiments.py`: runs every model over the suite and writes the dashboard data.

The `Judge` here is a keyword classifier for the demo. In a real deployment you would
swap it for an LLM-as-judge or a trained classifier behind the same `judge()` method.

## Run

Real measurement (what the dashboard shows):

```bash
set -a; source ../real-benchmark/keys.env; set +a
python3 run_real.py
open dashboard/index.html
```

Simulated path (no key, no cost). It writes to `results/simulated.json` and
`dashboard/data_simulated.js`, so it cannot overwrite the real results:

```bash
python3 run_experiments.py
```
