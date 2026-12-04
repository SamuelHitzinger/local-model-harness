# Evals: methodology

`lmh eval` measures whether a harness change (prompt, tool strategy, grammar,
verification, a new model, ...) actually helps. Small local models are noisy and it
is easy to "improve" a score by tuning on the very cases that measure it, so this
page sets the rules: what each set is for, how to run comparisons, and how to read
the numbers.

## Two kinds of cases

| Set | Where | Use it for | Don't |
|---|---|---|---|
| **Dev** (`dev` suite) | `harness/src/lmh/evals/cases.py`, ~44 realistic tasks (tools, research, files, memory, ...) | Debugging, iterating, regression checks. Read failures, fix things. | Claim a change *generalises* because dev went up. We tune on it. |
| **Held-out** (`gsm8k`, `mgsm`, `ifeval`, `bfcl` suites) | Public benchmarks, loaded by `lmh.evals.bench` | Deciding whether a change generalises, before keeping it. | Look at individual held-out failures and tune against them. |

Rules for held-out results:

1. **Never tune on held-out items.** Look at aggregate numbers only. If you must
   read failures to understand a regression, do it on a *different* sample
   (`--sample-seed 1`) and treat that sample as burnt (dev) from then on.
2. **Nothing item- or model-specific.** No prompt tweaks, parsers or checks that
   exist because of one benchmark item or one model's quirk. Grading is fixed per
   benchmark and documented in each loader's docstring.
3. **Fix the sample, vary the seed.** Keep `--sample-seed` the same for every run
   you compare (default 0), so both runs see the same items. Use `--repeat` with
   seeds to measure sampling noise.
4. **Report paired differences with confidence intervals**, not two pass rates.
   "B−A = +4.0 points [−1.5, +9.5]" is a result; "71% vs 67%" is not.
5. **Pin data.** Every benchmark is pinned to a Hugging Face revision (GSM8K, which
   is parquet-only upstream, by a sha256 of its rows). Changing a pin changes the
   benchmark: note it, and don't compare results across pins.

## Running

```bash
lmh eval bench                                # benchmarks, pinned revisions, cache status
lmh eval bench --fetch                        # download + verify everything (~2 MB)

# dev set (default when no --bench is given)
lmh eval run -m apertus-8b --label base

# held-out samples: name[.subset,...][:n]
lmh eval run -m apertus-8b --bench gsm8k:100 --bench ifeval:100 --bench bfcl:90 \
    --bench mgsm:50 --repeat 2 --seed 1 --label base
lmh eval run -m apertus-8b --bench gsm8k:100 --bench ifeval:100 --bench bfcl:90 \
    --bench mgsm:50 --repeat 2 --seed 1 --set agent.verify=auto --label verify

lmh eval compare <base file> <verify file> --no-cases   # paired statistics only
lmh eval compare <base file> <verify file> --changed    # + cases that changed
lmh eval cases --bench ifeval:10                        # see what a sample contains
```

Options that matter for methodology:

| Option | Default | Meaning |
|---|---|---|
| `--bench SPEC` | none | Add a benchmark sample; repeatable. `bfcl:90` = 30 per subset, `mgsm:50` = 25 per language, `mgsm.de:20`, `bfcl.irrelevance:40`, `ifeval` = all supported items. |
| `--dev/--no-dev` | dev only without `--bench` | Include the dev cases alongside benchmarks. |
| `--sample-seed N` | 0 | Which items are drawn. Independent of the run seed. |
| `--seed N` | 0 | Sampling seed of repeat 0; repeat `r` uses `N + r`. `-1` lets the server pick (not reproducible). |
| `--repeat N` | 1 | Run every case N times. Each repeat has its own seeded case order (`--no-shuffle` to disable) so slow drift (thermal throttling, cache state, other load) doesn't always hit the same cases. |
| `--set k=v` | | Profile field or `agent.*` override for this run. |
| `-j/--concurrency N` | 1 | Cases run at once. Match the server's parallel slots (llama-server `-np N`); per-case timings then include contention, pass rates don't change. |

`--case` and `-k/--category` filter dev and benchmark cases alike
(e.g. `-k bfcl-irrelevance`).

The same seed for A and B means both runs draw "the same random numbers"
(common random numbers), which makes paired differences less noisy. llama.cpp is
reproducible for a given seed only on the same build, model file and settings, and
not across different batch layouts, so treat seeds as variance reduction, not as a
guarantee of identical outputs.

## Benchmarks

| Suite | Items | Grading | License |
|---|---|---|---|
| `gsm8k` | 1,319 (test) | Final number of the answer (last `\boxed{}` or last number) equals the gold answer. | MIT |
| `mgsm` | 250 de + 250 fr | Final number **and** the answer not written in another language (stop-word heuristic; the official metric is the number alone). Same problems as GSM8K test 0-249, translated. | CC BY-SA 4.0 |
| `ifeval` | 446 of 541 | All instructions of the prompt followed, strict (prompt-level strict accuracy). Checkers ported from the reference implementation. Prompts using `language:response_language`, `change_case:english_capital` or `change_case:english_lowercase` (need `langdetect`) are left out before sampling. | Apache-2.0 |
| `bfcl` | 400 simple, 200 multiple, 240 irrelevance | The item's functions are the only tools (stubs returning `ok`). First step with calls: exactly one call, right function, arguments matched like BFCL's AST checker. Irrelevance: no function called. | Apache-2.0 |

Prompts are passed verbatim: no few-shot examples, no answer-format instructions.
The harness's own system prompt and tools are part of what's measured (except
BFCL, which offers only the item's functions). Details and known deviations from
the reference graders are in each loader's docstring
(`harness/src/lmh/evals/bench/*.py`).

Files are cached under `<data_dir>/bench/<benchmark>/<revision>/`; loading works
offline once cached.

## Reading `lmh eval compare`

Results are paired by `(case, repeat)`; results without a partner (different
samples, a case added later) are left out and reported. Per suite and overall:

* **A / B**: pass rate with a Wilson 95% interval.
* **B−A [95% CI]**: mean paired difference in points, with a bootstrap interval
  that resamples *cases* (all repeats of a case together, since they are not
  independent). If the interval contains 0, the data don't show a difference.
  Green/red means the interval excludes 0.
* **A only / B only**: discordant pairs (passed in one run only). Only these carry
  information about the difference.
* **McNemar p**: exact two-sided test on the discordant pairs. It treats repeats
  as independent, so with `--repeat > 1` it is optimistic; prefer the bootstrap
  interval.
* **Efficiency**: median and p95 seconds per case, tokens per case
  (prompt + completion), completion tokens, server prompt-cache hit rate (cached /
  prompt tokens) and model requests per case. Token columns show `-` for result
  files written before usage was recorded.

Rough sample sizes (95% interval half-width of a single pass rate near 50%):

| n per suite | 20 | 50 | 100 | 200 | 400 |
|---|---|---|---|---|---|
| ± points | 21 | 13.5 | 9.6 | 6.9 | 4.9 |

Paired comparisons do better than this (shared items cancel out), but a 3-point
change on 50 items is noise. Size the sample for the effect you care about, and
prefer more items over more repeats: item variance usually dominates seed
variance.

A sensible routine:

1. Iterate on dev until the change does what you want.
2. Run base and candidate on a fixed held-out sample, same seeds.
3. Keep the change if the held-out interval lies above 0, or if the difference
   is near 0 and efficiency clearly improves. Drop it if dev went up but held-out
   went down (overfitting to dev).
4. Write down the comparison (files, specs, seeds, the B−A line), not just the
   winning number.

## Result files

`<data_dir>/evals/<stamp>-<model>-<label>.json`. `settings` records the profile,
agent config, tool strategy, `seed`, `repeat`, `shuffle`, `sample_seed` and per
benchmark the spec, item counts, skipped items, license and pinned revision. Each
result records `suite`, `repeat`, `seed`, pass/fail with failed check labels, the
answer, tool calls with arguments (long strings clipped) and step, and usage
(`prompt_tokens`, `cached_tokens`, `completion_tokens`, `prompt_ms`, `gen_ms`,
`requests`). Older files still load: missing fields get defaults and the repeat
index is inferred from case order.

`lmh eval regrade FILE` re-applies current checks to saved answers (dev and
benchmark cases). Regrading after fixing a *grader bug* is fine; changing a
benchmark's grading to make a run look better is tuning on held-out data.

## Adding a benchmark

Add a module in `harness/src/lmh/evals/bench/` with `NAME`, `DATASET`, `REVISION`,
`LICENSE`, `SUBSETS` and `load(data_dir, n, *, seed, subsets, offline) ->
BenchLoad`, register it in `BENCHMARKS` (`bench/__init__.py`), and document
license, size, grading and pitfalls in its docstring. Use `fetch_file` with a
pinned `resolve/<revision>/` URL (or `fetch_rows` plus a content hash), `sample`
for deterministic (stratified) sampling, and `BenchCase` (`suite`, `item_id`,
optional `stub_tools`). Add parsing/grading tests with inline fixtures to
`harness/tests/test_evals.py`.
