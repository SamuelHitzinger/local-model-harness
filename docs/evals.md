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
| **Held-out** (`gsm8k`, `mgsm`, `ifeval`, `bfcl` suites; opt-in `bfcl-parallel`, `musique`) | Public benchmarks, loaded by `lmh.evals.bench` | Deciding whether a change generalises, before keeping it. | Look at individual held-out failures and tune against them. |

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
| `--vote N` | 1 | Sample every case N times and keep the majority answer (self-consistency, see below). |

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
| `bfcl` | 400 simple, 200 multiple, 240 irrelevance | The item's functions are the only tools (stubs returning `ok`; the harness planning tool stays, its calls are not graded). First step with calls: exactly one call, right function, arguments matched like BFCL's AST checker; the run stops after that step. Irrelevance: no function called. | Apache-2.0 |
| `bfcl-parallel` (opt-in: `--bench bfcl.parallel,parallel_multiple`) | 200 parallel, 200 parallel_multiple | Several calls needed. Every stub call of the turn, in any order and over any number of steps, each matching a different expected call; no extra calls. BFCL itself wants them in one turn (Apertus makes one call per step). | Apache-2.0 |
| `musique` (opt-in) | 2,417 answerable dev questions, 2-4 hops | A `search_documents` tool over the item's 20 fixed paragraphs (harness ranker: BM25 + reranker, top 4). The answer contains the gold answer or an alias (SQuAD normalization) and has at most 80 words. Sampling keeps the hop mix. | CC BY 4.0 |

Prompts are passed verbatim: no few-shot examples, no answer-format instructions.
The harness's own system prompt and tools are part of what's measured (except
BFCL, which offers only the item's functions). Details and known deviations from
the reference graders are in each loader's docstring
(`harness/src/lmh/evals/bench/*.py`).

Files are cached under `<data_dir>/bench/<benchmark>/<revision>/`; loading works
offline once cached.

The opt-in suites measure multi-step work (several tool calls, retrieval over
hops) without the variance of the live web: `musique` gives every question its
own frozen corpus. They are separate suites so the default `bfcl` row stays
comparable with older results.

## Verification and voting

* With `--set agent.verify=auto` (or `always`), every answer the verifier sends
  back is graded twice: the final (revised) answer as usual and the first draft
  (`draft_passed` in the result file). The run summary and `lmh eval compare`
  print how many revisions fixed, broke or didn't change the result, and the pass
  rate without revising, so one run measures verify against no verify. The draft
  is what the agent would have answered with verify off at that point; it is
  graded when the verifier sends it back, against the workspace and tool calls as
  they were then.
* `--vote N` runs each case N times (sample `i` with seed `seed + i*100003`, so
  sample 0 is the unvoted run with the same seed) and keeps the majority answer
  (`lmh.agent.vote`): runs agree when their answers end with the same number (a
  `\boxed{}` or a number in the last line), or with no text make the same tool
  calls, or have the same normalized text. No agreement keeps sample 0.
  Results record each sample's pass/fail (`votes`) and the vote share; the summary
  prints the voted pass rate next to sample 0's, the per-sample mean and "any
  sample passed" (the ceiling for a better selector). Token usage is summed over
  the samples; `seconds` is the slowest sample (the latency when the samples get
  parallel slots at once, not the queueing time with fewer slots).

## Current results: harness vs plain Apertus

Apertus v1.5 8B and 70B on Keera (`gateway.keera.ch`, vLLM), December 2026.
"Plain" is the model with its own chat template and default system prompt: no
harness prompt, routing, deliberation, planning or memory; text suites without
tools, BFCL with the item's functions only, MuSiQue with its document search.
"Harness" is the default setup (tool routing, the model's own system prompt,
deliberation and the language guard for tool-free answers; the 8B uses the 70B as
its router). Same items, paired; B−A with McNemar p.

Tuning sample (`--sample-seed 0 --seed 1`; the mechanisms were designed on it):

| Suite | 8B plain | 8B harness | 70B plain | 70B harness |
|---|---|---|---|---|
| gsm8k (400) | 84.2 | **92.8** (+8.5, p<0.001) | 82.5 | **91.8** (+9.2, p<0.001) |
| ifeval (200) | 88.0 | 90.0 (+2.0) | 87.0 | 82.5 (−4.5, p=0.05) |
| mgsm (100) | 79.0 | 83.0 (+4.0) | 75.0 | 80.0 (+5.0) |
| bfcl (840) | 76.7 | **86.2** (+9.5, p<0.001) | 79.9 | 80.2 (+0.4) |
| dev (43: web, files, code, memory) | 32.6 | **79.1** (+46.5) | 32.6 | **69.8** (+37.2) |

Held-out (`--sample-seed 1 --seed 2`; the 70B run uses the final code):

| Suite | 8B plain | 8B harness | 70B plain | 70B harness |
|---|---|---|---|---|
| gsm8k (8B 400, 70B 200) | 86.2 | 89.8 (+3.5) | 84.5 | **93.5** (+9.0, p<0.001) |
| ifeval (200) | 84.5 | 87.0 (+2.5) | 81.5 | 85.5 (+4.0, p=0.06) |
| mgsm (100) | 79.0 | 87.0 (+8.0) | | |
| all text | 84.7 | **88.6** (+3.9, p=0.008) | 83.0 | **89.5** (+6.5, p<0.001) |
| musique (150) | 22.7 | 25.3 (+2.7) | | |

Caveat: a different `--sample-seed` re-ranks the same pool, so these samples
overlap the tuning sample (8B: GSM8K 115/400, IFEval 91/200, MGSM 14/100; 70B:
GSM8K 54/200, IFEval 91/200). On the items not in the tuning sample only: 8B
+3.8 [+0.2, +7.3], p=0.04 (n=480); 70B +7.8 [+4.3, +11.8], p<0.001 (n=255).

The 70B's IFEval drop on the tuning sample did not repeat on fresh items. Plain 70B
with reasoning alone (no routing or language guard) scored 77.0 there, so the
deliberation by itself is not what helps instruction following.

The cost: about 3× the latency and completion tokens (routing request, reasoning,
language checks); 4 requests per text item instead of 1.

What made the difference (each measured on Keera):

* **The model's own system prompt.** Any harness instructions in place of Apertus'
  default prompt scored worse (BFCL 66.4 vs 76.7 with tool-use rules). The Apertus
  preset sets `agent.default_system_prompt = false`.
* **Tool routing** (`lmh.agent.route`). Offered tools, Apertus calls python for word
  problems (GSM8K −31 before other fixes) and *some* function when none fits (BFCL
  irrelevance 45% plain, 11% with the harness prompt). A one-word "does this need a
  tool?" request first removes the tools when not needed. The 8B routed a fifth
  of math problems to tools; the 70B none, so the 8B profile uses
  `agent.router_model = "apertus-70b"` (the 8B still writes every answer).
* **Deliberation without tools** (`agent.deliberate`). Plain 8B with
  `enable_thinking`: GSM8K 84.2 → 90.8, but MGSM 79 → 48, because it then answers
  German and French questions in English.
* **Language guard** (`lmh.agent.language`). The model names the expected language
  and the answer's language in two separate requests (asked together, it reads both
  off the request) and translates into the named language on a mismatch: answers in
  the wrong language 31 → 0 of 100 MGSM items, no change on GSM8K/IFEval answers.
* **Empty tool arguments.** Keera and CSCS reject a request whose history has a
  tool call with arguments `{}` (HTTP 400 "Invalid tool call"); this failed ~40% of
  the math items that used tools. Such calls are now sent as `{"_": null}`.

### Hallucination: answers the given text doesn't hold

SQuAD 2.0 (`--bench squad2:N`, balanced answerable/unanswerable; the paragraph is
in the prompt, about half the questions cannot be answered from it). Plain Apertus
invents an answer for ~58% of the unanswerable questions; the deliberating harness
alone barely changes that. The **grounding check** (`lmh.agent.ground`,
`agent.ground`, on in the Apertus preset) asks the router model, without the answer
in view, whether the user asks about a given text and whether the question can be
answered from it; if not, the answer is written again with a note to answer only
from the text. Verifying the answer itself did not work: shown its answer, the
model approved 84-99% of invented ones.

| SQuAD 2.0, fresh sample (`--sample-seed 11`, 400) | plain | harness, no check | harness + check |
|---|---|---|---|
| 8B | 65.0 | 66.5 | **69.8** (+4.8 vs plain, p=0.03) |
| 70B | 64.8 | 69.5 | **74.5** (+9.8 vs plain, p<0.001) |
| unanswerable questions answered "unanswerable" (of 200), 8B / 70B | 84 / 85 | 97 / 98 | 106 / 124 |

No change on GSM8K/IFEval/MGSM (700 items, −0.3, p=0.87); it rewrote almost no
answers there. Cost: two one-word requests per tool-free answer. (Asking whether
the text "contains" the answer caught more on SQuAD but also flagged 2.6% of math
word problems, which need working out; the wording now includes "or the answer can
be worked out from it".)

"Plain" runs now also need `--set agent.ground=false`.

### Reasoning with tools

Apertus v1.5 does not reason when tools are offered (no such training data). The
harness can start a step inside the reasoning block (prefill, vLLM
`continue_final_message`) or reason over the results with tools removed. 8B with
the 70B router, MuSiQue (two samples, 500 items pooled), paired:

| Variant | MuSiQue | BFCL (840) | Note |
|---|---|---|---|
| `reason_with_tools` (every step) | +5.0 | **−13.0** (solves the task itself instead of calling the function) | 70B MuSiQue −9.0: off |
| `reason_between_tools` (only after a tool result) | **+5.4** (p=0.008; +6.0 and +4.5 on the two samples) | −0.4 (n.s.) | dev unchanged; 70B MuSiQue +5.5 (p=0.07); ~2× latency on tool turns |
| `reason_over_results` (final answer re-reasoned without tools) | +4.0 (p≈0.03) | n/a | ~3× latency on tool turns |

`reason_between_tools` is on in the hosted Apertus profiles of the example config
(off by default: it needs a server that continues a prefilled assistant message).
A first version lost 4-22% of answers on MuSiQue: the reasoning used up the output
budget without closing, leaving no answer and no call. Such a step is now taken again
without the prefill.

Not adopted: `schema_hints` in native mode (BFCL 8B +0.7, 70B +0.2, n.s.).

Not adopted: self-consistency voting (`agent.vote = 3`) gave no measurable gain on
top (GSM8K 82.5 → 83.0 on the routed setup, 3× the tokens); a harness tool-use
guide in the system prompt (hurt BFCL); the 8B routing itself (math misrouted).

Earlier results on the PC runner (llama.cpp Q8_0, harness defaults of the time,
which lost to plain: GSM8K 74.5 vs 83.8, IFEval 73.0 vs 87.5, BFCL 69.9 vs 77.0)
led to these changes; the planning tool is now off by default (`plan = false`).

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
* **held-out**: all suites except `dev` (shown when a run has dev and two or more
  benchmark suites). Decide on this row, not on `all`, which includes the cases we
  tune on.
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
`requests`), plus `draft`/`draft_passed` with verification and
`votes`/`vote_share` with voting. Older files still load: missing fields get defaults and the repeat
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
