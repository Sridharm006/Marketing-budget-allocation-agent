# Campaign budget agent

## Setup
Python 3.10+, no pip packages. `ffmpeg` and `ffprobe` must be on PATH for video inspection.
Run from the repository root (the folder holding `dataset/` and `code/`).

Set one provider:

```bash
# Anthropic
export LLM_PROVIDER=anthropic ANTHROPIC_API_KEY=...  LLM_MODEL=<vision-capable model id>
# or any OpenAI-compatible service
export LLM_PROVIDER=openai OPENAI_API_KEY=... LLM_MODEL=<vision-capable model id>
export LLM_BASE_URL=https://.../v1        # only if not api.openai.com
# optional, for the cost section of the usage report
export LLM_USD_PER_MTOK_IN=... LLM_USD_PER_MTOK_OUT=...
```

## Run
```bash
python3 code/main.py --cases case_36,case_54,case_71      # smoke test first
python3 code/main.py                                      # all 500 -> output.csv
python3 code/evaluation/main.py --judge                   # -> code/evaluation/evaluation.md
python3 -m unittest discover -s code/tests                # no key needed
```
Model replies are cached in `code/.cache`, so a rerun after an interruption or rate limit resumes for free.
Use `--workers 2` if you hit rate limits.

To check the agent against the worked samples:
```bash
python3 code/main.py --requests sample_marketing_requests.csv --out sample_run.csv --traces sample_traces
python3 code/evaluation/main.py --requests sample_marketing_requests.csv --output sample_run.csv \
  --traces sample_traces --judge --report sample_eval.md
```

## Design
1. **Retrieval** (`agent/data.py`): brief, scopes, deliveries, report versions, limits, A/B arms, video
   segments and referenced peer deliveries, all cut off at `as_of`.
2. **Creative inspection** (`agent/creative.py`): a vision call per asset (video frames are timestamped,
   dense at the opening).
3. **Planner** (`agent/planner.py`): the model reads the question, notes and creatives, may request more
   evidence, and returns constraints (exclusions, shared caps, signed value terms, block booking, hold),
   creative advice and test designs. Ids it did not retrieve are rejected (`agent/policy.py`).
4. **Solver** (`agent/compute.py`): pools deliveries, checks the limit on raw counts, allocates under caps,
   prices and times proposed tests. The model never does the money arithmetic.
5. **Reviewer**: a second model pass checks the computed plan, can correct constraints, and writes the rationale.

## Comparisons
Completed A/B tests are retrieved through the deliveries in the case. The model states what varied and gives both
arms' results; arm ids come from the database. Allocation rests on observed, settled results. A proposed test
never consumes allocation; its cost is compared with the budget left after rollout.

## Evaluation
`evaluation/main.py` re-queries the databases itself and checks evidence (citations visible at cutoff, scopes
retrieved), reasoning (cost per outcome recomputed, test designs complete) and decision (eligibility, budget,
ad and scope caps, secondary limit). `--judge` adds a model audit of claims against evidence. It is a model
judging a model, so read a sample of traces yourself. Constraint overrides recorded in the trace (ignored limit
rows, redefined rates) are accepted by the code checks and left to the judge.

## Limits and nondeterminism
Model judgements (which note applies, what a creative shows, wording) can differ between runs; the cache makes
a repeat run identical. Arithmetic and caps are deterministic. `--offline` applies only the default rule with no
model: it matches the 37 worked samples' allocations but ignores question-specific notes and creatives.
