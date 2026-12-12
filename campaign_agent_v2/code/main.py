#!/usr/bin/env python3
"""Run the agent over a request file. See code/README.md."""
import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from agent import output  # noqa: E402
from agent.creative import Inspector  # noqa: E402
from agent.data import Store  # noqa: E402
from agent.llm import LLM  # noqa: E402
from agent.planner import Planner  # noqa: E402


def usage_report(calls, n, path):
    lines = ["# Token usage and cost", "", f"Requests in run: {n}", ""]
    rates = [float(os.environ.get(k, "nan")) for k in ("LLM_USD_PER_MTOK_IN", "LLM_USD_PER_MTOK_OUT")]
    priced = all(r == r for r in rates)
    lines += ["| provider | model | stage | calls | input tokens | output tokens |", "| --- | --- | --- | --- | --- | --- |"]
    groups = {}
    for c in calls:
        g = groups.setdefault((c["provider"], c["model"], c["stage"]), [0, 0, 0])
        g[0] += 1
        g[1] += c["input_tokens"]
        g[2] += c["output_tokens"]
    for key, g in sorted(groups.items()):
        lines.append("| " + " | ".join([*key, *map(str, g)]) + " |")
    total_in, total_out = sum(c["input_tokens"] for c in calls), sum(c["output_tokens"] for c in calls)
    lines += ["", f"- Model calls: {len(calls)} ({sum(c['cached'] for c in calls)} replayed from the local cache; "
                  "their original token counts are included)",
              f"- Total tokens: {total_in + total_out} (input {total_in}, output {total_out})",
              f"- Average tokens per request: {(total_in + total_out) / max(n, 1):.0f}"]
    if priced:
        cost = total_in / 1e6 * rates[0] + total_out / 1e6 * rates[1]
        lines += [f"- Estimated total cost: ${cost:.2f} (at ${rates[0]}/M input, ${rates[1]}/M output)",
                  f"- Estimated cost per request: ${cost / max(n, 1):.4f}"]
    else:
        lines.append("- Cost: set LLM_USD_PER_MTOK_IN and LLM_USD_PER_MTOK_OUT to your model's prices and rerun "
                     "(cached calls replay for free).")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--requests", default="marketing_requests.csv", help="file name inside dataset/")
    ap.add_argument("--out", default=str(HERE.parent / "output.csv"))
    ap.add_argument("--traces", default=str(HERE / "traces"))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, help="run only the first N requests")
    ap.add_argument("--cases", help="comma separated case ids")
    ap.add_argument("--offline", action="store_true", help="no model calls; baseline for testing only")
    args = ap.parse_args()

    store = Store()
    llm = None if args.offline else LLM()
    planner = Planner(store, llm, None if args.offline else Inspector(store, llm))
    requests = store.requests(args.requests)
    if args.cases:
        requests = [r for r in requests if r["case_id"] in args.cases.split(",")]
    requests = requests[: args.limit]
    traces = Path(args.traces)
    traces.mkdir(parents=True, exist_ok=True)

    def one(request):
        bundle, decision, trace = planner.run(request)
        row = output.build_row(bundle, decision)
        trace["output"] = row
        (traces / f"{request['case_id']}.json").write_text(json.dumps(trace, ensure_ascii=False), encoding="utf-8")
        return row

    rows, failed = {}, {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(one, r): r["case_id"] for r in requests}
        for i, f in enumerate(as_completed(futures), 1):
            case = futures[f]
            try:
                rows[case] = f.result()
            except Exception as e:  # keep going; rerunning resumes from the cache
                failed[case] = f"{type(e).__name__}: {e}"
                print(f"FAILED {case}: {failed[case]}", file=sys.stderr)
            if i % 25 == 0:
                print(f"{i}/{len(requests)}", file=sys.stderr)
    if failed:
        raise SystemExit(f"{len(failed)} case(s) failed; no CSV written. Rerun to retry; finished calls are cached.")
    output.write_csv(args.out, [rows[r["case_id"]] for r in requests])
    if llm:
        usage_report(llm.calls, len(requests), HERE / "evaluation" / "usage_report.md")
    print(f"wrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
