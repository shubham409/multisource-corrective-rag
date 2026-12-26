"""CLI script to run offline RAG evaluation and print a comparison table.

Usage (from backend/):
    .\.venv\Scripts\python.exe eval.py          # Quick retrieval-only (~2s)
    .\.venv\Scripts\python.exe eval.py --full   # Full eval with Reranker + Faithfulness judge
"""

import sys
from app.eval_runner import run_eval_suite


def main() -> None:
    include_generation = "--full" in sys.argv
    label = "FULL eval (with Reranker + Faithfulness judge)" if include_generation else "QUICK retrieval eval (Vector vs Hybrid BM25+RRF)"
    print(f"Running {label}...\n", flush=True)

    result = run_eval_suite(top_k=3, include_generation=include_generation)
    k = result["top_k"]

    header = f"{'Mode':<22} | {'Recall@' + str(k):>8} | {'MRR':>6} | {'Faithful':>8} | {'Refusal':>8} | {'Avg ms':>7}"
    print(header)
    print("-" * len(header))
    for mode_data in result["modes"].values():
        m = mode_data["metrics"]
        faith = f"{m['faithfulness_pct']:>7.1f}%" if m["faithfulness_pct"] is not None else f"{'n/a':>8}"
        ref = f"{m['refusal_pct']:>7.1f}%" if m["refusal_pct"] is not None else f"{'n/a':>8}"
        print(
            f"{mode_data['label']:<22} | "
            f"{m[f'recall_at_{k}']:>7.1f}% | "
            f"{m['mrr']:>6.3f} | "
            f"{faith} | "
            f"{ref} | "
            f"{m['avg_latency_ms']:>7}"
        )

    print(f"\nSaved run {result['run_id']} to backend/eval_history.json")


if __name__ == "__main__":
    main()
