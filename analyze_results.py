import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from prepare_data import DATA_DIR, read_jsonl
from pricing import MODEL_PRICING, reprice_calls


METRICS = (
    "input_tokens",
    "cached_input_tokens",
    "output_tokens",
    "total_tokens",
    "elapsed_seconds",
    "estimated_cost_usd",
)
PLOT_METRICS = {
    "total_tokens": ("Токены", 1),
    "elapsed_seconds": ("Время, с", 1),
    "estimated_cost_usd": ("Стоимость, центы США", 100),
}
MODES = ("full", "summary")


def reprice_row(row, pricing):
    metric = "estimated_cost_usd"
    costs_by_mode = {}
    for mode_name in MODES:
        run = row["modes"][mode_name]
        costs = reprice_calls(run["calls"], pricing)
        run["totals"][metric] = costs[row["search_steps"]]
        costs_by_mode[mode_name] = costs

    row["pricing"] = pricing
    row["break_even_calls"][metric] = None
    before_summary = 0
    for point in row["cumulative_savings"]:
        step = point["after_search_steps"]
        savings = round(costs_by_mode["full"][step] - costs_by_mode["summary"][step], 12)
        point[metric] = savings
        if "savings_since_first_summary" not in point:
            before_summary = savings
            continue

        net_savings = round(savings - before_summary, 12)
        point["savings_since_first_summary"][metric] = net_savings
        if row["break_even_calls"][metric] is None and net_savings > 0:
            row["break_even_calls"][metric] = point["calls_since_first_summary"]


def compare_totals(rows):
    comparison = {}
    for metric in METRICS:
        full = [row["modes"]["full"]["totals"][metric] for row in rows]
        summary = [row["modes"]["summary"]["totals"][metric] for row in rows]
        paired_savings = [a - b for a, b in zip(full, summary, strict=True)]
        full_total = sum(full)
        savings = full_total - sum(summary)
        comparison[metric] = {
            "full_total": full_total,
            "summary_total": sum(summary),
            "full_median": median(full),
            "summary_median": median(summary),
            "savings": savings,
            "savings_percent": 100 * savings / full_total if full_total else None,
            "median_paired_savings": median(paired_savings),
        }
    return comparison


def summarize(rows):
    compressed = [row for row in rows if row["modes"]["summary"]["first_summary"] is not None]
    summary_calls = [
        call for row in compressed for call in row["modes"]["summary"]["calls"]
        if call["kind"] == "summary"
    ]
    break_even = {}
    for metric in PLOT_METRICS:
        reached = [row["break_even_calls"][metric] for row in compressed]
        reached = [step for step in reached if step is not None]
        break_even[metric] = {
            "reached": len(reached),
            "not_reached": len(compressed) - len(reached),
            "median_calls_if_reached": median(reached) if reached else None,
            "positive_at_end": sum(
                row["cumulative_savings"][-1]["savings_since_first_summary"][metric] > 0
                for row in compressed
            ),
        }

    exact_matches = {
        mode: sum(row["modes"][mode]["answer_exact_match"] for row in rows) for mode in MODES
    }
    all_evidence_found = sum(
        bool(row["supporting_ids"])
        and set(row["supporting_ids"]).issubset(row["retrieved_supporting_ids"])
        for row in rows
    )
    return {
        "model": rows[0]["model"],
        "datasets": dict(Counter(row.get("dataset", "musique") for row in rows)),
        "summary_every": rows[0]["summary_every"],
        "pricing": rows[0]["pricing"],
        "questions": len(rows),
        "questions_with_summary": len(compressed),
        "questions_without_summary": len(rows) - len(compressed),
        "median_search_steps": median(row["search_steps"] for row in rows),
        "comparison": compare_totals(rows),
        "summary_overhead": {
            "calls": len(summary_calls),
            **{metric: sum(call[metric] for call in summary_calls) for metric in METRICS},
        },
        "answer_exact_matches": exact_matches,
        "questions_with_all_supporting_passages_found": all_evidence_found,
        "break_even": break_even,
    }


def plot_break_even(axis, rows):
    groups = {True: [], False: []}
    for row in rows:
        first_summary = row["modes"]["summary"]["first_summary"]
        if first_summary is None:
            continue
        step = row["break_even_calls"]["total_tokens"]
        last_call = row["cumulative_savings"][-1]["calls_since_first_summary"]
        groups[step is not None].append((first_summary["input_tokens"], step or last_call))

    axis.set_title("Окупаемость по токенам", loc="left", fontweight="semibold")
    axis.set_xlabel("Вход первого вызова суммаризации, токены")
    axis.set_ylabel("Вызовы после первого резюме")
    axis.yaxis.set_major_locator(MaxNLocator(integer=True))
    if not any(groups.values()):
        axis.text(0.5, 0.5, "В этом прогоне резюме не создавалось", ha="center", transform=axis.transAxes)
        return

    markers = {
        True: ("o", "#087d78", "Окупилось"),
        False: ("x", "#bd5627", "Не окупилось к последнему вызову"),
    }
    for reached, points in groups.items():
        if points:
            marker, color, label = markers[reached]
            axis.scatter(*zip(*points), marker=marker, color=color, s=56, label=label, zorder=3)
    axis.set_ylim(bottom=0)
    axis.legend(loc="lower right", frameon=False, fontsize=9)


def plot_results(rows, path, pricing_model=None):
    by_call = defaultdict(list)
    for row in rows:
        for point in row["cumulative_savings"]:
            if "savings_since_first_summary" in point:
                by_call[point["calls_since_first_summary"]].append(point["savings_since_first_summary"])

    figure, axes = plt.subplots(2, 2, figsize=(11, 7.4), layout="constrained")
    title = f"Экономия после первого резюме\nПарных прогонов — {len(rows)}, интервал сжатия — {rows[0]['summary_every']}"
    if pricing_model:
        title += f"\nМодель прогона: {rows[0]['model']}. Тариф: {pricing_model}"
    figure.suptitle(
        title,
        fontsize=15,
        fontweight="semibold",
    )
    steps = sorted(by_call)
    for axis, (metric, (label, scale)) in zip(axes.flat, PLOT_METRICS.items()):
        values = [median(point[metric] for point in by_call[step]) * scale for step in steps]
        axis.set_title(label, loc="left", fontweight="semibold")
        axis.set_xlabel("Вызовы после первого резюме (n — число пар)")
        axis.set_ylabel("Медианная экономия")
        axis.axhline(0, color="#5f6b73", linewidth=0.8)
        if steps:
            axis.set_xticks(steps, [f"{step}\nn={len(by_call[step])}" for step in steps])
            axis.tick_params(axis="x", labelsize=8)
            axis.plot(steps, values, marker="o", color="#087d78", linewidth=2, zorder=3)
        else:
            axis.text(0.5, 0.75, "В этом прогоне резюме не создавалось", ha="center", transform=axis.transAxes)
            axis.set_xticks([])

    plot_break_even(axes[1, 1], rows)
    for axis in axes.flat:
        axis.grid(axis="y", color="#e6eaec")
        axis.spines[["top", "right"]].set_visible(False)

    figure.savefig(path, dpi=180)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="?", type=Path, default=DATA_DIR / "results.jsonl")
    parser.add_argument(
        "--output-dir", type=Path,
        help="Defaults to <results_stem>_analysis, with the pricing model appended when set",
    )
    parser.add_argument(
        "--pricing-model", choices=tuple(MODEL_PRICING),
        help="Recalculate costs using this model's rates and the saved token counts",
    )
    args = parser.parse_args()

    results_path = args.results
    try:
        rows = list(read_jsonl(results_path))
    except (OSError, ValueError) as exc:
        parser.error(f"Cannot read {results_path}: {exc}")
    if not rows:
        parser.error(f"No completed comparisons in {results_path}.")
    if any(row[key] != rows[0][key] for row in rows for key in ("model", "summary_every", "pricing")):
        parser.error("Use a separate input file for each model, summary interval, and pricing setting.")

    suffix = "_analysis"
    if args.pricing_model:
        suffix += f"_{args.pricing_model}"
        for row in rows:
            reprice_row(row, MODEL_PRICING[args.pricing_model])

    stats = {"results_file": results_path.name, **summarize(rows)}
    output_dir = args.output_dir or results_path.with_name(f"{results_path.stem}{suffix}")
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "summary.json"
    plot_path = output_dir / "comparison.png"
    summary_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    plot_results(rows, plot_path, args.pricing_model)

    print(f"Analyzed {results_path}")
    print(f"Paired questions: {stats['questions']} ({stats['questions_with_summary']} with summaries)")
    for metric in PLOT_METRICS:
        values = stats["comparison"][metric]
        reached = stats["break_even"][metric]["reached"]
        print(
            f"{metric}: full={values['full_total']:.8g}, summary={values['summary_total']:.8g}, "
            f"savings={values['savings']:+.8g}, break-even={reached}/{stats['questions_with_summary']}"
        )
    exact = stats["answer_exact_matches"]
    print(f"Exact answers: full={exact['full']}/{stats['questions']}, summary={exact['summary']}/{stats['questions']}")
    print(f"Saved {summary_path} and {plot_path}")


if __name__ == "__main__":
    main()
