"""Choose a cutoff on the golden questions, then check it once on the new ones.

The 53 questions that came from the app's eval are the selection set: every
cutoff is chosen there. The 40 written for this experiment are held out and
scored once, at the chosen cutoff, so the number in the write-up is not the
number the cutoff was tuned on. Nothing here calls the API.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# The app's cutoff: the baseline every choice is compared with.
APP_MAX_DISTANCE = 0.6
# Which set a question came from, as probe.py records it.
SELECTION = "app"
HELD_OUT = "new"

SIGNALS = {
    "top1": {
        "label": "top-1 distance",
        "short": "distance",
        "blocks": lambda value, cutoff: value > cutoff,
        "grid": [round(0.20 + 0.01 * step, 2) for step in range(71)],
    },
    "question_overlap": {
        "label": "word overlap with the closest chunk",
        "short": "overlap",
        "blocks": lambda value, cutoff: value < cutoff,
        "grid": [round(0.01 * step, 2) for step in range(101)],
    },
    "margin": {
        "label": "margin between the top chunk and the top three",
        "short": "margin",
        "blocks": lambda value, cutoff: value < cutoff,
        "grid": [round(0.005 * step, 3) for step in range(121)],
    },
}


def load_run(path):
    if path:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    runs = sorted(Path("results").glob("run-*.json"))
    if not runs:
        raise SystemExit("no results/run-*.json yet: run probe.py first, or pass --run")
    return json.loads(runs[-1].read_text(encoding="utf-8"))


def split_sets(rows):
    """The questions a cutoff may be chosen on, and the ones it may not."""
    selection = [row for row in rows if row.get("origin", SELECTION) == SELECTION]
    held_out = [row for row in rows if row.get("origin") == HELD_OUT]
    return selection, held_out


def sweep(rows, name):
    signal = SIGNALS[name]
    points = []
    for cutoff in signal["grid"]:
        false_refusals = sum(
            1 for row in rows if row["expect"] == "answer" and signal["blocks"](row[name], cutoff)
        )
        caught = sum(
            1 for row in rows if row["expect"] == "refuse" and signal["blocks"](row[name], cutoff)
        )
        points.append({"cutoff": cutoff, "false_refusals": false_refusals, "caught": caught})
    return points


def best_points(points):
    """The safest cutoff (refuses nothing answerable) and the best trade-off."""
    clean = [point for point in points if point["false_refusals"] == 0]
    safest = max(clean, key=lambda point: point["caught"]) if clean else None
    trade_off = max(points, key=lambda point: (point["caught"] - point["false_refusals"], point["caught"]))
    return safest, trade_off


def evaluate(rows, name, cutoff):
    """What one cutoff does to a set: questions refused and model calls avoided."""
    signal = SIGNALS[name]
    return {
        "cutoff": cutoff,
        "false_refusals": sum(
            1 for row in rows if row["expect"] == "answer" and signal["blocks"](row[name], cutoff)
        ),
        "caught": sum(
            1 for row in rows if row["expect"] == "refuse" and signal["blocks"](row[name], cutoff)
        ),
    }


def share(part, whole):
    return f"{part} ({100 * part / whole:.0f}%)" if whole else str(part)


def describe(point, n_answer, n_refuse):
    if point is None:
        return "no cutoff refuses nothing answerable"
    return (
        f"cutoff {point['cutoff']}: refuses {share(point['false_refusals'], n_answer)} of the answerable questions, "
        f"stops {share(point['caught'], n_refuse)} of the unanswerable ones"
    )


def choices(selection):
    """Every cutoff worth scoring on the held-out set: today's, and two per signal."""
    picked = [{"label": "today's cutoff", "short": "today", "signal": "top1",
               "cutoff": APP_MAX_DISTANCE, "why": "the app's own value"}]
    for name in SIGNALS:
        safest, trade_off = best_points(sweep(selection, name))
        short = SIGNALS[name]["short"]
        if safest is not None and trade_off is not None and abs(safest["cutoff"] - trade_off["cutoff"]) < 1e-9:
            picked.append({"label": f"{SIGNALS[name]['label']}, safest and best trade-off", "short": f"{short} safest+trade-off",
                           "signal": name, "cutoff": safest["cutoff"], "why": "the same cutoff wins both ways"})
            continue
        if safest is not None:
            picked.append({"label": f"{SIGNALS[name]['label']}, safest", "short": f"{short} safest",
                           "signal": name, "cutoff": safest["cutoff"], "why": "refuses nothing answerable"})
        if trade_off is not None:
            picked.append({"label": f"{SIGNALS[name]['label']}, best trade-off", "short": f"{short} trade-off",
                           "signal": name, "cutoff": trade_off["cutoff"], "why": "catches the most for what it refuses"})
    return picked


def table(selection, n_answer, n_refuse, step=2):
    lines = [
        "| cutoff | answerable refused | unanswerable stopped |",
        "| --- | --- | --- |",
    ]
    for point in sweep(selection, "top1")[::step]:
        marker = " **<- the app's cutoff**" if abs(point["cutoff"] - APP_MAX_DISTANCE) < 0.005 else ""
        lines.append(
            f"| {point['cutoff']:.2f} | {share(point['false_refusals'], n_answer)} | {share(point['caught'], n_refuse)} |{marker}"
        )
    return lines


def failures(rows, limit=8):
    answered_anyway = [row for row in rows if row["expect"] == "refuse" and not row["refused"]]
    refused_answerable = [row for row in rows if row["expect"] == "answer" and row["refused"]]
    lines = []
    if answered_anyway:
        lines += ["", f"Unanswerable questions the model answered anyway ({len(answered_anyway)}):", ""]
        for row in sorted(answered_anyway, key=lambda row: row["top1"])[:limit]:
            lines.append(f"- top-1 {row['top1']:.3f} - {row['question']}")
    if refused_answerable:
        lines += ["", f"Answerable questions the model refused ({len(refused_answerable)}):", ""]
        for row in sorted(refused_answerable, key=lambda row: row["top1"])[:limit]:
            lines.append(f"- top-1 {row['top1']:.3f} - {row['question']}")
    return lines


def figure_overlap(selection, held_out, out):
    figure, panels = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    bins = [0.05 * step for step in range(21)]
    for panel, rows, title in zip(panels, (selection, held_out), ("selection set", "held-out set")):
        answerable = [row["top1"] for row in rows if row["expect"] == "answer"]
        unanswerable = [row["top1"] for row in rows if row["expect"] == "refuse"]
        panel.hist(unanswerable, bins=bins, alpha=0.65, color="#b3453f", label=f"unanswerable ({len(unanswerable)})")
        panel.hist(answerable, bins=bins, alpha=0.65, color="#2f6f4f", label=f"answerable ({len(answerable)})")
        panel.axvline(APP_MAX_DISTANCE, color="#333333", linestyle="--", linewidth=1.2, label=f"app cutoff {APP_MAX_DISTANCE}")
        panel.set_title(f"{title}: {len(rows)} questions")
        panel.set_xlabel("top-1 retrieval distance")
        panel.legend()
    panels[0].set_ylabel("questions")
    figure.suptitle("Where the closest chunk sits, by whether the documents can answer the question")
    figure.tight_layout()
    figure.savefig(out, dpi=160)
    plt.close(figure)


def figure_sweep(selection, n_answer, n_refuse, picked, out):
    figure, panels = plt.subplots(1, 2, figsize=(11.5, 4.8), sharey=True)
    for panel, name in zip(panels, ("top1", "question_overlap")):
        points = sweep(selection, name)
        cutoffs = [point["cutoff"] for point in points]
        panel.plot(cutoffs, [100 * point["false_refusals"] / n_answer if n_answer else 0 for point in points],
                   color="#2f6f4f", label="answerable questions refused")
        panel.plot(cutoffs, [100 * point["caught"] / n_refuse if n_refuse else 0 for point in points],
                   color="#b3453f", label="unanswerable questions stopped")
        if name == "top1":
            panel.axvline(APP_MAX_DISTANCE, color="#333333", linestyle="--", linewidth=1.2, label="today's cutoff 0.6")
        row = 0
        for choice in picked:
            if choice["signal"] != name or choice["label"] == "today's cutoff":
                continue
            panel.axvline(choice["cutoff"], color="#555555", linestyle=":", linewidth=1.0)
            panel.annotate(f"{choice['short']} {choice['cutoff']}", xy=(choice["cutoff"], 102 + 6 * (row % 2)),
                           ha="center", va="bottom", fontsize=7, color="#555555")
            row += 1
        panel.set_ylim(0, 114)
        panel.set_xlabel(SIGNALS[name]["label"])
        panel.set_title(f"{SIGNALS[name]['label']},\nchosen on the selection set", fontsize=10)
        panel.grid(alpha=0.3)
    panels[0].set_ylabel("percent of that group")
    handles, labels = panels[0].get_legend_handles_labels()
    figure.suptitle("What each cutoff costs and what it catches, on the questions the cutoff is chosen from")
    figure.tight_layout(rect=(0, 0.06, 1, 1))
    figure.legend(handles, labels, loc="lower center", ncol=3, fontsize=9, frameon=False)
    figure.savefig(out, dpi=160)
    plt.close(figure)


def figure_held_out(held_out, scored, n_answer, n_refuse, out):
    labels = [f"{choice['short']} {choice['cutoff']}" for choice, _result in scored]
    refused = [result["false_refusals"] for _choice, result in scored]
    caught = [result["caught"] for _choice, result in scored]

    figure, panels = plt.subplots(1, 2, figsize=(11.5, 4.8))
    positions = range(len(labels))
    for panel, values, total, colour, title in (
        (panels[0], refused, n_answer, "#2f6f4f", f"answerable questions refused, of {n_answer}"),
        (panels[1], caught, n_refuse, "#b3453f", f"unanswerable questions stopped before the model, of {n_refuse}"),
    ):
        bars = panel.bar(positions, values, color=colour, alpha=0.8)
        panel.set_xticks(list(positions))
        panel.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
        panel.set_title(title)
        for bar, value in zip(bars, values):
            panel.text(bar.get_x() + bar.get_width() / 2, value + 0.2, str(value), ha="center", fontsize=9)
        panel.set_ylim(0, total + 1)
        if total <= 12:
            panel.set_yticks(range(0, total + 2))
        panel.grid(axis="y", alpha=0.3)
    figure.suptitle(f"The held-out check: cutoffs chosen on the {len(held_out)} questions they never saw")
    figure.tight_layout()
    figure.savefig(out, dpi=160)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", help="a results/run-*.json; defaults to the newest")
    parser.add_argument("--outdir", default="results")
    args = parser.parse_args()

    run = load_run(args.run)
    rows = [row for row in run["questions"] if not row.get("error")]
    selection, held_out = split_sets(rows)

    counts = {
        "selection": (sum(1 for row in selection if row["expect"] == "answer"),
                      sum(1 for row in selection if row["expect"] == "refuse")),
        "held_out": (sum(1 for row in held_out if row["expect"] == "answer"),
                     sum(1 for row in held_out if row["expect"] == "refuse")),
    }
    for name, (n_answer, n_refuse) in counts.items():
        if not n_answer or not n_refuse:
            raise SystemExit(
                f"the {name.replace('_', '-')} set has {n_answer} answerable and {n_refuse} unanswerable questions, "
                "and a cutoff needs both. A run with --limit takes only the first questions, so it cannot be analysed."
            )

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    picked = choices(selection)
    scored = [(choice, evaluate(held_out, choice["signal"], choice["cutoff"])) for choice in picked]

    lines = [
        f"# Sweep, run of {run.get('created', 'unknown')}",
        "",
        f"Model {run.get('model')}, embeddings {run.get('embedding_model')}, k {run.get('k')}, "
        f"{run.get('chunks')} chunks.",
        "",
        f"- **Selection set**: {sum(counts['selection'])} questions from the app's golden set "
        f"({counts['selection'][0]} answerable, {counts['selection'][1]} unanswerable). Every cutoff is chosen here.",
        f"- **Held-out set**: {sum(counts['held_out'])} questions written for this experiment "
        f"({counts['held_out'][0]} answerable, {counts['held_out'][1]} unanswerable). Scored once, at the chosen cutoff.",
        "",
        "## The model on its own, with no cutoff",
        "",
        "| set | group | questions | the model refused |",
        "| --- | --- | --- | --- |",
    ]
    for name, group in (("selection", selection), ("held_out", held_out)):
        for expect, label in (("answer", "answerable"), ("refuse", "unanswerable")):
            subset = [row for row in group if row["expect"] == expect]
            lines.append(f"| {name.replace('_', '-')} | {label} | {len(subset)} | {sum(1 for row in subset if row['refused'])} |")

    lines += ["", "## Cutoff sweep on the selection set, top-1 distance", ""]
    lines += table(selection, *counts["selection"])

    lines += ["", "## Best cutoff per signal, chosen on the selection set", ""]
    for name in SIGNALS:
        safest, trade_off = best_points(sweep(selection, name))
        lines.append(f"- **{SIGNALS[name]['label']}**")
        lines.append(f"  - refusing nothing answerable: {describe(safest, *counts['selection'])}")
        lines.append(f"  - best trade-off: {describe(trade_off, *counts['selection'])}")

    lines += [
        "",
        "## Held-out check",
        "",
        f"Each cutoff below was picked without seeing these {sum(counts['held_out'])} questions.",
        "",
        "| choice | cutoff | answerable refused | unanswerable stopped | model calls avoided |",
        "| --- | --- | --- | --- | --- |",
    ]
    n_answer, n_refuse = counts["held_out"]
    for choice, result in scored:
        lines.append(
            f"| {choice['label']} | {choice['cutoff']} | {result['false_refusals']} of {n_answer} | "
            f"{result['caught']} of {n_refuse} | {result['caught']} of {n_refuse} |"
        )
    lines += failures(rows)

    (outdir / "sweep.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    figure_overlap(selection, held_out, outdir / "overlap.png")
    figure_sweep(selection, *counts["selection"], picked, outdir / "sweep.png")
    figure_held_out(held_out, scored, n_answer, n_refuse, outdir / "heldout.png")

    print(f"selection {sum(counts['selection'])} ({counts['selection'][0]} answerable, {counts['selection'][1]} unanswerable), "
          f"held-out {sum(counts['held_out'])} ({n_answer} answerable, {n_refuse} unanswerable)")
    for name in SIGNALS:
        safest, trade_off = best_points(sweep(selection, name))
        print(f"{SIGNALS[name]['label']}, chosen on the selection set:")
        print(f"  refusing nothing answerable: {describe(safest, *counts['selection'])}")
        print(f"  best trade-off: {describe(trade_off, *counts['selection'])}")
    print("\nheld out, scored once:")
    for choice, result in scored:
        print(f"  {choice['label']} at {choice['cutoff']}: refuses {result['false_refusals']} of {n_answer} answerable, "
              f"stops {result['caught']} of {n_refuse} unanswerable, {result['caught']} model calls avoided")
    print(f"\nwrote {outdir / 'sweep.md'}, {outdir / 'overlap.png'}, {outdir / 'sweep.png'}, {outdir / 'heldout.png'}")


if __name__ == "__main__":
    main()
