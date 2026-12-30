"""Plot the final Stage2 walk-forward experiment without running any model.

Reads archived full-precision summary rows from stage2-summary.tsv and renders a horizontal bar chart of
mean window return per blend. Highlights the selected configuration and marks
the rank/gate heads that did not beat the plain regression head.

    python docs/results/plot_rank_attention.py --out docs/figures/rank-attention.png
"""

import argparse
from decimal import Decimal
from pathlib import Path

# Archived from logs/improved_rank_attention/experiment_summary.csv (2026-08-03).
# portfolio_return values are the mean per-fold window return; percentages below
# are these values multiplied by 100 for display only.
import csv
with (Path(__file__).with_name("stage2-summary.tsv")).open(encoding="utf-8", newline="") as source:
    SUMMARY = list(csv.DictReader(source, delimiter="\t"))
assert len(SUMMARY) == 12
ROWS = [(r["experiment_name"], r["portfolio_return"],
         "selected" if r["experiment_name"] == "regression_only+softmax_top5" else "rank") for r in SUMMARY]

WEEKS = "2026-06 至 2026-08"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("docs/figures/rank-attention.png"))
    args = parser.parse_args()

    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    names = {f.name for f in font_manager.fontManager.ttflist}
    cjk = next((n for n in ("Noto Sans CJK SC", "Source Han Sans SC", "Microsoft YaHei",
                            "PingFang SC", "Noto Sans CJK JP", "SimHei") if n in names), None)
    assert cjk, "Install a Simplified Chinese font (e.g. Noto Sans CJK) and refresh matplotlib."

    rows = sorted(ROWS, key=lambda r: Decimal(r[1]), reverse=True)
    labels = [r[0].split("+softmax_top5")[0] for r in rows]
    pct = [float(Decimal(r[1]) * 100) for r in rows]
    kind = [r[2] for r in rows]

    ink, secondary, soft = "#102B43", "#476079", "#C8D5DE"
    amber, teal = "#AE460E", "#006E70"

    fig, ax = plt.subplots(figsize=(12, 7), dpi=160, facecolor="white")
    fig.subplots_adjust(left=0.29, right=0.95, top=0.88, bottom=0.20)
    y = range(len(rows))
    colors = [teal if k == "selected" else (amber if k in ("rank", "rank_gate", "gate", "pos_gate", "pos") else "#98ABBA") for k in kind]
    ax.barh(list(y), pct, color=colors, height=0.62, zorder=3)
    for yi, v, lab, k in zip(y, pct, labels, kind):
        bold = k == "selected"
        ax.text(v + 0.03, yi, f"{v:.2f}%", va="center", fontsize=11,
                color=teal if bold else ink, fontweight="bold" if bold else "normal")
    ax.set_yticks(list(y))
    ax.set_yticklabels(labels, fontfamily=cjk, fontsize=11, color=ink)
    ax.invert_yaxis()
    ax.set_xlabel("平均窗口收益（% ，十折 walk-forward）", fontfamily=cjk, fontsize=12, color=ink)
    ax.set_title("Stage2 混合策略 · 十折滚动验证", fontfamily=cjk, fontsize=16, color=ink, fontweight="bold", pad=14)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(soft)
    ax.spines["bottom"].set_color(soft)
    ax.tick_params(colors=secondary, labelsize=10)
    ax.set_xlim(0, max(pct) * 1.16)
    ax.grid(axis="x", color="#E6EDF2", lw=0.8, zorder=0)

    note = "青绿：纯回归头，按平均窗口收益选中。橙色：其余融合方案。\n十折历史对照，候选 200、57 个特征；缺逐折上游训练截止日期，折外性未确认。"
    fig.text(0.04, 0.035, note, fontfamily=cjk, fontsize=11, color=secondary, va="bottom")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, format="png", dpi=160, facecolor="white",
                metadata={"Title": "HS300 Stage2 walk-forward blends, June-Aug 2026",
                          "Source": "MISAKI2636/hs300-weekly-ranking, improved_rank_attention"})
    plt.close(fig)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
