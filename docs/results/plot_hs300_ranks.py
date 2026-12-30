"""Plot two archived HS300 parameter sweeps without running any model.

Requires Python 3.10+, matplotlib and a CJK font. Run from the repository
root with the shipped sanitized table, or with the original two text logs:
    python docs/results/plot_hs300_ranks.py docs/results/weekly-ranks.tsv --out docs/figures/hs300-ranks.png
    python docs/results/plot_hs300_ranks.py <logs-dir> --out from-logs.png --tsv from-logs.tsv

The optional TSV includes the four logged parameters, status, run ID, exact
local score and competition rank for each week. No prices or paths are copied.
The chart uses the logged settings. It cannot verify the training cutoff.
"""

import argparse
import csv
import re
from collections import Counter
from decimal import Decimal
from pathlib import Path


WEEKS = [
    ("回测记录_8_12.txt", "2026-06-08", "2026-06-12"),
    ("回测记录_15_19.txt", "2026-06-15", "2026-06-19"),
]
HEADER = re.compile(
    r"^## \[(P[123]-\d+)/\d+\] candidate_size=(\d+), feature_mode=(\w+), "
    r"temperature=([\d.]+), blend=(\w+)[ \t]*$", re.M
)
SCORE = re.compile(r"^- 模型得分:[ \t]*([-+0-9.eE]+)([ \t]+\(修复:[^\n]*\))?[ \t]*$", re.M)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def parse_week(folder, spec):
    filename, start, end = spec
    text = (folder / filename).read_text(encoding="utf-8-sig")
    check(f"预测周 {start} ~ {end}" in text[:500], f"Unexpected dates in {filename}")
    headers = list(HEADER.finditer(text))
    check(len(headers) == text.count("## [P") == 90, f"Expected 90 runs in {filename}")
    runs = {}
    for i, match in enumerate(headers):
        body = text[match.end():headers[i+1].start() if i+1 < len(headers) else len(text)]
        run_id, size, mode, temp, blend = match.groups()
        key = (int(size), mode, Decimal(temp), blend)
        check(key not in runs, f"Duplicate parameters for {run_id} in {filename}")
        failed = "- 状态: 失败" in body
        values = SCORE.findall(body)
        check(len(values) == (0 if failed else 1), f"Ambiguous status in {filename} {run_id}")
        corrected = bool(values and values[0][1])
        check(corrected == (start == "2026-06-08" and run_id == "P3-3"),
              f"Recheck rescoring note for {run_id}")
        score = None if failed else Decimal(values[0][0])
        if score is not None:
            check(score.is_finite() and score > -900, f"Invalid score in {filename} {run_id}")
        reason = ""
        if failed:
            # The source stack is truncated: retain the observed stage, not an invented exception.
            reason = "feature_construction_failed_truncated_trace" if "infer_feature_columns" in body else "failed_reason_not_retained"
        runs[key] = (run_id, score, reason)
    check(len({entry[0] for entry in runs.values()}) == 90, "Duplicate run IDs")
    return runs


def read_tsv(source):
    weeks = [{}, {}]
    expected_ranks = [{}, {}]
    with source.open(encoding="utf-8-sig", newline="") as table:
        for row in csv.DictReader(table, delimiter="\t"):
            key = (int(row["candidate_size"]), row["feature_mode"],
                   Decimal(row["temperature"]), row["blend"])
            for i, (_, start, _) in enumerate(WEEKS):
                run_id, status, value, saved_rank = [
                    row[f"{start}_{field}"] for field in ("run", "status", "score", "rank")
                ]
                check(key not in weeks[i], f"Duplicate settings in {start}: {key}")
                score = Decimal(value) if value else None
                if score is not None:
                    check(score.is_finite() and score > -900, f"Invalid score in {start} {run_id}")
                expected = "failed" if score is None else "ok"
                if i == 0 and run_id == "P3-3":
                    check(score is not None, "P3-3 is missing the corrected score")
                    expected = "rescored_after_weight_normalization"
                check(status == expected, f"Unexpected status in {start} {run_id}")
                reason = row.get(f"{start}_failure_reason", "")
                weeks[i][key] = (run_id, score, reason)
                expected_ranks[i][key] = int(saved_rank) if saved_rank else None
    for week in weeks:
        check(len(week) == len({v[0] for v in week.values()}) == 90, "Check TSV size or run IDs")
    return weeks, expected_ranks


def load_records(source):
    if source.is_dir():
        first, second = [parse_week(source, week) for week in WEEKS]
        saved = None
    else:
        (first, second), saved = read_tsv(source)
    check(first.keys() == second.keys(), "The weekly parameter grids differ")
    valid = [k for k in first if first[k][1] is not None and second[k][1] is not None]
    for runs in (first, second):
        check(sum(v[1] is None for v in runs.values()) == 27, "Recheck failed run counts")
    check(len(valid) == 63, "Recheck paired sample size")
    # Competition ranking, equivalent to descending rank(method="min").
    ranks = [
        {k: 1 + sum(v[1] is not None and v[1] > week[k][1] for v in week.values()) for k in valid}
        for week in (first, second)
    ]
    if saved is not None:
        for calculated, archived in zip(ranks, saved):
            check(all(calculated.get(k) == r for k, r in archived.items()),
                  "Archived rank does not match scores. Check the input table.")
    paths = Counter((ranks[0][k], ranks[1][k]) for k in valid)
    # Sample-specific captions require exactly these two three-way ties.
    for side, pair, setting in [
        (0, (1, 50), (200, "engineered_plus_stage1", "return_focused")),
        (1, (32, 1), (150, "lean_stage1_raw", "default")),
    ]:
        winners = [k for k in valid if ranks[side][k] == 1]
        check(len(winners) == paths[pair] == 3, "Winner changed. Revise the chart labels.")
        check({(k[0], k[1], k[3]) for k in winners} == {setting}, "Winning settings changed")
        check({k[2] for k in winners} == {Decimal(t) for t in ("0.03", "0.05", "0.08")},
              "Winning temperatures changed")
    return first, second, ranks, paths


def export_tsv(dest, first, second, ranks):
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out, delimiter="\t", lineterminator="\n")
        header = ["candidate_size", "feature_mode", "temperature", "blend"]
        for _, start, _ in WEEKS:
            header.extend(f"{start}_{field}" for field in ("run", "status", "score", "rank", "failure_reason"))
        writer.writerow(header)
        for k in sorted(first):
            row = list(k)
            for week, r in zip((first, second), ranks):
                run_id, value, reason = week[k]
                status = "failed" if value is None else "ok"
                if week is first and run_id == "P3-3":
                    status = "rescored_after_weight_normalization"
                row.extend([run_id, status, value, r.get(k), reason])
            writer.writerow(row)


def render(paths, dest):
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    names = {f.name for f in font_manager.fontManager.ttflist}
    cjk = next((n for n in ("Noto Sans CJK SC", "Source Han Sans SC", "Microsoft YaHei",
                            "PingFang SC", "Noto Sans CJK JP", "SimHei") if n in names), None)
    check(cjk, "Install a Simplified Chinese font (e.g. Noto Sans CJK) and refresh matplotlib.")
    fig = plt.figure(figsize=(12, 7.1), dpi=160, facecolor="white")
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, 1200), ylim=(710, 0))
    ax.axis("off")
    ink, secondary, soft = "#102B43", "#476079", "#C8D5DE"
    amber, teal = "#AE460E", "#006E70"

    def label(x, y, text, size, color=ink, bold=False, align="left", font=None):
        ax.text(x, y, text, fontsize=size, fontfamily=font or cjk, color=color,
                fontweight="bold" if bold else "normal", ha=align, va="center", zorder=10)

    def rule(x1, y1, x2, y2, color, width, layer=1):
        ax.plot([x1, x2], [y1, y2], color=color, lw=width, solid_capstyle="round", zorder=layer)

    label(48, 40, "沪深 300   /   周度排序", 14, teal, True)
    label(1152, 40, "2026 年 6 月   ·   历史调参记录", 13, secondary, False, "right")
    label(46, 99, "同样 63 组配置，两周的最高分来自不同方案", 27.2, ink, True)
    rule(48, 148, 1152, 148, "#D6E0E8", 1)
    left, right = 306, 894
    for x, date in ((left, "6 月 8 日至 12 日"), (right, "6 月 15 日至 19 日")):
        label(x, 184, date, 16, ink, True, "center")

    def y(rank):
        return 240 + 5.05 * (rank - 1)

    for x in (left, right):
        rule(x, y(1), x, y(63), "#D9E2E9", 1)
    colors = {(1, 50): (amber, "o", "A 组 · 候选上限 200"), (32, 1): (teal, "D", "B 组 · 候选上限 150")}
    for pair in sorted(paths):
        if pair in colors:
            continue
        y0, y1 = map(y, pair)
        rule(left, y0, right, y1, soft, 1)
        ax.scatter([left, right], [y0, y1], s=18, color="#98ABBA", edgecolors="none", zorder=2)
    for pair, (color, marker, desc) in colors.items():
        y0, y1 = map(y, pair)
        rule(left, y0, right, y1, "white", 6, 3)
        rule(left, y0, right, y1, color, 3.6, 4)
        ax.scatter([left, right], [y0, y1], s=158, marker=marker, color=color,
                   edgecolors="white", linewidths=1.8, zorder=5)
        for x, rank, align in ((left-33, pair[0], "right"), (right+33, pair[1], "left")):
            label(x, y(rank)-8, f"并列第 {rank}", 20, color, True, align)
            label(x, y(rank)+30, desc, 13.5, secondary, False, align)
    rule(48, 588, 1152, 588, "#D6E0E8", 1)
    label(48, 624, "每周运行 90 组配置，63 组成功，27 组失败。图中按当周本地得分从高到低排名。", 14, ink, True)
    label(48, 666, "每条彩线代表 3 个得分相同的温度设置。灰线为其他配置，两周排名均相同的线会重合。", 13.5, secondary)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, format="png", dpi=160, facecolor="white",
                metadata={"Title": "HS300 weekly configuration ranks, June 2026",
                          "Source": "MISAKI2636/Quantitative-Stock-Forecasting-hs300, 49acfd5"})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="TSV file or directory of original sweep logs")
    parser.add_argument("--out", type=Path, default=Path("hs300-ranks.png"))
    parser.add_argument("--tsv", type=Path)
    args = parser.parse_args()
    if args.out.suffix.lower() != ".png" or (args.tsv and args.tsv.suffix.lower() != ".tsv"):
        parser.error("Use a .png figure and, optionally, a .tsv table.")
    if args.tsv and args.tsv.resolve() == args.source.resolve():
        parser.error("Choose a separate TSV output file to keep the original input.")
    first, second, ranks, paths = load_records(args.source)
    if args.tsv:
        export_tsv(args.tsv, first, second, ranks)
    render(paths, args.out)
    print(f"Paired settings: {sum(paths.values())}, unique rank paths: {len(paths)}. Saved {args.out}")


if __name__ == "__main__":
    main()
