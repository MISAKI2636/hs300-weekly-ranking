"""本次整理新增。只读取已保存的验证分，不访问行情、网络或模型。"""
from __future__ import annotations

import argparse
import csv
import io
import re
from decimal import Decimal
from itertools import product
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
WINDOWS = (20, 40, 60)
SEEDS = (42, 2024, 3407)
PATTERN = re.compile(
    r"Best epoch: (\d+)\s+Selection metric: submission_score\s+Best score: (-?\d+\.\d+)"
)


def parse(text):
    # 旧日志中存在字面量反斜杠 n。只在内存中规范化，原件不变。
    m = PATTERN.fullmatch(text.replace("\\n", "\n").strip())
    if not m or int(m[1]) < 1:
        raise ValueError("日志格式、轮次或评分指标不符")
    return int(m[1]), Decimal(m[2])


def load(folder):
    expected = {
        folder / f"window_{w}/seed_{s}/final_score.txt": (w, s)
        for w, s in product(WINDOWS, SEEDS)
    }
    if set(folder.rglob("*.txt")) != set(expected):
        raise ValueError("需要完整且唯一的 3 × 3 记录")
    return {pair: parse(p.read_text(encoding="utf-8")) for p, pair in expected.items()}


def summary(records):
    for w in WINDOWS:
        scores = [records[w, s][1] for s in SEEDS]
        yield w, *scores, mean(scores), max(scores) - min(scores)


def fmt(value):
    return f"{value:.6f}"


def as_csv(rows):
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["window", *(f"seed_{s}" for s in SEEDS), "mean", "range"])
    for w, *values in rows:
        writer.writerow([w, *map(fmt, values)])
    return buf.getvalue()


def chart(rows):
    # Each line joins observations with the same random seed, not dates.
    colors = ["#126C68", "#AD4A1F", "#4B55A4"]
    shape = ["circle", "square", "diamond"]
    floor, ceiling = Decimal("0"), Decimal("0.05")
    if any(not floor <= v <= ceiling for row in rows for v in row[1:4]):
        raise ValueError("数值超出这组实验的绘图范围，请调整坐标轴")

    def y(v):
        return 326 - float(v) * 4600

    def mark(x, yy, k):
        if shape[k] == "circle":
            geo = f'circle cx="{x}" cy="{yy}" r="6"'
        elif shape[k] == "square":
            geo = f'rect x="{x-6}" y="{yy-6}" width="12" height="12"'
        else:
            geo = f'path d="M{x} {yy-8} l8 8 -8 8 -8 -8Z"'
        return f'<{geo} fill="{colors[k]}" stroke="white" stroke-width="1.5"/>'

    elements = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="820" height="402" viewBox="0 0 820 402">',
        '<title>Best validation score by window length and seed</title>',
        '<rect width="820" height="402" fill="#fbfcfe" rx="12"/>',
        '<g font-family="Arial, sans-serif" fill="#182e46">',
        '<text x="38" y="40" font-size="23" font-weight="bold">Best validation score</text>',
        '<text x="38" y="66" font-size="15" fill="#516578">HS300   /   9 runs   /   One observation per window and seed</text>',
    ]
    for tick in range(6):
        yy = y(Decimal(tick) / 100)
        elements.append(f'<path d="M90 {yy} H754" stroke="#d4dee8"/>')
        elements.append(f'<text x="73" y="{yy+5}" text-anchor="end" font-size="14">{tick/100:.2f}</text>')
    xx = [144, 417, 690]
    for x, row in zip(xx, rows):
        elements.append(f'<text x="{x}" y="352" text-anchor="middle" font-size="15">{row[0]}</text>')
    for k, seed in enumerate(SEEDS):
        x0 = 480 + k * 110
        elements.extend([mark(x0, 39, k), f'<text x="{x0+13}" y="44" font-size="14">seed {seed}</text>'])
        points = [(x, y(row[k+1])) for x, row in zip(xx, rows)]
        path = " ".join(f"{x},{yy}" for x, yy in points)
        elements.append(f'<polyline points="{path}" fill="none" stroke="{colors[k]}" stroke-width="2.6"/>')
        for x, yy in points:
            elements.append(mark(x, yy, k))
    elements.extend(['<text x="417" y="383" font-size="16" text-anchor="middle">Lookback window (trading days)</text>', '</g></svg>'])
    return "\n".join(elements) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="重新生成当前目录下的两份派生文件")
    args = parser.parse_args()
    records = load(ROOT / "records")
    rows = list(summary(records))
    print(as_csv(rows), end="")
    files = {"summary.csv": as_csv(rows), "scores.svg": chart(rows)}
    for name, contents in files.items():
        target = ROOT / name
        if target.is_symlink() or target.resolve().parent != ROOT or (target.exists() and target.stat().st_nlink != 1):
            raise SystemExit("Unsafe output path")
        if args.write:
            target.write_bytes(contents.encode("utf-8"))
        elif not target.exists() or target.read_text(encoding="utf-8") != contents:
            raise SystemExit(f"Mismatch: {name}")
    print("Generated 2 files" if args.write else "Verified 9 records, summary and chart")


if __name__ == "__main__":
    main()
