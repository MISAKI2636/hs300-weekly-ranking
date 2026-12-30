"""Recompute the nine window/seed submission_score records (stdlib only)."""
from pathlib import Path
from statistics import mean

seeds = (42, 2024, 3407)
scores = {}
for window in (20, 40, 60):
    scores[window] = []
    for seed in seeds:
        path = Path(f"validation/records/window_{window}/seed_{seed}/final_score.txt")
        lines = path.read_text(encoding="utf-8").replace("\\n", "\n").splitlines()
        fields = dict(line.split(": ", 1) for line in lines if line)
        assert fields["Selection metric"] == "submission_score"
        scores[window].append(float(fields["Best score"]))

best = [max(column) for column in zip(*scores.values())]
expected = {20: (0.029477, 0.021815, 2), 40: (0.024462, 0.014408, 1), 60: (0.014639, 0.024977, 0)}
for window, row in scores.items():
    mean_v = round(mean(row), 6)
    range_v = round(max(row) - min(row), 6)
    wins = sum(x == y for x, y in zip(row, best))
    exp_mean, exp_range, exp_wins = expected[window]
    assert (mean_v, range_v, wins) == (exp_mean, exp_range, exp_wins), (window, mean_v, range_v, wins)
    print(window, f"{mean_v:.6f}", f"{range_v:.6f}", wins)
print("ALL OK")
