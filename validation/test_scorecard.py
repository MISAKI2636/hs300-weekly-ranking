"""本次整理新增的离线一致性测试。"""
import unittest
from decimal import Decimal
import scorecard as sc


class ValidationStudy(unittest.TestCase):
    def test_both_line_formats(self):
        text = "Best epoch: 3\nSelection metric: submission_score\nBest score: -0.012345\n"
        for value in (text, text.replace("\n", "\\n")):
            self.assertEqual(sc.parse(value), (3, Decimal("-0.012345")))

    def test_wrong_metric(self):
        with self.assertRaises(ValueError):
            sc.parse("Best epoch: 2\nSelection metric: final_score\nBest score: 0.10")

    def test_table(self):
        data = sc.load(sc.ROOT / "records")
        self.assertEqual(len(data), 9)
        self.assertEqual(data[20, 42], (14, Decimal("0.040093")))
        rows = list(sc.summary(data))
        self.assertEqual([sc.fmt(row[-2]) for row in rows], ["0.029477", "0.024462", "0.014639"])
        self.assertEqual([max(sc.WINDOWS, key=lambda w: data[w, seed][1]) for seed in sc.SEEDS], [20, 40, 20])


if __name__ == "__main__":
    unittest.main()
