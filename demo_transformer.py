"""One-epoch CUDA smoke test. All generated files stay inside a temporary folder."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import pandas as pd

from demo import generate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    env = dict(os.environ, OMP_NUM_THREADS="2", MKL_THREADING_LAYER="SEQUENTIAL",
               MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONUTF8="1")
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        scripts = root / "code/src"
        scripts.mkdir(parents=True)
        for name in ["restore_transformer.py", "transformer_changes.json"]:
            shutil.copyfile(here / name, root / name)
        for name in ["config.py", "data_provider.py", "device_utils.py", "feature_scaler.py",
                     "improved_pipeline.py"]:
            shutil.copyfile(here / "code/src" / name, scripts / name)

        def run(*parts):
            subprocess.run([sys.executable, "-B", "-X", "utf8", *parts],
                           cwd=root, check=True, env=env)

        run("restore_transformer.py", str(args.baseline.resolve()))
        (root / "data").mkdir()
        generate(root / "data/train.csv", periods=360)
        with (scripts / "config.py").open("a", encoding="utf8") as fp:
            fp.write("\nconfig.update(num_epochs=1, batch_size=4, num_workers=0)\n")
        result = root / "output/result.csv"
        run("code/src/train.py")
        run("code/src/predict.py")
        assert result.stat().st_size > 0
        result.unlink()
        run("code/src/improved_pipeline.py", "--n-folds", "2", "--max-iter", "5",
            "--candidate-size", "12")
        frame = pd.read_csv(result)
        assert 1 <= len(frame) <= 5 and frame.stock_id.is_unique
        assert frame.weight.ge(0).all() and abs(frame.weight.sum() - 1) < 1e-7
        print("PASS | Transformer train, predict and rerank")


if __name__ == "__main__":
    main()
