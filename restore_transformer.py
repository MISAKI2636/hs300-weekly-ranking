"""Apply only the team's changes to an independently obtained contest baseline."""
import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
FILES = ["train.py", "predict.py", "model.py", "utils.py"]


def fingerprint(value):
    return hashlib.sha256(value.encode("utf8")).hexdigest()


def build(source, changes):
    if fingerprint(source) != changes["baseline"]:
        raise ValueError("Baseline version mismatch. Check the SHA-256 in transformer_changes.json")
    rows = source.splitlines(keepends=True)
    for start, stop, replacement in reversed(changes["edits"]):
        rows[start:stop] = replacement
    result = "".join(rows)
    if fingerprint(result) != changes["result"]:
        raise ValueError("Reconstruction failed")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path, help="Path to the competition baseline root")
    args = parser.parse_args()
    patch = json.loads((HERE / "transformer_changes.json").read_text(encoding="utf8"))
    prepared = {}
    for name in FILES:
        src = args.baseline / "code" / "src" / name
        target = HERE / "code" / "src" / name
        result = build(src.read_text(encoding="utf-8-sig"), patch[name])
        if target.is_symlink() or target.resolve().parent != HERE / "code" / "src":
            raise ValueError(f"Refusing redirected path: {name}")
        if target.exists():
            if result != target.read_text(encoding="utf8"):
                raise FileExistsError(f"Refusing to overwrite {name}")
            continue
        prepared[target] = result
    for target, content in prepared.items():
        with target.open("x", encoding="utf8", newline="\n") as fp:
            fp.write(content)
    print("Verified all four Transformer modules. Files created:", len(prepared))


if __name__ == "__main__":
    main()
