"""Compare an 11YZ prepared-mode prediction CSV with the CPU reference."""
import argparse
import csv
from pathlib import Path

import numpy as np


def read_predictions(path):
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    keys = [(r["pdb"], r["chain"], int(r["resseq"]), r["icode"]) for r in rows]
    values = np.array([[r["pred_log10"], r["pred_rmsf_angstrom"]] for r in rows], dtype=float)
    if len(set(keys)) != 1880 or len(keys) != 1880:
        raise ValueError(f"{path}: expected 1880 unique residues")
    if not np.isfinite(values).all() or (values[:, 1] < 0).any():
        raise ValueError(f"{path}: invalid predictions")
    return keys, values


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    args = parser.parse_args()
    example = Path(__file__).resolve().parents[1] / "examples/11YZ"
    keys, expected = read_predictions(example / "expected_predictions.csv")
    actual_keys, actual = read_predictions(args.predictions)
    if keys != actual_keys:
        raise ValueError("Residue identities or order differ from the 11YZ reference")
    np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=0)
    print(f"1880 residues passed. Max absolute differences (log10, Å): {abs(actual - expected).max(0)}")
