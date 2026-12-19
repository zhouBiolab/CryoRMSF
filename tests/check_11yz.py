"""Check 11YZ predictions against a reference CSV and optional mapped PDB."""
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


def check_mapping(source, mapped, keys, values):
    expected = {key[1:]: f"{value:6.2f}".encode("ascii")
                for key, value in zip(keys, values[:, 1])}
    seen = set()
    changed_atoms = 0
    for original, output in zip(source.read_bytes().splitlines(keepends=True),
                                mapped.read_bytes().splitlines(keepends=True), strict=True):
        if original.startswith(b"ATOM  "):
            chain = original[21:22].decode("ascii").strip()
            resseq = int(original[22:26])
            icode = original[26:27].decode("ascii").strip()
            key = chain, resseq, icode
            if key in expected:
                if output != original[:60] + expected[key] + original[66:]:
                    raise ValueError(f"Incorrect PDB mapping for {key!r}")
                changed_atoms += 1
                seen.add(key)
                continue
        if output != original:
            raise ValueError("An unscored or non-ATOM record was changed")
    if seen != expected.keys():
        raise ValueError("Some predicted residues were not mapped")
    print(f"PDB mapping passed for {len(seen)} residues and {changed_atoms} atom records.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--reference", type=Path, help="Use a same-mode reference CSV instead of the bundled reference")
    parser.add_argument("--mapped-pdb", type=Path)
    args = parser.parse_args()
    example = Path(__file__).resolve().parents[1] / "examples/11YZ"
    keys, expected = read_predictions(args.reference or example / "expected_predictions.csv")
    actual_keys, actual = read_predictions(args.predictions)
    if keys != actual_keys:
        raise ValueError("Residue identities or order differ from the 11YZ reference")
    np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=0)
    print(f"1880 residues passed. Max absolute differences (log10, Å): {abs(actual - expected).max(0)}")
    if args.mapped_pdb is not None:
        check_mapping(example / "11YZ.pdb", args.mapped_pdb, actual_keys, actual)
