"""Label-free inference from two prepared maps and a residue-feature file."""
import argparse
import csv
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from inputs import ResiduePatches
from network import HALO, PATCH_SIZE, PATCH_WIDTH, center_gaussian, load_a5
from network import pool, up_to_total


def mapped_pdb(pdb, rows):
    values = {}
    for _, chain, resseq, icode, _, rmsf in rows:
        value = f"{rmsf:6.2f}"
        if len(value) != 6:
            raise ValueError(f"Predicted RMSF does not fit the PDB B-factor field: {rmsf}")
        values[chain, resseq, icode] = value.encode("ascii")
    mapped, unscored, lines = set(), set(), []
    for line in pdb.read_bytes().splitlines(keepends=True):
        if line.startswith(b"ATOM  "):
            key = (line[21:22].decode("ascii").strip(), int(line[22:26]),
                   line[26:27].decode("ascii").strip())
            if key in values:
                if len(line.rstrip(b"\r\n")) < 66:
                    raise ValueError(f"Missing B-factor field for PDB residue {key!r}")
                line = line[:60] + values[key] + line[66:]
                mapped.add(key)
            else:
                unscored.add(key)
        lines.append(line)
    if missing := values.keys() - mapped:
        raise ValueError(f"No PDB ATOM records for {len(missing)} scored residues")
    return b"".join(lines), len(mapped), len(unscored)


@torch.inference_mode()
def run(pdb, sim, exp, features, output, ckpt, batch_size, device, output_pdb=None):
    if output.exists():
        raise FileExistsError(output)
    if output_pdb is not None:
        if output_pdb.resolve() == output.resolve():
            raise ValueError("CSV and PDB outputs must be different files")
        if output_pdb.exists():
            raise FileExistsError(output_pdb)
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dataset = ResiduePatches(pdb, sim, exp, features)
    model = load_a5(ckpt, device)
    print("A5 checkpoint loaded with strict key and shape checking.")
    center = np.zeros((PATCH_WIDTH,) * 3, dtype=np.float32)
    core = slice(HALO, HALO + PATCH_SIZE)
    center[core, core, core] = center_gaussian(size=PATCH_SIZE, sigma=1.5)
    center = torch.from_numpy(center)[None, None].to(device)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    rows = []
    for x, feature, index in loader:
        volume, attention = model(x.to(device).contiguous(), feature.to(device))
        prediction = pool(
            up_to_total(volume, PATCH_WIDTH), up_to_total(attention, PATCH_WIDTH), center
        ).reshape(-1).cpu().numpy()
        if not np.isfinite(prediction).all():
            raise ValueError("Non-finite model output")
        for i, log_value in zip(index.tolist(), prediction.tolist()):
            rmsf = max(0.0, 10.0 ** log_value - 1.0)
            rows.append((pdb.stem, *dataset.keys[i], log_value, rmsf))
    if [row[1:4] for row in rows] != dataset.keys:
        raise RuntimeError("Unexpected change in residue identities or order")
    if output_pdb is not None:
        pdb_bytes, n_mapped, n_unscored = mapped_pdb(pdb, rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["pdb", "chain", "resseq", "icode", "pred_log10", "pred_rmsf_angstrom"])
        writer.writerows(rows)
    print(f"Wrote {len(rows)} predictions. No RMSF labels were read.")
    if output_pdb is not None:
        output_pdb.parent.mkdir(parents=True, exist_ok=True)
        with output_pdb.open("xb") as handle:
            handle.write(pdb_bytes)
        print(f"Wrote {output_pdb}: {n_mapped} residues mapped; "
              f"original B-factors retained for {n_unscored} unscored ATOM residues.")


def prepare(args):
    from density import load_mrc_file, pdb_to_volume, write_prepared
    from features import write_features

    if not args.experimental_map.is_file() or not args.pdb.is_file():
        raise FileNotFoundError("Missing experimental map or PDB")
    if not 0 < args.resolution < float("inf"):
        raise ValueError("Resolution must be finite and positive")
    if not shutil.which(args.dssp):
        raise FileNotFoundError(f"DSSP executable not found: {args.dssp}")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    folder = args.output_dir / "prepared"
    folder.mkdir()
    features = folder / "features.npz"
    sim, exp = folder / "sim.mrc", folder / "exp.mrc"
    write_features(args.pdb, features, args.dssp)
    grid, origin = pdb_to_volume(args.pdb, args.resolution, box=128, apix=1.0)
    write_prepared(grid, 1.0, origin, args.pdb, sim, False)
    write_prepared(*load_mrc_file(str(args.experimental_map)), args.pdb, exp, True)
    return sim, exp, features, args.output_dir / "predictions.csv"


def main():
    parser = argparse.ArgumentParser(description="Predict residue RMSF in angstroms.")
    raw = sys.argv[1:2] == ["raw"]
    if raw:
        parser.prog += " raw"
        parser.add_argument("--experimental-map", type=Path, required=True)
        parser.add_argument("--resolution", type=float, required=True, help="Resolution in angstroms")
        parser.add_argument("--output-dir", type=Path, required=True)
        parser.add_argument("--dssp", default="mkdssp")
    else:
        parser.epilog = "For original maps, run python predict.py raw --help"
        for name in ("sim", "exp", "features", "output"):
            parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--pdb", type=Path, required=True)
    parser.add_argument("--output-pdb", type=Path,
                        help="Write optional PDB copy with predicted RMSF (Å) in B-factor fields")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--ckpt", type=Path,
                        default=Path(__file__).resolve().parent / "weights/cryormsf_a5.pth")
    args = parser.parse_args(sys.argv[2:] if raw else sys.argv[1:])
    if not args.ckpt.is_file() or args.batch_size < 1:
        parser.error("Provide an existing checkpoint and a positive batch size")
    inputs = prepare(args) if raw else (args.sim, args.exp, args.features, args.output)
    run(args.pdb, *inputs, args.ckpt, args.batch_size, args.device, args.output_pdb)


if __name__ == "__main__":
    main()
