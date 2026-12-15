"""Label-free inference from two prepared maps and a residue-feature file."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .inputs import ResiduePatches
from model.network import HALO, PATCH_SIZE, PATCH_WIDTH, center_gaussian, load_a5
from model.network import pooled_prob_from_volumes, up_to_total


@torch.inference_mode()
def run(pdb, sim, exp, features, ckpt, output, batch_size=32, device="auto"):
    if output.exists():
        raise FileExistsError(output)
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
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
        maps, attention = model(x.to(device).contiguous(), feature.to(device))
        prediction = pooled_prob_from_volumes(
            [up_to_total(maps[-1], PATCH_WIDTH)], up_to_total(attention, PATCH_WIDTH),
            center.expand(len(index), -1, -1, -1, -1), HALO, PATCH_SIZE,
        )[-1].reshape(-1).cpu().numpy()
        if not np.isfinite(prediction).all():
            raise ValueError("Non-finite model output")
        for i, log_value in zip(index.tolist(), prediction.tolist()):
            rmsf = max(0.0, 10.0 ** log_value - 1.0)
            rows.append((pdb.stem, *dataset.keys[i], log_value, rmsf))
    if [row[1:4] for row in rows] != dataset.keys:
        raise RuntimeError("Unexpected change in residue identities or order")
    with output.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["pdb", "chain", "resseq", "icode", "pred_log10", "pred_rmsf_angstrom"])
        writer.writerows(rows)
    print(f"Wrote {len(rows)} predictions. No RMSF labels were read.")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Use 'predict.py raw --help' for original experimental maps.",
    )
    for name in ("pdb", "sim", "exp", "features", "ckpt", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    run(**vars(parser.parse_args(argv)))


if __name__ == "__main__":
    main()
