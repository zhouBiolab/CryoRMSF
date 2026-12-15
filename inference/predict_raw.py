"""Predict residue RMSF from an aligned PDB and an unprocessed cryo-EM map."""
import argparse
from pathlib import Path

from .predict import run
from preprocessing.prepare_inputs import add_input_arguments, prepare


DEFAULT_WEIGHTS = Path(__file__).resolve().parents[1] / "weights" / "cryormsf_a5.pth"


def predict_raw(pdb, experimental_map, resolution, output_dir, dssp="mkdssp",
                ckpt=DEFAULT_WEIGHTS, batch_size=32, device="auto"):
    """Prepare the inputs and run the existing label-free A5 predictor."""
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {output_dir}")
    if not ckpt.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt}")
    if batch_size < 1:
        raise ValueError("Batch size must be positive")

    prepared = output_dir / "prepared"
    prepare(pdb, experimental_map, resolution, prepared, dssp=dssp)
    output = output_dir / "predictions.csv"
    run(pdb=pdb, sim=prepared / "sim.mrc", exp=prepared / "exp.mrc",
        features=prepared / "features" / pdb.stem / f"{pdb.stem}.npz",
        ckpt=ckpt, output=output, batch_size=batch_size, device=device)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(prog="predict.py raw", description=__doc__)
    add_input_arguments(parser)
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_WEIGHTS,
                        help="A5 weights (default: bundled checkpoint)")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    try:
        output = predict_raw(**vars(parser.parse_args(argv)))
    except (OSError, ValueError) as exc:
        parser.exit(1, f"error: {exc}\n")
    print(f"Predictions: {output}")


if __name__ == "__main__":
    main()
