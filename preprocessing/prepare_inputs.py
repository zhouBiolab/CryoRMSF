"""Prepare CryoRMSF inputs from one PDB and an aligned experimental map."""
import argparse
import shutil
from pathlib import Path

from . import density, features


def write_prepared(grid, apix, origin, pdb, path, use_pdb):
    grid, apix, origin = density.preprocess_volume(grid, apix, origin, 1.5)
    box = density.bbox_from_pdb(str(pdb), origin, apix, grid.shape) if use_pdb else None
    if box is None:
        box = density.bbox_from_density(grid, 0.0)
    if box is None:
        raise ValueError(f"Could not determine the density bounding box for {path}")
    z0, z1, y0, y1, x0, x1 = density.apply_pad(box, 24, grid.shape)
    new_origin = origin.copy()
    new_origin[0] += x0 * apix
    new_origin[1] += y0 * apix
    new_origin[2] += z0 * apix
    density.save_mrc_file(grid[z0:z1, y0:y1, x0:x1], apix, str(path), new_origin)


def prepare(pdb, experimental_map, resolution, output_dir, dssp="mkdssp"):
    """Write the two prepared MRC maps and the residue-feature NPZ."""
    if not pdb.is_file() or not experimental_map.is_file():
        raise FileNotFoundError("PDB and experimental map must be existing files")
    if not 0 < resolution < float("inf"):
        raise ValueError("Resolution must be finite and positive")
    if shutil.which(dssp) is None:
        raise FileNotFoundError(f"DSSP executable not found: {dssp}")
    output_dir.mkdir(parents=True, exist_ok=False)
    features.process_one_structure(pdb, output_dir / "features" / pdb.stem, dssp)
    simulated, origin = density.pdb_to_volume(pdb, resolution, box=128, apix=1.0)
    write_prepared(simulated, 1.0, origin, pdb, output_dir / "sim.mrc", False)
    exp, apix, origin = density.load_mrc_file(str(experimental_map))
    write_prepared(exp, apix, origin, pdb, output_dir / "exp.mrc", True)


def add_input_arguments(parser):
    parser.add_argument("--pdb", type=Path, required=True)
    parser.add_argument("--experimental-map", type=Path, required=True)
    parser.add_argument("--resolution", type=float, required=True,
                        help="Experimental reconstruction resolution in angstroms")
    parser.add_argument("--dssp", default="mkdssp", help="DSSP executable name or path")
    parser.add_argument("--output-dir", type=Path, required=True, help="New output directory")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_input_arguments(parser)
    args = parser.parse_args()
    try:
        prepare(**vars(args))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
