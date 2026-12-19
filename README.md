# CryoRMSF

Predict residue-level root mean square fluctuation (RMSF) from a cryo-EM
density map and a fitted protein model. This inference package contains one
model (A5), its weights and a prepared 11YZ example. No MD labels are needed.

## Installation

Use Python 3.10 in a fresh environment. For CPU inference:

```bash
python -m pip install torch==2.9.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

Only raw-map processing requires [mkdssp](https://github.com/PDB-REDO/dssp)
(tested with 4.5.7). Activate its environment so that mkdssp can find its
libcifpp dictionaries. Use --dssp to specify a different executable path.

## Run the prepared example

Run from the repository root. Use a new output path for each run.

```bash
python predict.py --device cpu --pdb examples/11YZ/11YZ.pdb --sim examples/11YZ/sim.mrc --exp examples/11YZ/exp.mrc --features examples/11YZ/features.npz --output outputs/11YZ.csv
python tests/check_11yz.py outputs/11YZ.csv
```

The reference CSV contains 1,880 predictions from the original A5 CPU
implementation (batch size 32, four CPU threads). The check compares residue
keys in order and both numeric columns with absolute tolerance 1e-5.
Hardware and math libraries may affect floating-point results.

## Predict from an experimental map

Supply an aligned, single-model PDB, an isotropic MRC/CCP4 map and its
resolution in angstroms. CryoRMSF does not fit the structure into the map.
For 11YZ, decompress the [EMD-76206 primary volume](https://www.ebi.ac.uk/emdb/EMD-76206)
to inputs/emd_76206.map and choose a new output directory.

```bash
python predict.py raw --device cpu --pdb examples/11YZ/11YZ.pdb --experimental-map inputs/emd_76206.map --resolution 2.77 --output-dir outputs/11YZ_raw
```

This writes predictions.csv and the generated inputs under prepared/.
Regenerating features and maps can introduce small numerical differences
from the bundled prepared example. The regression check targets the bundled inputs.

## Output

Each row identifies a residue by PDB, chain, residue number and insertion code.
The network predicts log10(1 + RMSF). The pred_rmsf_angstrom column contains
max(0, 10^pred_log10 - 1) in angstroms. Only residues with features are scored.
The 63 benchmark accessions are listed in [test_samples.csv](data/test_samples.csv).

Add `--output-pdb outputs/11YZ_rmsf.pdb` to either prediction command to also
export a structure for coloring by B-factor in PyMOL or ChimeraX. The output
is a copy of the input PDB. Each scored residue's predicted RMSF (Å) is written
to the B-factor field of all its `ATOM` records, matched by chain, residue number,
and insertion code. These values are **not experimental B-factors**. Unscored
residues and `HETATM` records retain their original B-factors; use the CSV to
identify scored residues when coloring partially scored structures. The PDB
stores values to two decimal places; use the unchanged CSV for quantitative
analysis. Use a new path distinct from the CSV for each PDB output.
