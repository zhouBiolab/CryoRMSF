# CryoRMSF

Predicting protein flexibility from cryo-EM density maps with a dynamic density prior

[Overview](#overview) · [Installation](#installation) · [Data](#data) · [Usage](#usage) · [Results](#results) · [Contact](#contact)

## Overview

CryoRMSF predicts residue-level RMSF from a cryo-EM map and its aligned PDB model. This repository provides the inference code, A5 weights, and an example. RMSF labels and MD trajectories are not needed for prediction.

## Installation

Use Linux and Python 3.10. The commands below install the CPU build:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.9.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

Raw-map preprocessing also needs [mkdssp](https://github.com/PDB-REDO/dssp) on your PATH (tested with 4.5.7).

## Data

- [Test samples](data/test_samples.csv): 63 structures, with [PDB](https://www.rcsb.org/) and [EMDB](https://www.ebi.ac.uk/emdb/) accessions.
- [11YZ example](examples/11YZ/): PDB, prepared density maps and residue features.
- The full benchmark and ablation tables are in the separate `CryoRMSF_Supplementary_Data.zip` archive. A public link has not yet been assigned.

## Usage

Run the bundled 11YZ example without DSSP:

```bash
mkdir -p outputs
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python predict.py --device cpu \
  --pdb examples/11YZ/11YZ.pdb --sim examples/11YZ/sim.mrc \
  --exp examples/11YZ/exp.mrc --features examples/11YZ/features/11YZ/11YZ.npz \
  --ckpt weights/cryormsf_a5.pth --output outputs/11YZ_predictions.csv
```

Or download the [primary volume for EMD-76206](https://www.ebi.ac.uk/emdb/EMD-76206) and place the decompressed map at `inputs/emd_76206.map`. Supply an already aligned PDB and the reported map resolution in Å.

```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python predict.py raw --device cpu \
  --pdb examples/11YZ/11YZ.pdb --experimental-map inputs/emd_76206.map \
  --resolution 2.77 --output-dir outputs/11YZ_raw
```

## Results

- Manuscript cases: [8U1L](results/8U1L/), [8I4V](results/8I4V/), [8WFZ](results/8WFZ/), and [11YZ](results/11YZ/).
- Each folder contains `residue_rmsf.csv` (MD reference and predicted RMSF in Å) and `metrics.csv` (whole-structure scores). For the 8WFZ chain-D plot, select chain D in the residue table.

## Contact

Use GitHub Issues for questions or bug reports once the repository is public.
Release terms for the code, weights, and data have not yet been assigned.
