"""Read a prepared two-map example and build strictly aligned C-alpha patches."""
from pathlib import Path
from typing import Dict, Tuple

from Bio.PDB import PDBParser
import mrcfile
import numpy as np
import torch
from torch.utils.data import Dataset

from features import FEATURE_NAMES
from network import FEATURE_DIM, HALO, PATCH_SIZE


def xyz_to_ijk(xyz: np.ndarray, origin: np.ndarray, apix: float):
    idx = np.round((xyz - origin) / apix).astype(int)
    return int(idx[0]), int(idx[1]), int(idx[2])


def crop_with_halo(vol: np.ndarray, center_ijk: Tuple[int, int, int], size: int, halo: int):
    i0, j0, k0 = center_ijk
    half = size // 2
    xs = np.arange(i0 - (half + halo), i0 + (half + halo))
    ys = np.arange(j0 - (half + halo), j0 + (half + halo))
    zs = np.arange(k0 - (half + halo), k0 + (half + halo))
    xs = np.clip(xs, 0, vol.shape[2] - 1)
    ys = np.clip(ys, 0, vol.shape[1] - 1)
    zs = np.clip(zs, 0, vol.shape[0] - 1)
    return vol[np.ix_(zs, ys, xs)]


def load_pdb_ca_dict(pdb_path: Path) -> Dict[Tuple[str, int, str], np.ndarray]:
    parser = PDBParser(QUIET=True)
    st = parser.get_structure("s", str(pdb_path))
    if len(st) != 1:
        raise ValueError("CryoRMSF requires a PDB with one atomic model")
    d = {}
    for ch in st.get_chains():
        for res in ch:
            het, resseq, icode = res.id
            if het.strip():
                continue
            icode = (icode or "").strip()
            if "CA" in res:
                d[(ch.id.strip(), int(resseq), icode)] = res["CA"].get_coord().astype(np.float32)
    return d


def read_prepared_map(path: Path):
    with mrcfile.open(path) as m:
        axes = (m.header.mapc.item(), m.header.mapr.item(), m.header.maps.item())
        apix = np.asarray(m.voxel_size.tolist(), dtype=np.float32)
        origin = np.asarray(m.header.origin.tolist(), dtype=np.float32)
        volume = np.array(m.data, dtype=np.float32, copy=True)
    if axes != (1, 2, 3) or volume.ndim != 3:
        raise ValueError(f"Expected a prepared MRC volume with canonical axes: {path}")
    if (not np.isfinite(apix).all() or apix[0] <= 0 or not np.allclose(apix, apix[0])
            or not np.isfinite(origin).all() or not np.isfinite(volume).all()):
        raise ValueError(f"Invalid prepared voxel grid: {path}")
    return volume, origin, float(apix[0])


class ResiduePatches(Dataset):
    """One PDB, two prepared maps, and an ordered feature matrix; no targets."""

    def __init__(self, pdb: Path, sim: Path, exp: Path, features: Path):
        with np.load(features, allow_pickle=False) as data:
            if not np.array_equal(data["feat_names"], FEATURE_NAMES):
                raise ValueError("Unexpected feature names or column order")
            columns = (data["chain"], data["resseq"], data["icode"])
            self.features = np.asarray(data["feat"], dtype=np.float32)
        if len({len(col) for col in columns}) != 1 or any(col.ndim != 1 for col in columns):
            raise ValueError("Feature identifier arrays must be equally sized vectors")
        self.keys = [(str(c).strip(), int(r), str(i).strip()) for c, r, i in zip(*columns)]
        if (not self.keys or len(set(self.keys)) != len(self.keys)
                or self.features.shape != (len(self.keys), FEATURE_DIM)
                or not np.isfinite(self.features).all()):
            raise ValueError("Expected unique residue identities and 54 finite features per residue")
        ca = load_pdb_ca_dict(pdb)
        if missing := set(self.keys) - set(ca):
            raise ValueError(f"{len(missing)} feature residues have no matching C-alpha in the PDB")
        if len(ca) != len(self.keys):
            print(f"Excluded {len(ca) - len(self.keys)} C-alpha residues without features")
        self.coords = [ca[k] for k in self.keys]
        self.maps = []
        for path in (sim, exp):
            volume, origin, apix = read_prepared_map(path)
            centers = np.rint((np.asarray(self.coords) - origin) / apix)
            inside = (centers >= 0) & (centers < volume.shape[::-1])
            if not inside.all():
                raise ValueError(f"C-alpha centers outside {path}. Check PDB/map alignment")
            self.maps.append((volume, origin, apix))

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, index):
        xyz = self.coords[index]
        patches = [crop_with_halo(vol, xyz_to_ijk(xyz, origin, apix), PATCH_SIZE, HALO)
                   for vol, origin, apix in self.maps]
        return torch.from_numpy(np.stack(patches, axis=0)), torch.from_numpy(self.features[index]), index
