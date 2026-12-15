"""Compute and save the ordered 54-dimensional A5 residue representation."""
from __future__ import annotations

import csv
import math
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
from Bio.PDB import MMCIFParser, NeighborSearch, PDBParser
from Bio.PDB.DSSP import DSSP


AA_LIST = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX = {aa: i for i, aa in enumerate(AA_LIST)}
SS3_LIST = ["H", "E", "C"]
SS3_TO_IDX = {x: i for i, x in enumerate(SS3_LIST)}

AA_HYDRO = {
    "A": 1.8,
    "C": 2.5,
    "D": -3.5,
    "E": -3.5,
    "F": 2.8,
    "G": -0.4,
    "H": -3.2,
    "I": 4.5,
    "K": -3.9,
    "L": 3.8,
    "M": 1.9,
    "N": -3.5,
    "P": -1.6,
    "Q": -3.5,
    "R": -4.5,
    "S": -0.8,
    "T": -0.7,
    "V": 4.2,
    "W": -0.9,
    "Y": -1.3,
}

AA_CHARGE = {
    "D": -1.0,
    "E": -1.0,
    "K": 1.0,
    "R": 1.0,
    "H": 1.0,
}


_pdb_parser = PDBParser(QUIET=True)
_cif_parser = MMCIFParser(QUIET=True)
CA_LOOKUP_GLOBAL: Dict[Tuple[str, int, str], np.ndarray] = {}


def aa_one_hot(aa: str) -> np.ndarray:
    out = np.zeros(len(AA_LIST), dtype=np.float32)
    aa = str(aa).strip().upper()
    if aa in AA_TO_IDX:
        out[AA_TO_IDX[aa]] = 1.0
    return out


def ss8_to_ss3(ss_raw: str) -> str:
    ss_raw = str(ss_raw).strip().upper()
    if ss_raw in {"H", "G", "I"}:
        return "H"
    if ss_raw in {"E", "B"}:
        return "E"
    return "C"


def ss3_one_hot(ss3: str) -> np.ndarray:
    out = np.zeros(len(SS3_LIST), dtype=np.float32)
    ss3 = str(ss3).strip().upper()
    out[SS3_TO_IDX.get(ss3, SS3_TO_IDX["C"])] = 1.0
    return out


def aa_hydro(aa: str) -> float:
    return float(AA_HYDRO.get(str(aa).strip().upper(), 0.0) / 4.5)


def aa_charge(aa: str) -> float:
    return float(AA_CHARGE.get(str(aa).strip().upper(), 0.0))


def residue_sort_key(resseq: int, icode: str) -> Tuple[int, int, str]:
    icode = "" if icode is None else str(icode).strip()
    return int(resseq), 0 if icode == "" else 1, icode


def residue_key_from_obj(residue) -> Tuple[str, int, str]:
    chain_id = str(residue.get_parent().id).strip()
    _, resseq, icode = residue.id
    return chain_id, int(resseq), str(icode or "").strip()


def safe_float(x, default=np.nan) -> float:
    try:
        if x is None:
            return float(default)
        if isinstance(x, str):
            s = x.strip().lower()
            if s in {"", "na", "nan", "none"}:
                return float(default)
        x = float(x)
    except Exception:
        return float(default)
    if not np.isfinite(x):
        return float(default)
    return float(x)


def angle_to_sincos(angle_deg) -> Tuple[float, float, float, float]:
    angle_deg = safe_float(angle_deg, default=np.nan)
    if not np.isfinite(angle_deg):
        return float("nan"), 0.0, 0.0, 0.0
    rad = math.radians(angle_deg)
    return float(angle_deg), float(math.sin(rad)), float(math.cos(rad)), 1.0


def scalar_with_valid(x) -> Tuple[float, float]:
    x = safe_float(x, default=np.nan)
    if not np.isfinite(x):
        return float("nan"), 0.0
    return float(x), 1.0


def fill_value_for_npz(col_name: str) -> float:
    if col_name.endswith("_valid"):
        return 0.0
    if col_name.endswith("_sin") or col_name.endswith("_cos"):
        return 0.0
    return 0.0


def safe_mean(vals: Sequence[float]) -> float:
    return float(np.mean(vals)) if len(vals) > 0 else 0.0


def safe_skew(vals: np.ndarray) -> float:
    vals = np.asarray(vals, dtype=np.float32).reshape(-1)
    if vals.size <= 2:
        return 0.0
    mu = float(vals.mean())
    sigma = float(vals.std())
    if sigma < 1e-8:
        return 0.0
    z = (vals - mu) / sigma
    return float(np.mean(z**3))


def local_usr_features(center: np.ndarray, neigh_coords: np.ndarray) -> Dict[str, float]:
    neigh_coords = np.asarray(neigh_coords, dtype=np.float32).reshape(-1, 3)
    if neigh_coords.shape[0] == 0:
        return {
            "usr_center_mean": 0.0,
            "usr_center_std": 0.0,
            "usr_center_skew": 0.0,
            "usr_centroid_mean": 0.0,
            "usr_centroid_std": 0.0,
            "usr_centroid_skew": 0.0,
            "usr_far_mean": 0.0,
            "usr_far_std": 0.0,
            "usr_far_skew": 0.0,
        }

    center = np.asarray(center, dtype=np.float32).reshape(1, 3)
    centroid = neigh_coords.mean(axis=0, keepdims=True)

    d_center = np.linalg.norm(neigh_coords - center, axis=1)
    far_idx = int(np.argmax(d_center))
    far_ref = neigh_coords[far_idx : far_idx + 1]

    d_centroid = np.linalg.norm(neigh_coords - centroid, axis=1)
    d_far = np.linalg.norm(neigh_coords - far_ref, axis=1)

    return {
        "usr_center_mean": float(d_center.mean()),
        "usr_center_std": float(d_center.std()),
        "usr_center_skew": safe_skew(d_center),
        "usr_centroid_mean": float(d_centroid.mean()),
        "usr_centroid_std": float(d_centroid.std()),
        "usr_centroid_skew": safe_skew(d_centroid),
        "usr_far_mean": float(d_far.mean()),
        "usr_far_std": float(d_far.std()),
        "usr_far_skew": safe_skew(d_far),
    }


def parse_structure(struct_path: Path):
    ext = struct_path.suffix.lower()
    if ext in {".pdb", ".ent"}:
        return _pdb_parser.get_structure("prot", str(struct_path))
    if ext in {".cif", ".mmcif"}:
        return _cif_parser.get_structure("prot", str(struct_path))

    # Unknown extension: prefer PDB first, then CIF as a fallback.
    try:
        return _pdb_parser.get_structure("prot", str(struct_path))
    except Exception:
        return _cif_parser.get_structure("prot", str(struct_path))


def infer_dssp_file_type(struct_path: Path) -> str:
    ext = struct_path.suffix.lower()
    if ext in {".cif", ".mmcif"}:
        return "MMCIF"
    return "PDB"


def collect_ca_environment(model):
    ca_lookup: Dict[Tuple[str, int, str], np.ndarray] = {}
    ca_atoms = []
    chain_residues = defaultdict(list)
    for chain in model:
        chain_id = str(chain.id).strip()
        for residue in chain:
            hetflag, resseq, icode = residue.id
            if str(hetflag).strip():
                continue
            if "CA" not in residue:
                continue
            key = (chain_id, int(resseq), str(icode or "").strip())
            ca_lookup[key] = residue["CA"].coord.astype(np.float32)
            ca_atoms.append(residue["CA"])
            chain_residues[chain_id].append((int(resseq), str(icode or "").strip()))

    for chain_id, residues in chain_residues.items():
        residues.sort(key=lambda x: residue_sort_key(x[0], x[1]))

    ns = NeighborSearch(ca_atoms) if ca_atoms else None
    return ca_lookup, chain_residues, ns


def compute_contact_features(
    key: Tuple[str, int, str],
    coord: np.ndarray | None,
    ns: NeighborSearch | None,
) -> Dict[str, float]:
    out = {
        "contact_count_6A": 0.0,
        "contact_count_8A": 0.0,
        "contact_count_10A": 0.0,
        "same_chain_contacts_8A": 0.0,
        "other_chain_contacts_8A": 0.0,
        "mean_neighbor_dist_8A": 0.0,
        "mean_neighbor_dist_10A": 0.0,
    }
    if coord is None or ns is None:
        return out

    chain_id = key[0]

    def neigh_keys(radius: float) -> List[Tuple[str, int, str]]:
        residues = ns.search(coord, radius, level="R")
        out_keys = []
        for residue in residues:
            nb_key = residue_key_from_obj(residue)
            if nb_key == key:
                continue
            out_keys.append(nb_key)
        return out_keys

    n6 = neigh_keys(6.0)
    n8 = neigh_keys(8.0)
    n10 = neigh_keys(10.0)

    out["contact_count_6A"] = float(len(n6))
    out["contact_count_8A"] = float(len(n8))
    out["contact_count_10A"] = float(len(n10))
    out["same_chain_contacts_8A"] = float(sum(1 for nb in n8 if nb[0] == chain_id))
    out["other_chain_contacts_8A"] = float(sum(1 for nb in n8 if nb[0] != chain_id))

    if len(n8) > 0:
        d8 = [float(np.linalg.norm(coord - CA_LOOKUP_GLOBAL[nb])) for nb in n8 if nb in CA_LOOKUP_GLOBAL]
        out["mean_neighbor_dist_8A"] = safe_mean(d8)
    if len(n10) > 0:
        d10 = [float(np.linalg.norm(coord - CA_LOOKUP_GLOBAL[nb])) for nb in n10 if nb in CA_LOOKUP_GLOBAL]
        out["mean_neighbor_dist_10A"] = safe_mean(d10)
    return out


def compute_residue_features_for_struct(struct_path: Path, dssp_exe: str = "mkdssp"):
    structure = parse_structure(struct_path)
    model = list(structure)[0]
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"parse error at line 1: This file does not seem to be an mmCIF file",
            category=UserWarning,
            module=r"Bio\.PDB\.DSSP",
        )
        dssp = DSSP(
            model,
            str(struct_path),
            dssp=dssp_exe,
            file_type=infer_dssp_file_type(struct_path),
        )

    global CA_LOOKUP_GLOBAL
    ca_lookup, chain_residues, ns = collect_ca_environment(model)
    CA_LOOKUP_GLOBAL = ca_lookup

    header = [
        "pdb_id",
        "chain",
        "resseq",
        "icode",
        "aa1",
        "ss_raw",
        "ss3",
        "rsa",
        "rsa_valid",
        "hydro",
        "charge",
        "phi_deg",
        "psi_deg",
        "phi_sin",
        "phi_cos",
        "psi_sin",
        "psi_cos",
        "phi_valid",
        "psi_valid",
        "ss3_H",
        "ss3_E",
        "ss3_C",
        "rel_pos",
        "dist_to_n_norm",
        "dist_to_c_norm",
        "contact_count_6A",
        "contact_count_8A",
        "contact_count_10A",
        "same_chain_contacts_8A",
        "other_chain_contacts_8A",
        "mean_neighbor_dist_8A",
        "mean_neighbor_dist_10A",
        "usr_center_mean",
        "usr_center_std",
        "usr_center_skew",
        "usr_centroid_mean",
        "usr_centroid_std",
        "usr_centroid_skew",
        "usr_far_mean",
        "usr_far_std",
        "usr_far_skew",
    ]
    header.extend([f"aa_{aa}" for aa in AA_LIST])

    pdb_id = struct_path.stem
    rows: List[List] = []

    dssp_keys = []
    for chain_id, res_id in dssp.keys():
        resseq = int(res_id[1])
        icode = str(res_id[2] or "").strip()
        dssp_keys.append((str(chain_id).strip(), resseq, icode))

    chain_to_keys = defaultdict(list)
    for key in dssp_keys:
        chain_to_keys[key[0]].append((key[1], key[2]))
    for chain_id in list(chain_to_keys.keys()):
        chain_to_keys[chain_id].sort(key=lambda x: residue_sort_key(x[0], x[1]))

    for chain_id, res_id in dssp.keys():
        dssp_data = dssp[(chain_id, res_id)]
        chain_id = str(chain_id).strip()
        resseq = int(res_id[1])
        icode = str(res_id[2] or "").strip()
        key = (chain_id, resseq, icode)

        aa1 = str(dssp_data[1]).strip().upper()
        ss_raw = str(dssp_data[2]).strip().upper()
        ss3 = ss8_to_ss3(ss_raw)
        rsa, rsa_valid = scalar_with_valid(dssp_data[3] if len(dssp_data) > 3 else None)
        phi_deg, phi_sin, phi_cos, phi_valid = angle_to_sincos(dssp_data[4] if len(dssp_data) > 4 else None)
        psi_deg, psi_sin, psi_cos, psi_valid = angle_to_sincos(dssp_data[5] if len(dssp_data) > 5 else None)

        hydro = aa_hydro(aa1)
        charge = aa_charge(aa1)
        aa_oh = aa_one_hot(aa1)
        ss3_oh = ss3_one_hot(ss3)

        chain_keys = chain_to_keys.get(chain_id, [(resseq, icode)])
        pos = 0
        for i, k in enumerate(chain_keys):
            if k == (resseq, icode):
                pos = i
                break
        denom = max(len(chain_keys) - 1, 1)
        rel_pos = float(pos / denom) if len(chain_keys) > 1 else 0.0
        dist_to_n_norm = float(pos / denom) if len(chain_keys) > 1 else 0.0
        dist_to_c_norm = float((len(chain_keys) - 1 - pos) / denom) if len(chain_keys) > 1 else 0.0

        coord = ca_lookup.get(key)
        contact_feat = compute_contact_features(key, coord, ns)
        if coord is not None and ns is not None:
            usr_res = ns.search(coord, 10.0, level="R")
            usr_coords = []
            for residue in usr_res:
                nb_key = residue_key_from_obj(residue)
                if nb_key in ca_lookup:
                    usr_coords.append(ca_lookup[nb_key])
            if not usr_coords:
                usr_coords = [coord]
            usr_feat = local_usr_features(coord, np.asarray(usr_coords, dtype=np.float32))
        else:
            usr_feat = local_usr_features(np.zeros(3, dtype=np.float32), np.zeros((0, 3), dtype=np.float32))

        row = [
            pdb_id,
            chain_id,
            resseq,
            icode,
            aa1,
            ss_raw,
            ss3,
            rsa,
            rsa_valid,
            hydro,
            charge,
            phi_deg,
            psi_deg,
            phi_sin,
            phi_cos,
            psi_sin,
            psi_cos,
            phi_valid,
            psi_valid,
            float(ss3_oh[0]),
            float(ss3_oh[1]),
            float(ss3_oh[2]),
            rel_pos,
            dist_to_n_norm,
            dist_to_c_norm,
            contact_feat["contact_count_6A"],
            contact_feat["contact_count_8A"],
            contact_feat["contact_count_10A"],
            contact_feat["same_chain_contacts_8A"],
            contact_feat["other_chain_contacts_8A"],
            contact_feat["mean_neighbor_dist_8A"],
            contact_feat["mean_neighbor_dist_10A"],
            usr_feat["usr_center_mean"],
            usr_feat["usr_center_std"],
            usr_feat["usr_center_skew"],
            usr_feat["usr_centroid_mean"],
            usr_feat["usr_centroid_std"],
            usr_feat["usr_centroid_skew"],
            usr_feat["usr_far_mean"],
            usr_feat["usr_far_std"],
            usr_feat["usr_far_skew"],
        ]
        row.extend(aa_oh.tolist())
        rows.append(row)

    return header, rows


def csv_rows_to_npz(header: List[str], rows: List[List], npz_path: Path) -> None:
    if not rows:
        raise RuntimeError("No residue rows to save.")

    meta_cols = ["pdb_id", "chain", "resseq", "icode", "aa1", "ss_raw", "ss3"]
    numeric_cols = [c for c in header if c not in meta_cols]
    col_idx = {c: i for i, c in enumerate(header)}

    chain = np.asarray([str(r[col_idx["chain"]]).strip() for r in rows], dtype=str)
    resseq = np.asarray([int(r[col_idx["resseq"]]) for r in rows], dtype=np.int32)
    icode = np.asarray([str(r[col_idx["icode"]]).strip() for r in rows], dtype=str)
    aa1 = np.asarray([str(r[col_idx["aa1"]]).strip() for r in rows], dtype=str)
    ss3 = np.asarray([str(r[col_idx["ss3"]]).strip() for r in rows], dtype=str)

    feat_matrix = []
    for r in rows:
        vals = []
        for c in numeric_cols:
            x = safe_float(r[col_idx[c]], default=np.nan)
            if not np.isfinite(x):
                x = fill_value_for_npz(c)
            vals.append(float(x))
        feat_matrix.append(vals)
    feat = np.asarray(feat_matrix, dtype=np.float32)

    payload = {
        "chain": chain,
        "resseq": resseq,
        "icode": icode,
        "aa1": aa1,
        "ss3": ss3,
        "feat": feat,
        "feat_names": np.asarray(numeric_cols, dtype=str),
    }

    for c in numeric_cols:
        payload[c] = np.asarray([safe_float(r[col_idx[c]], default=np.nan) for r in rows], dtype=np.float32)

    np.savez_compressed(npz_path, **payload)


def write_csv(header: List[str], rows: List[List], out_csv: Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def process_one_structure(struct_path: Path, out_dir: Path, dssp_exe: str, overwrite: bool = False):
    base = struct_path.stem
    out_csv = out_dir / f"{base}_feat.csv"
    out_npz = out_dir / f"{base}.npz"

    if not overwrite and out_csv.exists() and out_npz.exists():
        return False, 0

    header, rows = compute_residue_features_for_struct(struct_path, dssp_exe=dssp_exe)
    if not rows:
        raise RuntimeError("No residues were produced from DSSP parsing.")

    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(header, rows, out_csv)
    csv_rows_to_npz(header, rows, out_npz)
    return True, len(rows)
