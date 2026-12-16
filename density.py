"""Static map generation and DEFMap-style density preprocessing for A5."""
import math
import os
from pathlib import Path
from typing import Tuple

from Bio.PDB import PDBParser
import mrcfile
from numba import njit
import numpy as np


SIGMA_FACTOR = 1.0 / (math.pi * math.sqrt(2))  # Matches the mol_mrc_xxy.py convention.


CUTOFF_RANGE = 5.0  # Gaussian cutoff radius in units of sigma.


ATOMIC_NUMBER = {
    "H": 1.0, "C": 6.0, "N": 7.0, "O": 8.0, "P": 15.0, "S": 16.0,
}


@njit(fastmath=True, nogil=True)
def _add_gaussian(grid_data, atom_coord, weight, origin, voxel_size,
                  sigma_voxels, cutoff_range):
    """Accumulate one atom's 3D Gaussian contribution on the voxel grid."""
    i_center = (atom_coord[0] - origin[0]) / voxel_size[0]
    j_center = (atom_coord[1] - origin[1]) / voxel_size[1]
    k_center = (atom_coord[2] - origin[2]) / voxel_size[2]

    i_range = int(np.ceil(cutoff_range * sigma_voxels[0]))
    j_range = int(np.ceil(cutoff_range * sigma_voxels[1]))
    k_range = int(np.ceil(cutoff_range * sigma_voxels[2]))

    nz, ny, nx = grid_data.shape
    cutoff2 = cutoff_range * cutoff_range

    for k in range(max(0, int(k_center) - k_range),
                   min(nz, int(k_center) + k_range + 1)):
        for j in range(max(0, int(j_center) - j_range),
                       min(ny, int(j_center) + j_range + 1)):
            for i in range(max(0, int(i_center) - i_range),
                           min(nx, int(i_center) + i_range + 1)):
                di = (i - i_center) / sigma_voxels[0]
                dj = (j - j_center) / sigma_voxels[1]
                dk = (k - k_center) / sigma_voxels[2]
                r2 = di * di + dj * dj + dk * dk
                if r2 <= cutoff2:
                    grid_data[k, j, i] += weight * np.exp(-0.5 * r2)


def load_atoms(pdb_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """
    Read all PDB atom coordinates and their atomic-number weights.
    Return coordinates of shape (N, 3) and weights of shape (N,).
    """
    parser = PDBParser(QUIET=True)
    st = parser.get_structure("x", str(pdb_path))
    xyz_list, w_list = [], []
    for atom in st.get_atoms():
        el = (atom.element or "").strip().upper() or "C"
        xyz_list.append(atom.get_coord())
        w_list.append(ATOMIC_NUMBER.get(el, 1.0))
    if not xyz_list:
        raise ValueError(f"no atoms: {pdb_path.name}")
    return np.array(xyz_list, dtype=np.float64), np.array(w_list, dtype=np.float32)


def pdb_to_volume(pdb_path: Path, resolution: float,
                  box: int = 128, apix: float = 1.0):
    """
    Set a grid origin and box size that accommodate all atoms.
    The box argument is the minimum number of voxels along each axis.
    sigma = resolution × 1/(π√2)，cutoff=5σ。
    Apply the Gaussian normalization factor without percentile normalization.
    Return the voxel array and its three-coordinate origin.
    """
    xyz, weights = load_atoms(pdb_path)

    sigma_real   = resolution * SIGMA_FACTOR
    cutoff_ang   = CUTOFF_RANGE * sigma_real  # Gaussian cutoff radius (angstroms).

    # Leave a cutoff radius plus 2 angstroms around the atomic bounds.
    pad          = cutoff_ang + 2.0
    origin_arr   = xyz.min(axis=0) - pad              # shape (3,)
    xyz_max      = xyz.max(axis=0) + pad
    span_ang     = (xyz_max - origin_arr).max()  # Largest axis span (angstroms).
    actual_box   = max(box, int(np.ceil(span_ang / apix)) + 1)

    voxel_size   = np.array([apix, apix, apix],       dtype=np.float64)
    sigma_voxels = np.array([sigma_real / apix] * 3,  dtype=np.float64)
    origin_arr   = origin_arr.astype(np.float64)

    vol = np.zeros((actual_box, actual_box, actual_box), dtype=np.float32)

    for i in range(len(xyz)):
        _add_gaussian(
            vol,
            xyz[i],
            float(weights[i]),
            origin_arr,
            voxel_size,
            sigma_voxels,
            CUTOFF_RANGE,
        )

    # Use the same theoretical normalization as mol_mrc_xxy.py.
    normalization = (2.0 * math.pi) ** (-1.5) * sigma_real ** (-3)
    vol *= float(normalization)

    return vol, origin_arr


def load_mrc_file(path: str):
    with mrcfile.open(path, permissive=True) as f:
        spacing = np.array(f.voxel_size.tolist())
        voxel_size = float(spacing[0])
        if not np.isfinite(spacing).all() or voxel_size <= 0 or not np.allclose(spacing, voxel_size):
            raise ValueError("Expected positive, isotropic voxel spacing")
        mapcrs = np.array([int(f.header.mapc), int(f.header.mapr), int(f.header.maps)])
        data   = f.data.copy().astype(np.float32)
        origin = np.array(f.header.origin.tolist(), dtype=np.float32)
        nstart = np.array([int(f.header.nxstart),
                           int(f.header.nystart),
                           int(f.header.nzstart)], dtype=np.float32)

    if sorted(mapcrs) != [1, 2, 3] or data.ndim != 3 or not np.isfinite(origin).all():
        raise ValueError("Invalid map axes, dimensions or origin")
    sort = np.zeros(3, dtype=np.int64)
    for i in range(3):
        sort[mapcrs[i] - 1] = i
    data   = np.transpose(data, axes=(2 - sort[::-1]).tolist())
    nstart = nstart[sort]
    if np.all(origin == 0) and np.any(nstart != 0):
        origin = nstart * voxel_size
    return data, voxel_size, origin


def save_mrc_file(grid: np.ndarray, voxel_size: float, path: str,
                  origin: np.ndarray = None):
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with mrcfile.new(path, overwrite=True) as f:
        f.set_data(grid.astype(np.float32))
        f.voxel_size = voxel_size
        if origin is not None:
            f.header.origin.x = float(origin[0])
            f.header.origin.y = float(origin[1])
            f.header.origin.z = float(origin[2])
        f.header.mapc = 1
        f.header.mapr = 2
        f.header.maps = 3
        f.header.nxstart = 0
        f.header.nystart = 0
        f.header.nzstart = 0
        f.update_header_stats()


def make_cubic(box: np.ndarray):
    bz = np.array(box.shape)
    s  = int(np.max(box.shape))
    s  = max(s, 128)
    if s % 2 != 0:
        s += 1
    pad_start = np.array([s, s, s]) // 2 - bz // 2
    if np.all(bz == s):
        return box, np.zeros(3, dtype=np.int64)
    nbox = np.zeros((s, s, s), dtype=np.float32)
    c = pad_start
    nbox[c[0]:c[0]+bz[0], c[1]:c[1]+bz[1], c[2]:c[2]+bz[2]] = box
    return nbox, pad_start


def rescale_fourier(box: np.ndarray, out_sz: int) -> np.ndarray:
    ibox = np.fft.ifftshift(box, axes=(0, 1))
    obox = np.zeros((out_sz, out_sz, out_sz // 2 + 1), dtype=box.dtype)
    si = np.array(ibox.shape) // 2
    so = np.array(obox.shape) // 2
    if so[0] < si[0]:
        obox = ibox[si[0]-so[0]:si[0]+so[0],
                    si[1]-so[1]:si[1]+so[1],
                    :obox.shape[2]]
    elif so[0] > si[0]:
        obox[so[0]-si[0]:so[0]+si[0],
             so[1]-si[1]:so[1]+si[1],
             :ibox.shape[2]] = ibox
    else:
        obox = ibox
    return np.fft.ifftshift(obox, axes=(0, 1))


def fourier_resample(grid: np.ndarray, in_voxel_size: float,
                     target_voxel_size: float = 1.5):
    sz = grid.shape[0]
    assert sz % 2 == 0 and grid.shape[0] == grid.shape[1] == grid.shape[2]
    out_sz = int(round(sz * in_voxel_size / target_voxel_size))
    if out_sz % 2 != 0:
        v1 = in_voxel_size * sz / (out_sz + 1)
        v2 = in_voxel_size * sz / (out_sz - 1)
        out_sz = (out_sz + 1) if abs(v1 - target_voxel_size) < abs(v2 - target_voxel_size) \
                 else (out_sz - 1)
    actual_voxel_size = float(in_voxel_size * sz / out_sz)
    f = np.fft.rfftn(grid)
    f = rescale_fourier(f, out_sz)
    return np.fft.irfftn(f).astype(np.float32), actual_voxel_size


def defmap_normalize(grid: np.ndarray) -> np.ndarray:
    """Standardize the full volume and clip negative values, as in DEFMap."""
    mu = float(grid.mean())
    sg = float(grid.std())
    if sg < 1e-8:
        return np.zeros_like(grid)
    return np.clip((grid - mu) / sg, 0, None).astype(np.float32)


def preprocess_volume(grid: np.ndarray, voxel_size: float,
                      origin: np.ndarray = None,
                      target_voxel_size: float = 1.5):
    if origin is None:
        origin = np.zeros(3, dtype=np.float32)
    else:
        origin = np.array(origin, dtype=np.float32)

    grid, pad_start = make_cubic(grid)
    origin[0] -= pad_start[2] * voxel_size
    origin[1] -= pad_start[1] * voxel_size
    origin[2] -= pad_start[0] * voxel_size

    grid, actual_vz = fourier_resample(grid, voxel_size, target_voxel_size)
    grid = defmap_normalize(grid)
    return grid, actual_vz, origin


def apply_pad(bbox, pad: int, shape):
    zmin, zmax, ymin, ymax, xmin, xmax = bbox
    Z, Y, X = shape
    return (max(0, zmin - pad), min(Z, zmax + pad),
            max(0, ymin - pad), min(Y, ymax + pad),
            max(0, xmin - pad), min(X, xmax + pad))


def bbox_from_density(grid: np.ndarray, threshold: float = 0.0):
    mask = grid > threshold
    if not mask.any():
        return None
    coords = np.where(mask)
    return (int(coords[0].min()), int(coords[0].max()) + 1,
            int(coords[1].min()), int(coords[1].max()) + 1,
            int(coords[2].min()), int(coords[2].max()) + 1)


def bbox_from_pdb(pdb_path: str, origin: np.ndarray,
                  voxel_size: float, grid_shape: tuple):
    xs, ys, zs = [], [], []
    try:
        with open(pdb_path) as f:
            for line in f:
                if line.startswith(("ATOM", "HETATM")):
                    xs.append(float(line[30:38]))
                    ys.append(float(line[38:46]))
                    zs.append(float(line[46:54]))
    except Exception:
        return None
    if not xs:
        return None

    Z, Y, X = grid_shape
    xmin = max(0, int((min(xs) - origin[0]) / voxel_size))
    xmax = min(X, int((max(xs) - origin[0]) / voxel_size) + 1)
    ymin = max(0, int((min(ys) - origin[1]) / voxel_size))
    ymax = min(Y, int((max(ys) - origin[1]) / voxel_size) + 1)
    zmin = max(0, int((min(zs) - origin[2]) / voxel_size))
    zmax = min(Z, int((max(zs) - origin[2]) / voxel_size) + 1)
    if xmin >= xmax or ymin >= ymax or zmin >= zmax:
        return None
    return zmin, zmax, ymin, ymax, xmin, xmax


def write_prepared(grid, apix, origin, pdb, path, use_pdb):
    grid, apix, origin = preprocess_volume(grid, apix, origin, 1.5)
    box = bbox_from_pdb(str(pdb), origin, apix, grid.shape) if use_pdb else None
    if box is None:
        box = bbox_from_density(grid, 0.0)
    if box is None:
        raise ValueError(f"Could not determine the density bounding box for {path}")
    z0, z1, y0, y1, x0, x1 = apply_pad(box, 24, grid.shape)
    new_origin = origin.copy()
    new_origin[0] += x0 * apix
    new_origin[1] += y0 * apix
    new_origin[2] += z0 * apix
    save_mrc_file(grid[z0:z1, y0:y1, x0:x1], apix, str(path), new_origin)
