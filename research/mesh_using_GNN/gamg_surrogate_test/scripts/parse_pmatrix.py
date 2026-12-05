"""
parse_pmatrix.py

Reads the plain-text pMatrixDump/ output written by the simpleFoamDump
solver (see solver/simpleFoamDump/dumpPMatrix.H) into numpy arrays.

Output format written by dumpPMatrix.H, per pMatrixDump/ directory:
  diag.txt        - "# nRows N" header, then N diagonal values, one per line
  addressing.txt  - "# nFaces M ..." header, then M lines "owner neighbour"
  upper.txt       - "# nFaces M ..." header, then M off-diagonal values
                     (symmetric case: same file used for both directions)
  lower.txt       - only present if the matrix was asymmetric
  summary.txt     - key: value pairs (nRows, nFaces, symmetric, etc.)

This module has NO OpenFOAM dependency and NO dependency on a live case --
it only reads already-written text files, so it is safe to develop and
unit-test without running any solver (see the plan's execution hold).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class PMatrix:
    """A parsed pEqn ldu matrix, in coordinate (COO) form.

    Attributes
    ----------
    n_rows : int
        Number of matrix rows = number of mesh cells = number of graph nodes.
    diag : np.ndarray, shape (n_rows,)
        Diagonal coefficients A_ii.
    owner : np.ndarray, shape (n_faces,), dtype int
        Row index of the "owner" cell for each internal face (lduAddr lowerAddr()).
    neighbour : np.ndarray, shape (n_faces,), dtype int
        Row index of the "neighbour" cell for each internal face (lduAddr upperAddr()).
    upper : np.ndarray, shape (n_faces,)
        Off-diagonal coefficient A[owner, neighbour] for each face.
    lower : np.ndarray, shape (n_faces,) or None
        Off-diagonal coefficient A[neighbour, owner] for each face.
        None if the matrix is symmetric (upper applies to both directions).
    symmetric : bool
    summary : dict[str, str]
        Raw key/value pairs from summary.txt, for diagnostics.
    """

    n_rows: int
    diag: np.ndarray
    owner: np.ndarray
    neighbour: np.ndarray
    upper: np.ndarray
    lower: np.ndarray | None
    symmetric: bool
    summary: dict

    def alpha(self) -> np.ndarray:
        """Diagonal dominance alpha_i = |A_ii| / sum_j |A_ij|, per row.

        This is the Tang et al. node feature (mapped to alpha/(alpha+1)
        by the caller -- kept separate here so callers can inspect the
        raw ratio too, e.g. for the Step-0 report's distribution check).
        Rows with zero off-diagonal sum (isolated cells) get alpha = inf,
        which the caller should handle explicitly rather than silently
        propagate into alpha/(alpha+1) (-> 1.0, which is misleadingly
        "perfectly dominant" for what is actually a degenerate row).
        """
        off_diag_abs_sum = np.zeros(self.n_rows, dtype=np.float64)
        np.add.at(off_diag_abs_sum, self.owner, np.abs(self.upper))
        lower = self.upper if self.lower is None else self.lower
        np.add.at(off_diag_abs_sum, self.neighbour, np.abs(lower))

        with np.errstate(divide="ignore"):
            alpha = np.abs(self.diag) / off_diag_abs_sum
        return alpha

    def n_faces(self) -> int:
        return self.owner.shape[0]

    def to_scipy_csr(self):
        """Assemble the full sparse matrix (for verification / round-trip
        checks against OpenFOAM's own reported nnz and row sums -- see the
        plan's Step-0 verification). Imports scipy lazily so the rest of
        this module has no hard scipy dependency."""
        from scipy.sparse import coo_matrix

        n = self.n_rows
        rows = np.concatenate([np.arange(n), self.owner, self.neighbour])
        cols = np.concatenate([np.arange(n), self.neighbour, self.owner])
        lower = self.upper if self.lower is None else self.lower
        vals = np.concatenate([self.diag, self.upper, lower])
        return coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()


def _read_header_count(path: Path, key: str) -> int:
    """Read the leading '# key value ...' comment line and return the int
    value for `key`. Small and strict on purpose: a malformed or missing
    header should fail loudly rather than silently parse zero rows."""
    with open(path) as f:
        first_line = f.readline()
    m = re.search(rf"#\s*{re.escape(key)}\s+(\d+)", first_line)
    if not m:
        raise ValueError(
            f"{path}: expected a '# {key} <int>' header on the first line, "
            f"got: {first_line!r}"
        )
    return int(m.group(1))


def _read_values(path: Path, expected_n: int) -> np.ndarray:
    """Read whitespace-separated floats after the header line, and assert
    the count matches the header -- a mismatch means the dump is corrupt
    or truncated (e.g. a run that died mid-write), and that should be
    caught here, not three steps later as a shape error in the GNN."""
    vals = np.loadtxt(path, comments="#", dtype=np.float64)
    vals = np.atleast_1d(vals)
    if vals.shape[0] != expected_n:
        raise ValueError(
            f"{path}: header declared {expected_n} values, found {vals.shape[0]}"
        )
    return vals


def _read_summary(path: Path) -> dict:
    summary = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            key, _, val = line.partition(" ")
            summary[key] = val
    return summary


def load_pmatrix(dump_dir: str | Path) -> PMatrix:
    """Load a pMatrixDump/ directory written by simpleFoamDump -dumpPMatrix.

    Raises FileNotFoundError / ValueError on any structural problem rather
    than returning a partially-populated object -- a bad dump should never
    silently become a bad (or empty) graph downstream.
    """
    d = Path(dump_dir)
    for fname in ("diag.txt", "addressing.txt", "summary.txt"):
        if not (d / fname).exists():
            raise FileNotFoundError(f"{d}: missing required {fname}")

    summary = _read_summary(d / "summary.txt")
    n_rows = int(summary["nRows"])
    n_faces = int(summary["nFaces"])
    symmetric = summary["symmetric"] in ("1", "true", "True")

    diag_n = _read_header_count(d / "diag.txt", "nRows")
    if diag_n != n_rows:
        raise ValueError(f"{d}: diag.txt nRows={diag_n} != summary nRows={n_rows}")
    diag = _read_values(d / "diag.txt", n_rows)

    addr_n = _read_header_count(d / "addressing.txt", "nFaces")
    if addr_n != n_faces:
        raise ValueError(
            f"{d}: addressing.txt nFaces={addr_n} != summary nFaces={n_faces}"
        )
    addr = np.loadtxt(d / "addressing.txt", comments="#", dtype=np.int64)
    addr = np.atleast_2d(addr)
    if addr.shape != (n_faces, 2):
        raise ValueError(f"{d}: addressing.txt expected shape ({n_faces}, 2), got {addr.shape}")
    owner, neighbour = addr[:, 0], addr[:, 1]

    upper_n = _read_header_count(d / "upper.txt", "nFaces")
    if upper_n != n_faces:
        raise ValueError(f"{d}: upper.txt nFaces={upper_n} != summary nFaces={n_faces}")
    upper = _read_values(d / "upper.txt", n_faces)

    lower = None
    if not symmetric:
        if not (d / "lower.txt").exists():
            raise FileNotFoundError(
                f"{d}: summary.txt says asymmetric but lower.txt is missing"
            )
        lower_n = _read_header_count(d / "lower.txt", "nFaces")
        if lower_n != n_faces:
            raise ValueError(f"{d}: lower.txt nFaces={lower_n} != summary nFaces={n_faces}")
        lower = _read_values(d / "lower.txt", n_faces)

    return PMatrix(
        n_rows=n_rows,
        diag=diag,
        owner=owner,
        neighbour=neighbour,
        upper=upper,
        lower=lower,
        symmetric=symmetric,
        summary=summary,
    )
