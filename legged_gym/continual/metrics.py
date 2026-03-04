from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List

import numpy as np


def compute_cl_metrics(perf_matrix: np.ndarray) -> Dict[str, float]:
    """Compute AA/BWT/FM on reward matrix R[i, j].

    R[i, j]: performance on task j after finishing task i.
    """
    if perf_matrix.ndim != 2 or perf_matrix.shape[0] != perf_matrix.shape[1]:
        raise ValueError(f"perf_matrix must be square, got {perf_matrix.shape}")

    n = perf_matrix.shape[0]
    final_row = perf_matrix[n - 1]

    aa = float(np.mean(final_row))

    if n == 1:
        bwt = 0.0
        fm = 0.0
    else:
        bwt_terms = []
        fm_terms = []
        for j in range(n - 1):
            bwt_terms.append(perf_matrix[n - 1, j] - perf_matrix[j, j])
            historical_best = np.max(perf_matrix[j:n, j])
            fm_terms.append(historical_best - perf_matrix[n - 1, j])

        bwt = float(np.mean(bwt_terms))
        fm = float(np.mean(fm_terms))

    return {
        "AA": aa,
        "BWT": bwt,
        "FM": fm,
    }


def save_matrix_csv(path: str, matrix: np.ndarray, row_labels: List[str], col_labels: List[str]):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["after\\eval"] + col_labels)
        for i, label in enumerate(row_labels):
            writer.writerow([label] + [f"{matrix[i, j]:.6f}" for j in range(matrix.shape[1])])


def save_json(path: str, payload: Dict):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
