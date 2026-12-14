"""Parallel Sakoe-Chiba DTW baseline on raw Hz contours."""

import numpy as np

try:
    from numba import njit, prange
    _HAS_NUMBA = True
except ImportError:
    _HAS_NUMBA = False


def _dtw_batch_py(q_hz: np.ndarray, db_hz: np.ndarray, window: int = 15) -> np.ndarray:
    n_win, t_len = db_hz.shape
    dists = np.empty(n_win, dtype=np.float32)
    for n in range(n_win):
        cost = np.full((t_len + 1, t_len + 1), 1e12, dtype=np.float32)
        cost[0, 0] = 0.0
        for i in range(1, t_len + 1):
            j_start = max(1, i - window)
            j_end = min(t_len, i + window)
            qi = q_hz[i - 1]
            for j in range(j_start, j_end + 1):
                d = abs(qi - db_hz[n, j - 1])
                cost[i, j] = d + min(cost[i - 1, j], cost[i, j - 1], cost[i - 1, j - 1])
        dists[n] = cost[t_len, t_len]
    return dists


if _HAS_NUMBA:
    @njit(parallel=True)
    def _dtw_batch_numba(q_hz: np.ndarray, db_hz: np.ndarray, window: int = 15) -> np.ndarray:
        n_win, t_len = db_hz.shape
        dists = np.empty(n_win, dtype=np.float32)
        for n in prange(n_win):
            cost = np.full((t_len + 1, t_len + 1), 1e12, dtype=np.float32)
            cost[0, 0] = 0.0
            for i in range(1, t_len + 1):
                j_start = max(1, i - window)
                j_end = min(t_len, i + window)
                qi = q_hz[i - 1]
                for j in range(j_start, j_end + 1):
                    d = abs(qi - db_hz[n, j - 1])
                    m = cost[i - 1, j]
                    if cost[i, j - 1] < m:
                        m = cost[i, j - 1]
                    if cost[i - 1, j - 1] < m:
                        m = cost[i - 1, j - 1]
                    cost[i, j] = d + m
            dists[n] = cost[t_len, t_len]
        return dists


def dtw_baseline_batch(q_hz: np.ndarray, db_hz: np.ndarray, window: int = 15) -> np.ndarray:
    """Compute Sakoe-Chiba DTW distances between query Hz contour and all DB windows."""
    q_arr = np.asarray(q_hz, dtype=np.float32)
    db_arr = np.asarray(db_hz, dtype=np.float32)
    if _HAS_NUMBA:
        return _dtw_batch_numba(q_arr, db_arr, window)
    return _dtw_batch_py(q_arr, db_arr, window)
