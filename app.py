import os
import sys
import types

os.environ["YOLO_AUTOINSTALL"] = "false"

# Prevent Ultralytics tracker import crash if `lap` is missing on Streamlit Cloud
try:
    import lap  # noqa: F401
except ImportError:
    _lap_stub = types.ModuleType("lap")
    _lap_stub.__version__ = "0.5.12"

    def _lapjv(cost, extend_cost=False, cost_limit=float("inf"), return_cost=False):
        import numpy as np
        from scipy.optimize import linear_sum_assignment

        cost_arr = np.asarray(cost, dtype=float)
        if extend_cost and cost_limit < float("inf"):
            padded = np.full(
                (cost_arr.shape[0] + cost_arr.shape[1], cost_arr.shape[1] + cost_arr.shape[0]),
                cost_limit / 2.0,
                dtype=float,
            )
            padded[: cost_arr.shape[0], : cost_arr.shape[1]] = cost_arr
            cost_arr = padded

        row_ind, col_ind = linear_sum_assignment(cost_arr)
        x = np.full(cost_arr.shape[0], -1, dtype=int)
        y = np.full(cost_arr.shape[1], -1, dtype=int)
        for r, c in zip(row_ind, col_ind):
            if cost_arr[r, c] <= cost_limit:
                x[r] = c
                y[c] = r

        orig_rows = len(cost)
        orig_cols = len(cost[0]) if orig_rows and len(cost[0]) else 0
        x = x[:orig_rows]
        y = y[:orig_cols]
        if return_cost:
            valid_mask = x >= 0
            total_cost = float(cost_arr[np.arange(orig_rows)[valid_mask], x[valid_mask]].sum())
            return total_cost, x, y
        return x, y

    _lap_stub.lapjv = _lapjv
    sys.modules["lap"] = _lap_stub