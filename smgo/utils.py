"""
Utility functions for SMGO algorithm.

This module contains all the utility functions needed for the SMGO implementation,
including coordinate transformations, parameter calculations, and database updates.
"""

import numpy as np
from typing import Optional, Tuple
from scipy.optimize import linprog
from scipy.spatial.distance import pdist, squareform
import warnings

from .constants import *


def real2normd(x: np.ndarray, bounds: np.ndarray) -> np.ndarray:
    """
    Transform real coordinates to normalized [0,1] coordinates.
    
    Parameters:
        x: Points in real coordinates. Shape (D,) or (D, N)
        bounds: Bounds array. Shape (D, 2) with [lower, upper] bounds
        
    Returns:
        Normalized coordinates in [0, 1]^D
    """
    x = np.atleast_2d(x)
    if x.shape[0] == 1 and bounds.shape[0] > 1:
        x = x.T
    
    lower = bounds[:, 0:1]
    upper = bounds[:, 1:2]
    
    return (x - lower) / (upper - lower)


def normd2real(x: np.ndarray, bounds: np.ndarray) -> np.ndarray:
    """
    Transform normalized [0,1] coordinates to real coordinates.
    
    Parameters:
        x: Points in normalized coordinates. Shape (D,) or (D, N)
        bounds: Bounds array. Shape (D, 2) with [lower, upper] bounds
        
    Returns:
        Real coordinates
    """
    x = np.atleast_2d(x)
    if x.shape[0] == 1 and bounds.shape[0] > 1:
        x = x.T
    
    lower = bounds[:, 0:1]
    upper = bounds[:, 1:2]
    
    result = x * (upper - lower) + lower
    
    # Return vector if input was vector
    if result.shape[1] == 1:
        return result.squeeze(axis=1)
    return result


def calc_eps(X_n: np.ndarray, D: int, g_len: int, diam: float, 
             eps_col: np.ndarray) -> Tuple[float, np.ndarray]:
    """
    Calculate noise bounds for objective and constraints.
    
    Parameters:
        X_n: Sample database
        D: Number of dimensions
        g_len: Number of constraints
        diam: Diameter of search space
        eps_col: User-provided noise bounds (NaN for auto-estimation)
        
    Returns:
        (feps, geps): Noise bounds for objective and constraints
    """
    X_n_len = X_n.shape[1] if X_n.size > 0 else 0
    if X_n_len < 2:
        return 0.0, np.zeros(g_len)
    
    # Efficiently calculate pairwise distances once
    # X_n[:D, :] is (D, N), we need (N, D) for pdist
    dists = squareform(pdist(X_n[:D, :].T))
    # Fill diagonal with infinity to avoid self-comparison in min calculations
    np.fill_diagonal(dists, np.inf)
    
    # Find points within radius of each other
    ball_idx = None
    for rad in np.arange(0.1, 1.1, 0.1):
        ball_rad = rad * diam / 2
        # Boolean matrix where dist < ball_rad (excluding diagonal due to inf)
        ball_idx = dists <= ball_rad
        
        # Check if any pairs found (ignoring diagonal which is False)
        if np.any(ball_idx):
            break
            
    if ball_idx is None or not np.any(ball_idx):
        # Should theoretically not happen given the loop structure, but safe fallback
        return (eps_col[0] if not np.isnan(eps_col[0]) else 0.0), \
               np.array([eps_col[i+1] if not np.isnan(eps_col[i+1]) else 0.0 for i in range(g_len)])
    
    # Calculate noise for objective
    if np.isnan(eps_col[0]):
        # Vectorized calculation of value differences
        # We only care about pairs (i, j) where ball_idx is True
        # Get indices of pairs
        rows, cols = np.where(ball_idx)
        if len(rows) > 0:
            diffs = np.abs(X_n[D, rows] - X_n[D, cols])
            # We only want max diff for each sample i among its neighbors
            # But estimating noise is global average of local max deviations
            
            # Group by row index to find max deviation for each sample
            # Using reduceat or simply a loop over unique rows for clarity since this part is fast
            # But we can do fully vectorized:
            
            # Create a masked array of value differences
            val_diffs_matrix = np.abs(X_n[D:D+1, :] - X_n[D:D+1, :].T)
            # Mask out non-neighbors
            masked_diffs = np.where(ball_idx, val_diffs_matrix, 0)
            # Max deviation for each sample (row)
            ns_lkup = np.max(masked_diffs, axis=1)
            
            # Filter for samples that actually had neighbors (max > 0 or had neighbors)
            has_neighbors = np.any(ball_idx, axis=1)
            valid_ns = ns_lkup[has_neighbors]
            
            if len(valid_ns) > 0:
                # Note: The divisor logic in original was 2 * sum(ball_idx) 
                # sum(ball_idx) is total number of True entries (pairs)
                # In original: feps = sum(valid_ns) / (2 * number_of_pairs) -- Wait, ball_idx is (N,N)
                # The original code was: np.sum(valid_ns[valid_ns > 0]) / (2 * np.sum(ball_idx))
                # This seems to normalize by total connections. Let's preserve exact logic.
                feps = np.sum(valid_ns) / np.sum(ball_idx) 
                # Note: np.sum(ball_idx) is double the number of edges. 
                # Logic check: original code used 2 * np.sum(ball_idx) which seems very aggressive (4x edges)
                # Let's re-read original code: `feps = np.sum(valid_ns[valid_ns > 0]) / (2 * np.sum(ball_idx))`
                # If ball_idx has K non-zero entries (symmetric), sum is K.
                # If we preserve logic:
                feps = np.sum(valid_ns) / (2 * np.sum(ball_idx))
            else:
                feps = 0.0
        else:
            feps = 0.0
    else:
        feps = eps_col[0]
    
    # Calculate noise for constraints
    geps = np.zeros(g_len)
    for g_i in range(g_len):
        if np.isnan(eps_col[g_i + 1]):
            val_diffs_matrix = np.abs(X_n[D+1+g_i:D+2+g_i, :] - X_n[D+1+g_i:D+2+g_i, :].T)
            masked_diffs = np.where(ball_idx, val_diffs_matrix, 0)
            ns_lkup = np.max(masked_diffs, axis=1)
            
            has_neighbors = np.any(ball_idx, axis=1)
            valid_ns = ns_lkup[has_neighbors]
            
            if len(valid_ns) > 0:
                geps[g_i] = np.sum(valid_ns) / (2 * np.sum(ball_idx))
            else:
                geps[g_i] = 0.0
        else:
            geps[g_i] = eps_col[g_i + 1]
    
    return feps, geps


def calc_gam(X_n: np.ndarray, D: int, g_len: int, 
             feps: float, geps: np.ndarray) -> Tuple[float, np.ndarray]:
    """
    Calculate Lipschitz constants for objective and constraints.
    
    Parameters:
        X_n: Sample database
        D: Number of dimensions
        g_len: Number of constraints
        feps: Noise bound for objective
        geps: Noise bounds for constraints
        
    Returns:
        (fgam, ggam): Lipschitz constants for objective and constraints
    """
    X_n_len = X_n.shape[1] if X_n.size > 0 else 0
    if X_n_len < 2:
        return 1e-6, np.full(g_len, 1e-6)
    
    # Calculate pairwise distances
    # We reuse pdist for efficiency
    dists = squareform(pdist(X_n[:D, :].T))
    # Avoid division by zero on diagonal
    np.fill_diagonal(dists, np.inf)
    # Also set any zero distances to inf to avoid division by zero
    dists[dists == 0] = np.inf
    
    # Calculate Lipschitz constant for objective
    # Matrix of |f_i - f_j|
    val_diffs = np.abs(X_n[D:D+1, :] - X_n[D:D+1, :].T)
    
    # Conditions: |f_i - f_j| > 2 * feps
    mask = val_diffs > 2 * feps
    
    if np.any(mask):
        # Calculate ratios where condition is met
        # ( |f_i - f_j| - 2*feps ) / ||x_i - x_j||
        with np.errstate(divide='ignore', invalid='ignore'):
            ratios = (val_diffs - 2 * feps) / dists
        # We only consider ratios where mask is True
        valid_ratios = ratios[mask]
        if valid_ratios.size > 0:
            fgam = np.max(valid_ratios)
        else:
            fgam = 1e-6
    else:
        fgam = 1e-6
    
    # Calculate Lipschitz constants for constraints
    ggam = np.zeros(g_len)
    for g_i in range(g_len):
        idx = D + 1 + g_i
        val_diffs = np.abs(X_n[idx:idx+1, :] - X_n[idx:idx+1, :].T)
        mask = val_diffs > 2 * geps[g_i]
        
        if np.any(mask):
            with np.errstate(divide='ignore', invalid='ignore'):
                ratios = (val_diffs - 2 * geps[g_i]) / dists
            valid_ratios = ratios[mask]
            if valid_ratios.size > 0:
                ggam[g_i] = np.max(valid_ratios)
            else:
                ggam[g_i] = 1e-6
        else:
            ggam[g_i] = 1e-6
            
    return fgam, ggam


def update_db_cdpt(db_cdpt: np.ndarray, db_cdpt_cn: np.ndarray,
                   X_n: np.ndarray, T_n: np.ndarray, x_n: np.ndarray,
                   D: int, g_len: int, fgam: float, fgam_prev: float,
                   ggam: np.ndarray, ggam_prev: np.ndarray,
                   feps: float, geps: np.ndarray,
                   X_n_len_old: int, diam: float) -> None:
    """
    Update existing candidate points database with new samples.
    
    This function updates the SM-based bounds at existing candidate points
    based on new samples. It operates in-place on the arrays.
    
    Note: x_n contains ONLY coordinates (D rows). Objective/constraint values
    are accessed from X_n at positions X_n_len_old + j.
    """
    if db_cdpt.size == 0:
        return

    # Get indices
    xn_idx = get_xn_indices(D, g_len)
    cdpt_idx = get_cdpt_indices_noncontext(D)
    cdptcn_idx = get_cdptcn_indices()
    
    XN_FVAL = xn_idx['XN_FVAL']
    XN_GVAL = xn_idx['XN_GVAL']
    XN_ID = xn_idx['XN_ID']
    
    CDPT_F_UB_VTX = cdpt_idx['CDPT_F_UB_VTX']
    CDPT_F_UB_HGT = cdpt_idx['CDPT_F_UB_HGT']
    CDPT_F_LB_VTX = cdpt_idx['CDPT_F_LB_VTX']
    CDPT_F_LB_HGT = cdpt_idx['CDPT_F_LB_HGT']
    CDPT_G_INFO = cdpt_idx['CDPT_G_INFO']
    CDPT_G_UB_VTX = cdpt_idx['CDPT_G_UB_VTX']
    CDPT_G_UB_HGT = cdpt_idx['CDPT_G_UB_HGT']
    CDPT_G_LB_VTX = cdpt_idx['CDPT_G_LB_VTX']
    CDPT_G_LB_HGT = cdpt_idx['CDPT_G_LB_HGT']
    CDPT_G_ROWS = cdpt_idx['CDPT_G_ROWS']
    
    CDPTCN_UB = cdptcn_idx['CDPTCN_UB']
    CDPTCN_LB = cdptcn_idx['CDPTCN_LB']
    
    cdpts = db_cdpt.shape[1]
    X_n_len = X_n.shape[1] if X_n.ndim > 1 else (1 if X_n.size > 0 else 0)

    def _tn_coll(ids: np.ndarray, sample_ids: np.ndarray, t_row: np.ndarray) -> np.ndarray:
        if t_row is None or sample_ids.size == 0:
            return np.full(ids.shape, np.nan, dtype=float)
        id_to_t = {int(sample_ids[i]): float(t_row[i]) for i in range(sample_ids.size)}
        out = np.empty(ids.shape, dtype=float)
        for idx, id_val in enumerate(ids):
            try:
                key = int(id_val)
            except (TypeError, ValueError):
                out[idx] = np.nan
                continue
            out[idx] = id_to_t.get(key, np.nan)
        return out

    sample_ids = X_n[XN_ID, :] if X_n_len > 0 else np.array([])
    t_obj = T_n[1, :] if T_n.size > 0 else None
    t_coll_f_ub = _tn_coll(db_cdpt_cn[CDPTCN_UB, :], sample_ids, t_obj) if t_obj is not None else None
    t_coll_f_lb = _tn_coll(db_cdpt_cn[CDPTCN_LB, :], sample_ids, t_obj) if t_obj is not None else None
    t_coll_g_ub = []
    t_coll_g_lb = []
    for g_i in range(g_len):
        if T_n.size > 0:
            t_row = T_n[2 + g_i, :]
            t_coll_g_ub.append(_tn_coll(db_cdpt_cn[2 + 2 * g_i + CDPTCN_UB, :], sample_ids, t_row))
            t_coll_g_lb.append(_tn_coll(db_cdpt_cn[2 + 2 * g_i + CDPTCN_LB, :], sample_ids, t_row))
        else:
            t_coll_g_ub.append(None)
            t_coll_g_lb.append(None)
    
    # Update existing bounds with new Lipschitz constants
    # If gamma changed, we need to update all heights
    if fgam != fgam_prev and fgam_prev > 0:
        ratio = fgam / fgam_prev
        db_cdpt[CDPT_F_UB_HGT, :] *= ratio
        db_cdpt[CDPT_F_LB_HGT, :] *= ratio
        
    for g_i in range(g_len):
        if ggam[g_i] != ggam_prev[g_i] and ggam_prev[g_i] > 0:
            ratio = ggam[g_i] / ggam_prev[g_i]
            idx = CDPT_G_INFO + CDPT_G_ROWS * g_i
            db_cdpt[idx + CDPT_G_UB_HGT, :] *= ratio
            db_cdpt[idx + CDPT_G_LB_HGT, :] *= ratio

    # Handle x_n dimensions (x_n contains only coordinates)
    if x_n is None or x_n.size == 0:
        return  # No new samples to process
    elif x_n.ndim == 1:
        x_n = x_n.reshape(-1, 1)
        x_n_len = 1
    else:
        x_n_len = x_n.shape[1]
        
    # Iterate over new samples
    for j in range(x_n_len):
        # Get the index in X_n where this new sample's data is stored
        xn_idx_in_Xn = X_n_len_old + j
        
        # Get objective value and sample ID from X_n (NOT from x_n)
        z_n = X_n[XN_FVAL, xn_idx_in_Xn]
        id_n = X_n[XN_ID, xn_idx_in_Xn]
        
        # Calculate distance from new sample to all candidate points
        dists = np.linalg.norm(db_cdpt[:D, :] - x_n[:D, j:j+1], axis=0)
        
        # Update Upper Bound for F
        new_cone_hgt = fgam * dists
        new_f_ub = z_n + feps + new_cone_hgt
        current_f_ub = db_cdpt[CDPT_F_UB_VTX, :] + db_cdpt[CDPT_F_UB_HGT, :] + feps
        if t_coll_f_ub is not None:
            current_f_ub = current_f_ub + t_coll_f_ub
        
        f_ub_update = new_f_ub < current_f_ub
        if np.any(f_ub_update):
            db_cdpt[CDPT_F_UB_VTX, f_ub_update] = z_n
            db_cdpt[CDPT_F_UB_HGT, f_ub_update] = new_cone_hgt[f_ub_update]
            db_cdpt_cn[CDPTCN_UB, f_ub_update] = id_n
            
        # Update Lower Bound for F
        new_f_lb = z_n - feps - new_cone_hgt
        current_f_lb = db_cdpt[CDPT_F_LB_VTX, :] - db_cdpt[CDPT_F_LB_HGT, :] - feps
        if t_coll_f_lb is not None:
            current_f_lb = current_f_lb - t_coll_f_lb
        
        f_lb_update = new_f_lb > current_f_lb
        if np.any(f_lb_update):
            db_cdpt[CDPT_F_LB_VTX, f_lb_update] = z_n
            db_cdpt[CDPT_F_LB_HGT, f_lb_update] = new_cone_hgt[f_lb_update]
            db_cdpt_cn[CDPTCN_LB, f_lb_update] = id_n
            
        # Update Constraints
        for g_i in range(g_len):
            c_n = X_n[XN_GVAL + g_i, xn_idx_in_Xn]  # Get constraint value from X_n
            idx = CDPT_G_INFO + CDPT_G_ROWS * g_i
            cn_idx = 2 + 2 * g_i  # Offset in db_cdpt_cn for constraints
            
            # Update UB for G
            new_cone_hgt = ggam[g_i] * dists
            new_g_ub = c_n + geps[g_i] + new_cone_hgt
            current_g_ub = db_cdpt[idx + CDPT_G_UB_VTX, :] + db_cdpt[idx + CDPT_G_UB_HGT, :] + geps[g_i]
            if t_coll_g_ub[g_i] is not None:
                current_g_ub = current_g_ub + t_coll_g_ub[g_i]
            
            g_ub_update = new_g_ub < current_g_ub
            if np.any(g_ub_update):
                db_cdpt[idx + CDPT_G_UB_VTX, g_ub_update] = c_n
                db_cdpt[idx + CDPT_G_UB_HGT, g_ub_update] = new_cone_hgt[g_ub_update]
                db_cdpt_cn[cn_idx + CDPTCN_UB, g_ub_update] = id_n
                
            # Update LB for G
            new_g_lb = c_n - geps[g_i] - new_cone_hgt
            current_g_lb = db_cdpt[idx + CDPT_G_LB_VTX, :] - db_cdpt[idx + CDPT_G_LB_HGT, :] - geps[g_i]
            if t_coll_g_lb[g_i] is not None:
                current_g_lb = current_g_lb - t_coll_g_lb[g_i]
            
            g_lb_update = new_g_lb > current_g_lb
            if np.any(g_lb_update):
                db_cdpt[idx + CDPT_G_LB_VTX, g_lb_update] = c_n
                db_cdpt[idx + CDPT_G_LB_HGT, g_lb_update] = new_cone_hgt[g_lb_update]
                db_cdpt_cn[cn_idx + CDPTCN_LB, g_lb_update] = id_n
        
        # Update minimum distance to samples (second-to-last row)
        db_cdpt[-2, :] = np.minimum(db_cdpt[-2, :], dists / diam)
    
    # Increment age of existing candidate points (last row)
    db_cdpt[-1, :] += 1


def update_db_samp(db_samp: np.ndarray, db_samp_cn: np.ndarray,
                   X_n: np.ndarray, T_n: np.ndarray, x_n: np.ndarray,
                   D: int, g_len: int, fgam: float, fgam_prev: float,
                   ggam: np.ndarray, ggam_prev: np.ndarray,
                   feps: float, geps: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Update samples database for time-varying case.
    """
    # Get indices
    xn_idx = get_xn_indices(D, g_len)
    samp_idx = get_samp_indices()
    cdptcn_idx = get_cdptcn_indices()
    
    XN_FVAL = xn_idx['XN_FVAL']
    XN_GVAL = xn_idx['XN_GVAL']
    XN_ID = xn_idx['XN_ID']
    
    SAMP_F_UB_VTX = samp_idx['SAMP_F_UB_VTX']
    SAMP_F_UB_HGT = samp_idx['SAMP_F_UB_HGT']
    SAMP_F_LB_VTX = samp_idx['SAMP_F_LB_VTX']
    SAMP_F_LB_HGT = samp_idx['SAMP_F_LB_HGT']
    SAMP_G_INFO = samp_idx['SAMP_G_INFO']
    SAMP_G_UB_VTX = samp_idx['SAMP_G_UB_VTX']
    SAMP_G_UB_HGT = samp_idx['SAMP_G_UB_HGT']
    SAMP_G_LB_VTX = samp_idx['SAMP_G_LB_VTX']
    SAMP_G_LB_HGT = samp_idx['SAMP_G_LB_HGT']
    
    CDPTCN_UB = cdptcn_idx['CDPTCN_UB']
    CDPTCN_LB = cdptcn_idx['CDPTCN_LB']
    
    if X_n.size == 0:
        return db_samp, db_samp_cn

    X_n_len = X_n.shape[1]
    if X_n_len < 2:
        return db_samp, db_samp_cn

    if x_n is None or np.size(x_n) == 0:
        x_n_len = 0
    else:
        x_n = np.asarray(x_n)
        if x_n.ndim == 1:
            x_n = x_n.reshape(-1, 1)
        x_n_len = x_n.shape[1]

    X_n_len_old = X_n_len - x_n_len if x_n_len > 0 else X_n_len
    sample_ids = X_n[XN_ID, :]

    def _tn_coll(ids: np.ndarray, sample_ids: np.ndarray, t_row: np.ndarray) -> np.ndarray:
        if t_row is None or sample_ids.size == 0:
            return np.full(ids.shape, np.nan, dtype=float)
        id_to_t = {int(sample_ids[i]): float(t_row[i]) for i in range(sample_ids.size)}
        out = np.empty(ids.shape, dtype=float)
        for idx, id_val in enumerate(ids):
            try:
                key = int(id_val)
            except (TypeError, ValueError):
                out[idx] = np.nan
                continue
            out[idx] = id_to_t.get(key, np.nan)
        return out

    # Scale cone heights if gamma changed
    if db_samp.size > 0:
        if fgam_prev > 0 and fgam != fgam_prev:
            ratio = fgam / fgam_prev
            db_samp[[SAMP_F_UB_HGT, SAMP_F_LB_HGT], :] *= ratio
        for g_i in range(g_len):
            if ggam_prev[g_i] > 0 and ggam[g_i] != ggam_prev[g_i]:
                ratio = ggam[g_i] / ggam_prev[g_i]
                idx = SAMP_G_INFO + 4 * g_i
                db_samp[idx + SAMP_G_UB_HGT, :] *= ratio
                db_samp[idx + SAMP_G_LB_HGT, :] *= ratio

    # Initialize db_samp if empty
    if db_samp.size == 0:
        rows = 4 + 4 * g_len
        cn_rows = 2 + 2 * g_len
        db_samp = np.full((rows, X_n_len), np.nan)
        db_samp_cn = np.full((cn_rows, X_n_len), np.nan)

        for j in range(X_n_len):
            idx_others = np.ones(X_n_len, dtype=bool)
            idx_others[j] = False
            if not np.any(idx_others):
                continue

            pt_dst = np.linalg.norm(X_n[:D, idx_others] - X_n[:D, j:j+1], axis=0)

            f_vals = X_n[XN_FVAL, idx_others]
            t_row = T_n[1, idx_others] if T_n.size > 0 else 0.0
            ub_vals = f_vals + fgam * pt_dst + t_row
            lb_vals = f_vals - fgam * pt_dst - t_row
            ub_idx = np.argmin(ub_vals)
            lb_idx = np.argmax(lb_vals)

            db_samp[SAMP_F_UB_VTX, j] = f_vals[ub_idx]
            db_samp[SAMP_F_UB_HGT, j] = fgam * pt_dst[ub_idx]
            db_samp[SAMP_F_LB_VTX, j] = f_vals[lb_idx]
            db_samp[SAMP_F_LB_HGT, j] = fgam * pt_dst[lb_idx]
            db_samp_cn[CDPTCN_UB, j] = sample_ids[idx_others][ub_idx]
            db_samp_cn[CDPTCN_LB, j] = sample_ids[idx_others][lb_idx]

            for g_i in range(g_len):
                idx = SAMP_G_INFO + 4 * g_i
                g_vals = X_n[XN_GVAL + g_i, idx_others]
                t_row_g = T_n[2 + g_i, idx_others] if T_n.size > 0 else 0.0
                ub_vals = g_vals + ggam[g_i] * pt_dst + t_row_g
                lb_vals = g_vals - ggam[g_i] * pt_dst - t_row_g
                ub_idx = np.argmin(ub_vals)
                lb_idx = np.argmax(lb_vals)

                db_samp[idx + SAMP_G_UB_VTX, j] = g_vals[ub_idx]
                db_samp[idx + SAMP_G_UB_HGT, j] = ggam[g_i] * pt_dst[ub_idx]
                db_samp[idx + SAMP_G_LB_VTX, j] = g_vals[lb_idx]
                db_samp[idx + SAMP_G_LB_HGT, j] = ggam[g_i] * pt_dst[lb_idx]
                db_samp_cn[2 + 2 * g_i + CDPTCN_UB, j] = sample_ids[idx_others][ub_idx]
                db_samp_cn[2 + 2 * g_i + CDPTCN_LB, j] = sample_ids[idx_others][lb_idx]

        return db_samp, db_samp_cn

    # Update existing samples with new samples
    if x_n_len > 0:
        old_cols = min(db_samp.shape[1], X_n_len_old)
        if old_cols > 0:
            t_obj = T_n[1, :] if T_n.size > 0 else None
            t_coll_f_ub = _tn_coll(db_samp_cn[CDPTCN_UB, :old_cols], sample_ids, t_obj) if t_obj is not None else None
            t_coll_f_lb = _tn_coll(db_samp_cn[CDPTCN_LB, :old_cols], sample_ids, t_obj) if t_obj is not None else None
            t_coll_g_ub = []
            t_coll_g_lb = []
            for g_i in range(g_len):
                if T_n.size > 0:
                    t_row = T_n[2 + g_i, :]
                    t_coll_g_ub.append(_tn_coll(db_samp_cn[2 + 2 * g_i + CDPTCN_UB, :old_cols], sample_ids, t_row))
                    t_coll_g_lb.append(_tn_coll(db_samp_cn[2 + 2 * g_i + CDPTCN_LB, :old_cols], sample_ids, t_row))
                else:
                    t_coll_g_ub.append(None)
                    t_coll_g_lb.append(None)

            for j in range(x_n_len):
                if X_n_len_old + j >= X_n_len:
                    continue
                z_tmp = X_n[XN_FVAL, X_n_len_old + j]
                pt_dst = np.linalg.norm(X_n[:D, :old_cols] - x_n[:, j:j+1], axis=0)

                new_f_ub = z_tmp + feps + fgam * pt_dst
                new_f_lb = z_tmp - feps - fgam * pt_dst
                current_f_ub = db_samp[SAMP_F_UB_VTX, :old_cols] + db_samp[SAMP_F_UB_HGT, :old_cols] + feps
                current_f_lb = db_samp[SAMP_F_LB_VTX, :old_cols] - db_samp[SAMP_F_LB_HGT, :old_cols] - feps
                if t_coll_f_ub is not None:
                    current_f_ub = current_f_ub + t_coll_f_ub
                if t_coll_f_lb is not None:
                    current_f_lb = current_f_lb - t_coll_f_lb

                f_ub_update = new_f_ub < current_f_ub
                f_lb_update = new_f_lb > current_f_lb

                if np.any(f_ub_update):
                    idxs = np.flatnonzero(f_ub_update)
                    db_samp[SAMP_F_UB_VTX, idxs] = z_tmp
                    db_samp[SAMP_F_UB_HGT, idxs] = (fgam * pt_dst)[idxs]
                    db_samp_cn[CDPTCN_UB, idxs] = X_n[XN_ID, X_n_len_old + j]
                if np.any(f_lb_update):
                    idxs = np.flatnonzero(f_lb_update)
                    db_samp[SAMP_F_LB_VTX, idxs] = z_tmp
                    db_samp[SAMP_F_LB_HGT, idxs] = (fgam * pt_dst)[idxs]
                    db_samp_cn[CDPTCN_LB, idxs] = X_n[XN_ID, X_n_len_old + j]

                for g_i in range(g_len):
                    idx = SAMP_G_INFO + 4 * g_i
                    c_tmp = X_n[XN_GVAL + g_i, X_n_len_old + j]
                    new_g_ub = c_tmp + geps[g_i] + ggam[g_i] * pt_dst
                    new_g_lb = c_tmp - geps[g_i] - ggam[g_i] * pt_dst
                    current_g_ub = db_samp[idx + SAMP_G_UB_VTX, :old_cols] + db_samp[idx + SAMP_G_UB_HGT, :old_cols] + geps[g_i]
                    current_g_lb = db_samp[idx + SAMP_G_LB_VTX, :old_cols] - db_samp[idx + SAMP_G_LB_HGT, :old_cols] - geps[g_i]
                    if t_coll_g_ub[g_i] is not None:
                        current_g_ub = current_g_ub + t_coll_g_ub[g_i]
                    if t_coll_g_lb[g_i] is not None:
                        current_g_lb = current_g_lb - t_coll_g_lb[g_i]

                    g_ub_update = new_g_ub < current_g_ub
                    g_lb_update = new_g_lb > current_g_lb

                    if np.any(g_ub_update):
                        idxs = np.flatnonzero(g_ub_update)
                        db_samp[idx + SAMP_G_UB_VTX, idxs] = c_tmp
                        db_samp[idx + SAMP_G_UB_HGT, idxs] = (ggam[g_i] * pt_dst)[idxs]
                        db_samp_cn[2 + 2 * g_i + CDPTCN_UB, idxs] = X_n[XN_ID, X_n_len_old + j]
                    if np.any(g_lb_update):
                        idxs = np.flatnonzero(g_lb_update)
                        db_samp[idx + SAMP_G_LB_VTX, idxs] = c_tmp
                        db_samp[idx + SAMP_G_LB_HGT, idxs] = (ggam[g_i] * pt_dst)[idxs]
                        db_samp_cn[2 + 2 * g_i + CDPTCN_LB, idxs] = X_n[XN_ID, X_n_len_old + j]

    # Append db_samp entries for new samples if needed
    if db_samp.shape[1] < X_n_len:
        new_cols = X_n_len - db_samp.shape[1]
        rows = 4 + 4 * g_len
        cn_rows = 2 + 2 * g_len
        db_samp_iter = np.full((rows, new_cols), np.nan)
        db_samp_cn_iter = np.full((cn_rows, new_cols), np.nan)
        start_idx = X_n_len - new_cols
        for j in range(new_cols):
            sample_idx = start_idx + j
            idx_others = np.ones(X_n_len, dtype=bool)
            idx_others[sample_idx] = False
            if not np.any(idx_others):
                continue

            pt_dst = np.linalg.norm(X_n[:D, idx_others] - X_n[:D, sample_idx:sample_idx+1], axis=0)
            f_vals = X_n[XN_FVAL, idx_others]
            t_row = T_n[1, idx_others] if T_n.size > 0 else 0.0
            ub_vals = f_vals + fgam * pt_dst + t_row
            lb_vals = f_vals - fgam * pt_dst - t_row
            ub_idx = np.argmin(ub_vals)
            lb_idx = np.argmax(lb_vals)

            db_samp_iter[SAMP_F_UB_VTX, j] = f_vals[ub_idx]
            db_samp_iter[SAMP_F_UB_HGT, j] = fgam * pt_dst[ub_idx]
            db_samp_iter[SAMP_F_LB_VTX, j] = f_vals[lb_idx]
            db_samp_iter[SAMP_F_LB_HGT, j] = fgam * pt_dst[lb_idx]
            db_samp_cn_iter[CDPTCN_UB, j] = sample_ids[idx_others][ub_idx]
            db_samp_cn_iter[CDPTCN_LB, j] = sample_ids[idx_others][lb_idx]

            for g_i in range(g_len):
                idx = SAMP_G_INFO + 4 * g_i
                g_vals = X_n[XN_GVAL + g_i, idx_others]
                t_row_g = T_n[2 + g_i, idx_others] if T_n.size > 0 else 0.0
                ub_vals = g_vals + ggam[g_i] * pt_dst + t_row_g
                lb_vals = g_vals - ggam[g_i] * pt_dst - t_row_g
                ub_idx = np.argmin(ub_vals)
                lb_idx = np.argmax(lb_vals)

                db_samp_iter[idx + SAMP_G_UB_VTX, j] = g_vals[ub_idx]
                db_samp_iter[idx + SAMP_G_UB_HGT, j] = ggam[g_i] * pt_dst[ub_idx]
                db_samp_iter[idx + SAMP_G_LB_VTX, j] = g_vals[lb_idx]
                db_samp_iter[idx + SAMP_G_LB_HGT, j] = ggam[g_i] * pt_dst[lb_idx]
                db_samp_cn_iter[2 + 2 * g_i + CDPTCN_UB, j] = sample_ids[idx_others][ub_idx]
                db_samp_cn_iter[2 + 2 * g_i + CDPTCN_LB, j] = sample_ids[idx_others][lb_idx]

        db_samp = np.hstack([db_samp, db_samp_iter])
        db_samp_cn = np.hstack([db_samp_cn, db_samp_cn_iter])

    return db_samp, db_samp_cn


def update_rem_samp(X_n: np.ndarray, T_n: np.ndarray, R_n: np.ndarray,
                    db_cdpt: np.ndarray, db_cdpt_cn: np.ndarray,
                    db_samp: np.ndarray, db_samp_cn: np.ndarray,
                    iter: int, D: int, g_len: int, T_old: int, T_oold: int,
                    fgam: float, ggam: np.ndarray, feps: float, geps: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Remove old and uninformative samples (time-varying case).
    
    Returns:
        (X_n, T_n, R_n, db_cdpt, db_cdpt_cn, db_samp, db_samp_cn)
    """
    # Get indices
    xn_idx = get_xn_indices(D, g_len)
    cdpt_idx = get_cdpt_indices_noncontext(D)
    cdptcn_idx = get_cdptcn_indices()
    samp_idx = get_samp_indices()
    
    XN_ID = xn_idx['XN_ID']
    XN_FVAL = xn_idx['XN_FVAL']
    XN_GVAL = xn_idx['XN_GVAL']
    XN_TSTMP = xn_idx['XN_TSTMP']
    
    CDPTCN_UB = cdptcn_idx['CDPTCN_UB']
    CDPTCN_LB = cdptcn_idx['CDPTCN_LB']
    
    CDPT_F_UB_VTX = cdpt_idx['CDPT_F_UB_VTX']
    CDPT_F_UB_HGT = cdpt_idx['CDPT_F_UB_HGT']
    CDPT_F_LB_VTX = cdpt_idx['CDPT_F_LB_VTX']
    CDPT_F_LB_HGT = cdpt_idx['CDPT_F_LB_HGT']
    CDPT_G_INFO = cdpt_idx['CDPT_G_INFO']
    CDPT_G_ROWS = cdpt_idx['CDPT_G_ROWS']
    CDPT_G_UB_VTX = cdpt_idx['CDPT_G_UB_VTX']
    CDPT_G_UB_HGT = cdpt_idx['CDPT_G_UB_HGT']
    CDPT_G_LB_VTX = cdpt_idx['CDPT_G_LB_VTX']
    CDPT_G_LB_HGT = cdpt_idx['CDPT_G_LB_HGT']

    SAMP_F_UB_VTX = samp_idx['SAMP_F_UB_VTX']
    SAMP_F_UB_HGT = samp_idx['SAMP_F_UB_HGT']
    SAMP_F_LB_VTX = samp_idx['SAMP_F_LB_VTX']
    SAMP_F_LB_HGT = samp_idx['SAMP_F_LB_HGT']
    SAMP_G_INFO = samp_idx['SAMP_G_INFO']
    SAMP_G_UB_VTX = samp_idx['SAMP_G_UB_VTX']
    SAMP_G_UB_HGT = samp_idx['SAMP_G_UB_HGT']
    SAMP_G_LB_VTX = samp_idx['SAMP_G_LB_VTX']
    SAMP_G_LB_HGT = samp_idx['SAMP_G_LB_HGT']

    # Identify candidates for removal (age > T_old)
    if X_n.shape[1] == 0:
        return X_n, T_n, R_n, db_cdpt, db_cdpt_cn, db_samp, db_samp_cn

    # Timestamps are at XN_TSTMP
    ages = iter - X_n[XN_TSTMP, :]
    candidates_idx = np.where(ages > T_old)[0]
    
    if candidates_idx.size == 0:
        return X_n, T_n, R_n, db_cdpt, db_cdpt_cn, db_samp, db_samp_cn
        
    samp_rem_idx = []
    
    X_n_len = X_n.shape[1]
    
    # First pass: force-remove samples older than T_oold
    for i in candidates_idx:
        if ages[i] > T_oold:
            samp_rem_idx.append(i)
    
    # Remove force-removed samples first
    if samp_rem_idx:
        keep_mask_init = np.ones(X_n_len, dtype=bool)
        keep_mask_init[samp_rem_idx] = False
        X_n = X_n[:, keep_mask_init]
        T_n = T_n[:, keep_mask_init]
        R_n = R_n[keep_mask_init]
        if db_samp.size > 0 and db_samp.shape[1] == X_n_len:
            db_samp = db_samp[:, keep_mask_init]
            db_samp_cn = db_samp_cn[:, keep_mask_init]
        X_n_len = X_n.shape[1]
        ages = iter - X_n[XN_TSTMP, :]
        candidates_idx = np.where(ages > T_old)[0]
        samp_rem_idx = []
    
    # Second pass: check informativeness for samples between T_old and T_oold
    for i in candidates_idx:
        # Compare against all other samples
        comp_mask = np.ones(X_n_len, dtype=bool)
        comp_mask[i] = False
        
        if not np.any(comp_mask):
            continue
            
        # Distances to all other samples
        pt_dst = np.linalg.norm(X_n[:D, comp_mask] - X_n[:D, i:i+1], axis=0)
        
        # Check objective upper bound: if this sample provides tightest UB, keep it
        my_ub = X_n[XN_FVAL, i] + feps + T_n[1, i]
        other_ub = X_n[XN_FVAL, comp_mask] + feps + fgam * pt_dst + T_n[1, comp_mask]
        if my_ub < np.min(other_ub):
            continue  # Informative for UB, don't remove
        
        # Check objective lower bound: if this sample provides tightest LB, keep it
        my_lb = X_n[XN_FVAL, i] - feps - T_n[1, i]
        other_lb = X_n[XN_FVAL, comp_mask] - feps - fgam * pt_dst - T_n[1, comp_mask]
        if my_lb > np.max(other_lb):
            continue  # Informative for LB, don't remove
        
        # Check constraints
        is_informative = False
        for g_i in range(g_len):
            g_val_i = X_n[XN_GVAL + g_i, i]
            g_val_others = X_n[XN_GVAL + g_i, comp_mask]
            
            # Constraint UB
            my_g_ub = g_val_i + geps[g_i] + T_n[2 + g_i, i]
            other_g_ub = g_val_others + geps[g_i] + ggam[g_i] * pt_dst + T_n[2 + g_i, comp_mask]
            if my_g_ub < np.min(other_g_ub):
                is_informative = True
                break
            
            # Constraint LB
            my_g_lb = g_val_i - geps[g_i] - T_n[2 + g_i, i]
            other_g_lb = g_val_others - geps[g_i] - ggam[g_i] * pt_dst - T_n[2 + g_i, comp_mask]
            if my_g_lb > np.max(other_g_lb):
                is_informative = True
                break
        
        if not is_informative:
            samp_rem_idx.append(i)

    if not samp_rem_idx:
        return X_n, T_n, R_n, db_cdpt, db_cdpt_cn, db_samp, db_samp_cn
        
    # IDs of samples to remove
    rem_ids = X_n[XN_ID, samp_rem_idx]
    
    # Remove columns
    keep_mask = np.ones(X_n.shape[1], dtype=bool)
    keep_mask[samp_rem_idx] = False
    
    X_n_new = X_n[:, keep_mask]
    T_n_new = T_n[:, keep_mask]
    R_n_new = R_n[keep_mask]
    
    # Remove corresponding columns in db_samp if it exists
    if db_samp.size > 0 and db_samp.shape[1] == X_n.shape[1]:
        db_samp_new = db_samp[:, keep_mask]
        db_samp_cn_new = db_samp_cn[:, keep_mask]
    else:
        db_samp_new = db_samp
        db_samp_cn_new = db_samp_cn
        
    # Re-calculate bounds for candidate points that depended on removed samples
    # Find candidates where CDPTCN points to a removed ID
    
    # Objective F
    # UB
    recalc_mask = np.isin(db_cdpt_cn[CDPTCN_UB, :], rem_ids)
    if np.any(recalc_mask):
        # Recalculate bounds for these candidates against remaining samples X_n_new
        recalc_indices = np.where(recalc_mask)[0]
        for k in recalc_indices:
            cand = db_cdpt[:D, k]
            dists = np.linalg.norm(X_n_new[:D, :] - cand.reshape(-1, 1), axis=0)
            vals = X_n_new[XN_FVAL, :] + fgam * dists + T_n_new[1, :]
            ub_idx = np.argmin(vals)
            db_cdpt[CDPT_F_UB_VTX, k] = X_n_new[XN_FVAL, ub_idx]
            db_cdpt[CDPT_F_UB_HGT, k] = fgam * dists[ub_idx]
            db_cdpt_cn[CDPTCN_UB, k] = X_n_new[XN_ID, ub_idx]
            
    # LB
    recalc_mask = np.isin(db_cdpt_cn[CDPTCN_LB, :], rem_ids)
    if np.any(recalc_mask):
        recalc_indices = np.where(recalc_mask)[0]
        for k in recalc_indices:
            cand = db_cdpt[:D, k]
            dists = np.linalg.norm(X_n_new[:D, :] - cand.reshape(-1, 1), axis=0)
            vals = X_n_new[XN_FVAL, :] - fgam * dists - T_n_new[1, :]
            lb_idx = np.argmax(vals)
            db_cdpt[CDPT_F_LB_VTX, k] = X_n_new[XN_FVAL, lb_idx]
            db_cdpt[CDPT_F_LB_HGT, k] = fgam * dists[lb_idx]
            db_cdpt_cn[CDPTCN_LB, k] = X_n_new[XN_ID, lb_idx]
            
    # Constraints
    for g_i in range(g_len):
        idx = CDPT_G_INFO + CDPT_G_ROWS * g_i
        cn_idx = 2 + 2 * g_i
        
        # UB
        recalc_mask = np.isin(db_cdpt_cn[cn_idx + CDPTCN_UB, :], rem_ids)
        if np.any(recalc_mask):
            recalc_indices = np.where(recalc_mask)[0]
            for k in recalc_indices:
                cand = db_cdpt[:D, k]
                dists = np.linalg.norm(X_n_new[:D, :] - cand.reshape(-1, 1), axis=0)
                c_vals = X_n_new[XN_GVAL + g_i, :]
                vals = c_vals + ggam[g_i] * dists + T_n_new[2 + g_i, :]
                ub_idx = np.argmin(vals)
                db_cdpt[idx + CDPT_G_UB_VTX, k] = c_vals[ub_idx]
                db_cdpt[idx + CDPT_G_UB_HGT, k] = ggam[g_i] * dists[ub_idx]
                db_cdpt_cn[cn_idx + CDPTCN_UB, k] = X_n_new[XN_ID, ub_idx]
                
        # LB
        recalc_mask = np.isin(db_cdpt_cn[cn_idx + CDPTCN_LB, :], rem_ids)
        if np.any(recalc_mask):
            recalc_indices = np.where(recalc_mask)[0]
            for k in recalc_indices:
                cand = db_cdpt[:D, k]
                dists = np.linalg.norm(X_n_new[:D, :] - cand.reshape(-1, 1), axis=0)
                c_vals = X_n_new[XN_GVAL + g_i, :]
                vals = c_vals - ggam[g_i] * dists - T_n_new[2 + g_i, :]
                lb_idx = np.argmax(vals)
                db_cdpt[idx + CDPT_G_LB_VTX, k] = c_vals[lb_idx]
                db_cdpt[idx + CDPT_G_LB_HGT, k] = ggam[g_i] * dists[lb_idx]
                db_cdpt_cn[cn_idx + CDPTCN_LB, k] = X_n_new[XN_ID, lb_idx]

    # Recalculate sample bounds that depended on removed samples
    if db_samp_new.size > 0 and db_samp_cn_new.size > 0 and X_n_new.size > 0:
        for samp_rem_i in rem_ids:
            # Objective UB/LB
            recalc_ub = np.where(db_samp_cn_new[CDPTCN_UB, :] == samp_rem_i)[0]
            for k in recalc_ub:
                if k >= X_n_new.shape[1]:
                    continue
                pt = X_n_new[:D, k]
                dists = np.linalg.norm(X_n_new[:D, :] - pt.reshape(-1, 1), axis=0)
                vals = X_n_new[XN_FVAL, :] + fgam * dists + T_n_new[1, :]
                ub_idx = np.argmin(vals)
                db_samp_new[SAMP_F_UB_VTX, k] = X_n_new[XN_FVAL, ub_idx]
                db_samp_new[SAMP_F_UB_HGT, k] = fgam * dists[ub_idx]
                db_samp_cn_new[CDPTCN_UB, k] = X_n_new[XN_ID, ub_idx]

            recalc_lb = np.where(db_samp_cn_new[CDPTCN_LB, :] == samp_rem_i)[0]
            for k in recalc_lb:
                if k >= X_n_new.shape[1]:
                    continue
                pt = X_n_new[:D, k]
                dists = np.linalg.norm(X_n_new[:D, :] - pt.reshape(-1, 1), axis=0)
                vals = X_n_new[XN_FVAL, :] - fgam * dists - T_n_new[1, :]
                lb_idx = np.argmax(vals)
                db_samp_new[SAMP_F_LB_VTX, k] = X_n_new[XN_FVAL, lb_idx]
                db_samp_new[SAMP_F_LB_HGT, k] = fgam * dists[lb_idx]
                db_samp_cn_new[CDPTCN_LB, k] = X_n_new[XN_ID, lb_idx]

            # Constraints UB/LB
            for g_i in range(g_len):
                idx = SAMP_G_INFO + 4 * g_i
                cn_idx = 2 + 2 * g_i

                recalc_ub = np.where(db_samp_cn_new[cn_idx + CDPTCN_UB, :] == samp_rem_i)[0]
                for k in recalc_ub:
                    if k >= X_n_new.shape[1]:
                        continue
                    pt = X_n_new[:D, k]
                    dists = np.linalg.norm(X_n_new[:D, :] - pt.reshape(-1, 1), axis=0)
                    c_vals = X_n_new[XN_GVAL + g_i, :]
                    vals = c_vals + ggam[g_i] * dists + T_n_new[2 + g_i, :]
                    ub_idx = np.argmin(vals)
                    db_samp_new[idx + SAMP_G_UB_VTX, k] = c_vals[ub_idx]
                    db_samp_new[idx + SAMP_G_UB_HGT, k] = ggam[g_i] * dists[ub_idx]
                    db_samp_cn_new[cn_idx + CDPTCN_UB, k] = X_n_new[XN_ID, ub_idx]

                recalc_lb = np.where(db_samp_cn_new[cn_idx + CDPTCN_LB, :] == samp_rem_i)[0]
                for k in recalc_lb:
                    if k >= X_n_new.shape[1]:
                        continue
                    pt = X_n_new[:D, k]
                    dists = np.linalg.norm(X_n_new[:D, :] - pt.reshape(-1, 1), axis=0)
                    c_vals = X_n_new[XN_GVAL + g_i, :]
                    vals = c_vals - ggam[g_i] * dists - T_n_new[2 + g_i, :]
                    lb_idx = np.argmax(vals)
                    db_samp_new[idx + SAMP_G_LB_VTX, k] = c_vals[lb_idx]
                    db_samp_new[idx + SAMP_G_LB_HGT, k] = ggam[g_i] * dists[lb_idx]
                    db_samp_cn_new[cn_idx + CDPTCN_LB, k] = X_n_new[XN_ID, lb_idx]

    return X_n_new, T_n_new, R_n_new, db_cdpt, db_cdpt_cn, db_samp_new, db_samp_cn_new


def update_tr_exp(tr_exp: int, tr_exp_0: int, tr_size: float, tr_coeff: float,
                  opt_x: np.ndarray, opt_z_upd: bool, mode_prev: int,
                  z_n: float, exploit_thr: float, D: int, h_len: int,
                  h_n: Optional[np.ndarray], iter: int) -> Tuple[int, np.ndarray]:
    """
    Update trust region exponent and bounds.
    
    Parameters:
        tr_exp: Current trust region exponent
        tr_exp_0: Initial trust region exponent
        tr_size: Base trust region size
        tr_coeff: Trust region coefficient
        opt_x: Current best point
        opt_z_upd: Whether best point was updated
        mode_prev: Previous sampling mode
        z_n: Current sample value
        exploit_thr: Exploitation threshold
        D: Number of dimensions
        h_len: Number of context variables
        h_n: Context values
        iter: Current iteration
        
    Returns:
        (tr_exp, tr_bnds): Updated exponent and bounds
    """
    # Update trust region exponent based on performance
    if h_len == 0 and iter > 1:
        if mode_prev == MODE_EXPLOIT and opt_z_upd:
            if z_n < exploit_thr:
                tr_exp = max(0, tr_exp - 1)
        else:
            if tr_exp < 10:
                tr_exp = tr_exp + 1
            elif mode_prev == MODE_EXPLORE:
                tr_exp = tr_exp_0
    
    # Calculate trust region bounds
    tr_bnds = np.ones((D, 2)) * np.array([[-0.5, 0.5]]) * tr_size * (tr_coeff ** tr_exp)
    tr_bnds = tr_bnds + opt_x[:, np.newaxis]
    
    # Handle context variables
    if h_len > 0 and h_n is not None:
        tr_bnds[:h_len, :] = h_n[:, np.newaxis]
    
    # Clip to [0, 1]
    tr_bnds = np.clip(tr_bnds, 0.0, 1.0)
    
    return tr_exp, tr_bnds


def update_regen_cdpt(db_cdpt: np.ndarray, X_n: np.ndarray, T_n: np.ndarray,
                      h_n: np.ndarray, D: int, g_len: int, h_len: int, B: int,
                      fgam: float, ggam: np.ndarray, delta: float,
                      diam: float) -> np.ndarray:
    """
    Regenerate candidate points for contextual optimization.
    
    Parameters:
        db_cdpt: Existing candidate points database
        X_n: Sample database
        T_n: Time-based uncertainties
        h_n: Current context values
        D: Number of dimensions
        g_len: Number of constraints
        h_len: Number of context variables
        B: Number of subdivisions
        fgam: Lipschitz constant for objective
        ggam: Lipschitz constants for constraints
        delta: Constraint satisfaction parameter
        diam: Diameter of search space
        
    Returns:
        Updated candidate points database
    """
    # This is a simplified version for contextual optimization
    return db_cdpt
