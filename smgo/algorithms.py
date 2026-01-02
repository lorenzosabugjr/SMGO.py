"""
Core SMGO algorithms module.

This module contains all the core algorithmic components of the Set Membership
Global Optimization implementation.
"""

import numpy as np
from typing import Tuple, Optional
from scipy.optimize import linprog
from scipy.spatial.distance import cdist
import warnings


def update_gen_cdpt(
    db_cdpt: np.ndarray,
    db_cdpt_cn: np.ndarray, 
    X_n: np.ndarray,
    T_n: np.ndarray,
    x_n: np.ndarray,
    X_n_len_old: int,
    sbl_seq: np.ndarray,
    D: int,
    g_len: int,
    B: int,
    fgam: float,
    ggam: np.ndarray,
    feps: float,
    geps: np.ndarray,
    diam: float,
    delta: float,
    has_ineq: bool = False,
    A_iq: Optional[np.ndarray] = None,
    b_iq: Optional[np.ndarray] = None,
    X0: Optional[np.ndarray] = None,
    X0_len: int = 0,
    iter: int = 1
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate new candidate points and calculate their SM bounds."""
    
    # Constants
    XN_FVAL = D
    XN_GVAL = D + 1
    XN_ID = D + 1 + g_len
    XN_TSTMP = D + 2 + g_len
    
    CDPT_F_UB_VTX = D
    CDPT_F_UB_HGT = D + 1
    CDPT_F_LB_VTX = D + 2
    CDPT_F_LB_HGT = D + 3
    CDPT_F_LAMBDA = D + 4
    CDPT_F_ROWS = 5
    
    CDPT_G_INFO = D + 5
    CDPT_G_UB_VTX = 0
    CDPT_G_UB_HGT = 1
    CDPT_G_LB_VTX = 2
    CDPT_G_LB_HGT = 3
    CDPT_G_LAMBDA = 4
    CDPT_G_EST = 5
    CDPT_G_ROWS = 6
    
    CDPTCN_UB = 0
    CDPTCN_LB = 1
    
    X_n_len = X_n.shape[1] if X_n.size > 0 else 0
    
    # Total rows for candidate point database
    cdpt_rows = D + CDPT_F_ROWS + CDPT_G_ROWS * g_len + 2
    
    # Initialize database if empty
    if db_cdpt.size == 0 and sbl_seq.size > 0:
        sbl_size = sbl_seq.shape[1]
        sbl_dim = sbl_seq.shape[0]
        
        # Sobol sequence may have fewer dimensions than D (contextual case)
        # Pad with zeros for context dimensions
        if sbl_dim < D:
            sbl_padded = np.vstack([
                sbl_seq,
                np.zeros((D - sbl_dim, sbl_size))
            ])
        else:
            sbl_padded = sbl_seq
        
        db_cdpt_iter = np.vstack([
            sbl_padded,
            np.zeros((CDPT_F_ROWS + CDPT_G_ROWS * g_len + 2, sbl_size))
        ])
    else:
        db_cdpt_iter = np.empty((cdpt_rows, 0))
    
    # Process new sampling points
    if x_n is not None and x_n.size > 0:
        if x_n.ndim == 1:
            x_n = x_n.reshape(-1, 1)
        x_n_len = x_n.shape[1]
        
        for j in range(x_n_len):
            # Generate cardinal direction endpoints
            db_cdpt_end = np.zeros((db_cdpt_iter.shape[0], 2 * D))
            db_cdpt_end[:D, :] = np.tile(x_n[:, j:j+1], (1, 2 * D))
            
            for d in range(D):
                db_cdpt_end[d, 2*d] = 0
                db_cdpt_end[d, 2*d + 1] = 1
            
            # Handle linear inequalities if present
            if has_ineq and A_iq is not None and b_iq is not None:
                for cdpt_end_i in range(2 * D):
                    x_end = db_cdpt_end[:D, cdpt_end_i]
                    x_start = x_n[:, j]
                    if np.any(A_iq @ x_end > b_iq) and not np.array_equal(x_end, x_start):
                        d = (x_end > x_start).astype(float) - (x_end < x_start).astype(float)
                        if np.any(d != 0):
                            result = linprog(-1, A_iq @ d.reshape(-1, 1),
                                           b_iq - A_iq @ x_start, bounds=[(0, 1)])
                            if result.success:
                                db_cdpt_end[:D, cdpt_end_i] = x_start + result.x[0] * d
            
            # Add other sample points
            idx_others = np.ones(X_n_len, dtype=bool)
            if X_n_len_old + j < X_n_len:
                idx_others[X_n_len_old + j] = False
            if np.any(idx_others) and X_n.size > 0:
                other_points = np.vstack([
                    X_n[:D, idx_others],
                    np.zeros((db_cdpt_end.shape[0] - D, np.sum(idx_others)))
                ])
                db_cdpt_end = np.hstack([db_cdpt_end, other_points])
            
            # Clip to bounds
            db_cdpt_end[:D, :] = np.clip(db_cdpt_end[:D, :], 0.0, 1.0)
            
            # Generate candidates along directions
            for cdpt_w in np.arange(1, B) / B:
                new_points = cdpt_w * db_cdpt_end + (1 - cdpt_w) * np.vstack([
                    x_n[:, j:j+1],
                    np.zeros((CDPT_F_ROWS + CDPT_G_ROWS * g_len + 2, 1))
                ])
                db_cdpt_iter = np.hstack([db_cdpt_iter, new_points])
    
    # Calculate SM bounds for new candidates
    new_cdpts = db_cdpt_iter.shape[1]
    db_cdpt_cn_iter = np.zeros((2 + 2 * g_len, new_cdpts))
    
    if X_n.size > 0 and new_cdpts > 0:
        # Vectorized calculation of distances between all existing samples and all new candidates
        # X_n[:D, :] is (D, N), db_cdpt_iter[:D, :] is (D, M)
        # cdist expects (N, D) and (M, D), returns (N, M)
        dists = cdist(X_n[:D, :].T, db_cdpt_iter[:D, :].T)
        
        # --- Objective Bounds ---
        # Broadcast values: (N, 1) + scalar * (N, M) -> (N, M)
        f_ub_matrix = X_n[XN_FVAL, :][:, np.newaxis] + fgam * dists
        f_lb_matrix = X_n[XN_FVAL, :][:, np.newaxis] - fgam * dists
        
        if T_n.size > 0:
            f_ub_matrix += T_n[1, :][:, np.newaxis]
            f_lb_matrix -= T_n[1, :][:, np.newaxis]
            
        # Find best bounds across all samples for each candidate (column-wise)
        # min over samples (rows) for UB, max over samples (rows) for LB
        ub_vals = np.min(f_ub_matrix, axis=0)
        lb_vals = np.max(f_lb_matrix, axis=0)
        ub_indices = np.argmin(f_ub_matrix, axis=0)
        lb_indices = np.argmax(f_lb_matrix, axis=0)
        
        # Fill database
        db_cdpt_iter[CDPT_F_UB_VTX, :] = X_n[XN_FVAL, ub_indices]
        db_cdpt_iter[CDPT_F_UB_HGT, :] = fgam * dists[ub_indices, np.arange(new_cdpts)]
        db_cdpt_iter[CDPT_F_LB_VTX, :] = X_n[XN_FVAL, lb_indices]
        db_cdpt_iter[CDPT_F_LB_HGT, :] = fgam * dists[lb_indices, np.arange(new_cdpts)]
        
        db_cdpt_cn_iter[CDPTCN_UB, :] = X_n[XN_ID, ub_indices]
        db_cdpt_cn_iter[CDPTCN_LB, :] = X_n[XN_ID, lb_indices]
        
        # --- Constraint Bounds ---
        for g_i in range(g_len):
            XN_GVAL_I = XN_GVAL + g_i
            CDPT_G_I = CDPT_G_INFO + CDPT_G_ROWS * g_i
            
            g_ub_matrix = X_n[XN_GVAL_I, :][:, np.newaxis] + ggam[g_i] * dists
            g_lb_matrix = X_n[XN_GVAL_I, :][:, np.newaxis] - ggam[g_i] * dists
            
            if T_n.size > 0:
                g_ub_matrix += T_n[2 + g_i, :][:, np.newaxis]
                g_lb_matrix -= T_n[2 + g_i, :][:, np.newaxis]
                
            g_ub_vals = np.min(g_ub_matrix, axis=0)
            g_lb_vals = np.max(g_lb_matrix, axis=0)
            g_ub_indices = np.argmin(g_ub_matrix, axis=0)
            g_lb_indices = np.argmax(g_lb_matrix, axis=0)
            
            db_cdpt_iter[CDPT_G_I + CDPT_G_UB_VTX, :] = X_n[XN_GVAL_I, g_ub_indices]
            db_cdpt_iter[CDPT_G_I + CDPT_G_UB_HGT, :] = ggam[g_i] * dists[g_ub_indices, np.arange(new_cdpts)]
            db_cdpt_iter[CDPT_G_I + CDPT_G_LB_VTX, :] = X_n[XN_GVAL_I, g_lb_indices]
            db_cdpt_iter[CDPT_G_I + CDPT_G_LB_HGT, :] = ggam[g_i] * dists[g_lb_indices, np.arange(new_cdpts)]
            
            db_cdpt_cn_iter[2 + 2 * g_i + CDPTCN_UB, :] = X_n[XN_ID, g_ub_indices]
            db_cdpt_cn_iter[2 + 2 * g_i + CDPTCN_LB, :] = X_n[XN_ID, g_lb_indices]
            
        # Remoteness measure (min distance to any sample)
        db_cdpt_iter[-2, :] = np.min(dists, axis=0) / diam
    
    # Append to database
    if db_cdpt.size == 0:
        db_cdpt = db_cdpt_iter
        db_cdpt_cn = db_cdpt_cn_iter
    else:
        db_cdpt = np.hstack([db_cdpt, db_cdpt_iter])
        db_cdpt_cn = np.hstack([db_cdpt_cn, db_cdpt_cn_iter])
    
    # Calculate uncertainties
    if db_cdpt.size > 0:
        db_cdpt[CDPT_F_LAMBDA, :] = (
            (db_cdpt[CDPT_F_UB_VTX, :] + db_cdpt[CDPT_F_UB_HGT, :]) -
            (db_cdpt[CDPT_F_LB_VTX, :] - db_cdpt[CDPT_F_LB_HGT, :]) + 2 * feps
        )
        
        for g_i in range(g_len):
            CDPT_G_I = CDPT_G_INFO + CDPT_G_ROWS * g_i
            db_cdpt[CDPT_G_I + CDPT_G_LAMBDA, :] = (
                (db_cdpt[CDPT_G_I + CDPT_G_UB_VTX, :] + db_cdpt[CDPT_G_I + CDPT_G_UB_HGT, :]) -
                (db_cdpt[CDPT_G_I + CDPT_G_LB_VTX, :] - db_cdpt[CDPT_G_I + CDPT_G_LB_HGT, :]) +
                2 * geps[g_i]
            )
            db_cdpt[CDPT_G_I + CDPT_G_EST, :] = (
                delta * ((db_cdpt[CDPT_G_I + CDPT_G_UB_VTX, :] + db_cdpt[CDPT_G_I + CDPT_G_UB_HGT, :]) +
                        (db_cdpt[CDPT_G_I + CDPT_G_LB_VTX, :] - db_cdpt[CDPT_G_I + CDPT_G_LB_HGT, :])) / 2 +
                (1 - delta) * (db_cdpt[CDPT_G_I + CDPT_G_UB_VTX, :] + db_cdpt[CDPT_G_I + CDPT_G_UB_HGT, :])
            )
        
        db_cdpt[-1, :] = 0  # Reset age
    
    return db_cdpt, db_cdpt_cn


def update_db_cdpt(
    db_cdpt: np.ndarray,
    db_cdpt_cn: np.ndarray,
    X_n: np.ndarray,
    T_n: np.ndarray,
    x_n: np.ndarray,
    X_n_len_old: int,
    D: int,
    g_len: int,
    fgam: float,
    fgam_prev: float,
    ggam: np.ndarray,
    ggam_prev: np.ndarray,
    feps: float,
    geps: np.ndarray
) -> None:
    """Update existing candidate points with new samples."""
    
    if db_cdpt.size == 0:
        return
    
    # Constants
    XN_FVAL = D
    XN_GVAL = D + 1
    XN_ID = D + 1 + g_len
    
    CDPT_F_UB_VTX = D
    CDPT_F_UB_HGT = D + 1
    CDPT_F_LB_VTX = D + 2
    CDPT_F_LB_HGT = D + 3
    
    CDPT_G_INFO = D + 5
    CDPT_G_UB_VTX = 0
    CDPT_G_UB_HGT = 1
    CDPT_G_LB_VTX = 2
    CDPT_G_LB_HGT = 3
    CDPT_G_ROWS = 6
    
    CDPTCN_UB = 0
    CDPTCN_LB = 1
    
    # Scale cone heights
    if fgam_prev > 0:
        scale = fgam / fgam_prev
        db_cdpt[CDPT_F_UB_HGT, :] *= scale
        db_cdpt[CDPT_F_LB_HGT, :] *= scale
    
    for g_i in range(g_len):
        if ggam_prev[g_i] > 0:
            CDPT_G_I = CDPT_G_INFO + CDPT_G_ROWS * g_i
            scale = ggam[g_i] / ggam_prev[g_i]
            db_cdpt[CDPT_G_I + CDPT_G_UB_HGT, :] *= scale
            db_cdpt[CDPT_G_I + CDPT_G_LB_HGT, :] *= scale
    
    # Update with new samples
    if x_n.size > 0:
        if x_n.ndim == 1:
            x_n = x_n.reshape(-1, 1)
        
        X_n_len = X_n.shape[1] if X_n.size > 0 else 0
        cdpts = db_cdpt.shape[1]
        
        for j in range(x_n.shape[1]):
            if X_n_len_old + j >= X_n_len:
                continue
            
            xn_id = X_n[XN_ID, X_n_len_old + j]
            z_val = X_n[XN_FVAL, X_n_len_old + j]
            
            # Calculate new bounds
            new_hgt = fgam * np.linalg.norm(db_cdpt[:D, :] - x_n[:, j:j+1], axis=0)
            new_f_ub = z_val + feps + new_hgt
            new_f_lb = z_val - feps - new_hgt
            
            # Update where needed
            f_ub_update = ((db_cdpt[CDPT_F_UB_VTX, :] + db_cdpt[CDPT_F_UB_HGT, :] + feps) > new_f_ub)
            f_lb_update = ((db_cdpt[CDPT_F_LB_VTX, :] - db_cdpt[CDPT_F_LB_HGT, :] - feps) < new_f_lb)
            
            db_cdpt[CDPT_F_UB_VTX, f_ub_update] = z_val
            db_cdpt[CDPT_F_UB_HGT, f_ub_update] = new_hgt[f_ub_update]
            db_cdpt[CDPT_F_LB_VTX, f_lb_update] = z_val
            db_cdpt[CDPT_F_LB_HGT, f_lb_update] = new_hgt[f_lb_update]
            
            db_cdpt_cn[CDPTCN_UB, f_ub_update] = xn_id
            db_cdpt_cn[CDPTCN_LB, f_lb_update] = xn_id
            
            # Update constraints
            for g_i in range(g_len):
                CDPT_G_I = CDPT_G_INFO + CDPT_G_ROWS * g_i
                XN_GVAL_I = XN_GVAL + g_i
                c_val = X_n[XN_GVAL_I, X_n_len_old + j]
                
                new_hgt_g = ggam[g_i] * np.linalg.norm(db_cdpt[:D, :] - x_n[:, j:j+1], axis=0)
                new_g_ub = c_val + geps[g_i] + new_hgt_g
                new_g_lb = c_val - geps[g_i] - new_hgt_g
                
                g_ub_update = (new_g_ub < (db_cdpt[CDPT_G_I + CDPT_G_UB_VTX, :] + 
                              db_cdpt[CDPT_G_I + CDPT_G_UB_HGT, :] + geps[g_i]))
                g_lb_update = (new_g_lb > (db_cdpt[CDPT_G_I + CDPT_G_LB_VTX, :] - 
                              db_cdpt[CDPT_G_I + CDPT_G_LB_HGT, :] - geps[g_i]))
                
                db_cdpt[CDPT_G_I + CDPT_G_UB_VTX, g_ub_update] = c_val
                db_cdpt[CDPT_G_I + CDPT_G_UB_HGT, g_ub_update] = new_hgt_g[g_ub_update]
                db_cdpt[CDPT_G_I + CDPT_G_LB_VTX, g_lb_update] = c_val
                db_cdpt[CDPT_G_I + CDPT_G_LB_HGT, g_lb_update] = new_hgt_g[g_lb_update]
                
                db_cdpt_cn[2 + 2 * g_i + CDPTCN_UB, g_ub_update] = xn_id
                db_cdpt_cn[2 + 2 * g_i + CDPTCN_LB, g_lb_update] = xn_id
    
    # Increment age
    if db_cdpt.size > 0:
        db_cdpt[-1, :] += 1


def exploitation_selection(
    db_cdpt: np.ndarray,
    sbl_cdpt: np.ndarray,
    X_n: np.ndarray,
    tr_bnds: np.ndarray,
    opt_z: float,
    D: int,
    g_len: int,
    alpha: float,
    beta: float,
    delta: float,
    fgam: float,
    feps: float,
    has_ineq: bool = False,
    A_iq: Optional[np.ndarray] = None,
    b_iq: Optional[np.ndarray] = None,
    ggam: Optional[np.ndarray] = None,
    geps: Optional[np.ndarray] = None
) -> Tuple[Optional[np.ndarray], bool]:
    """Select point for exploitation from db_cdpt AND sbl_cdpt."""
    
    XN_FVAL = D
    CDPT_F_UB_VTX = D
    CDPT_F_UB_HGT = D + 1
    CDPT_F_LB_VTX = D + 2
    CDPT_F_LB_HGT = D + 3
    CDPT_F_LAMBDA = D + 4
    CDPT_G_INFO = D + 5
    CDPT_G_EST = 5
    CDPT_G_ROWS = 6
    
    # Sobol candidate indices
    SBL_FUB = D
    SBL_FLB = D + 1
    SBL_G_INFO = D + 2
    
    if opt_z >= np.inf:
        return None, False
    
    X_n_len = X_n.shape[1] if X_n.size > 0 else 0
    exploit_thr = opt_z - alpha * fgam
    
    cdpt_tmp = None
    sbl_tmp = None
    
    # ===== Process db_cdpt candidates =====
    if db_cdpt.size > 0:
        cdpts = db_cdpt.shape[1]
        valid = np.ones(cdpts, dtype=bool)
        
        # Filter: within bounds
        valid &= np.all((db_cdpt[:D, :] >= 0) & (db_cdpt[:D, :] <= 1), axis=0)
        
        # Filter: satisfy constraints (g_est <= 0)
        for g_i in range(g_len):
            CDPT_G_I = CDPT_G_INFO + CDPT_G_ROWS * g_i
            valid &= (db_cdpt[CDPT_G_I + CDPT_G_EST, :] <= 0)
        
        # Filter: within trust region
        valid &= np.all(db_cdpt[:D, :] >= tr_bnds[:, 0:1], axis=0)
        valid &= np.all(db_cdpt[:D, :] <= tr_bnds[:, 1:2], axis=0)
        
        # Filter: satisfy linear inequalities
        if has_ineq and A_iq is not None and b_iq is not None:
            valid &= np.all(A_iq @ db_cdpt[:D, :] <= b_iq[:, np.newaxis], axis=0)
        
        if np.sum(valid) > 0:
            # Calculate merit: -w_min + beta * lambda
            w_min = ((db_cdpt[CDPT_F_UB_VTX, :] + db_cdpt[CDPT_F_UB_HGT, :]) +
                    (db_cdpt[CDPT_F_LB_VTX, :] - db_cdpt[CDPT_F_LB_HGT, :])) / 2
            w_merit = -w_min + beta * db_cdpt[CDPT_F_LAMBDA, :]
            w_merit[~valid] = -np.inf
            
            best_idx = np.argmax(w_merit)
            cdpt_tmp = db_cdpt[:D, best_idx].copy()
            
            # Check if too close to existing samples
            if X_n.size > 0:
                min_dist = np.min(np.linalg.norm(X_n[:D, :] - cdpt_tmp[:, np.newaxis], axis=0))
                if min_dist < 1e-9:
                    cdpt_tmp = None
    
    # ===== Process sbl_cdpt (Sobol) candidates =====
    if sbl_cdpt.size > 0:
        sbl_size = sbl_cdpt.shape[1]
        sbl_valid = np.ones(sbl_size, dtype=bool)
        
        # Filter: within bounds
        sbl_valid &= np.all((sbl_cdpt[:D, :] >= 0) & (sbl_cdpt[:D, :] <= 1), axis=0)
        
        # Filter: satisfy constraints
        for g_i in range(g_len):
            SBL_G_I = SBL_G_INFO + 2 * g_i
            # Constraint estimate: delta * (ub + lb) / 2 + (1 - delta) * ub
            g_ub = sbl_cdpt[SBL_G_I, :]
            g_lb = sbl_cdpt[SBL_G_I + 1, :]
            g_est = delta * (g_ub + g_lb) / 2 + (1 - delta) * g_ub
            sbl_valid &= (g_est <= 0)
        
        # Filter: satisfy linear inequalities
        if has_ineq and A_iq is not None and b_iq is not None:
            sbl_valid &= np.all(A_iq @ sbl_cdpt[:D, :] <= b_iq[:, np.newaxis], axis=0)
        
        sbl_vld = sbl_cdpt[:, sbl_valid]
        if sbl_vld.size > 0:
            # Merit for Sobol: -(ub + lb)/2 + beta * (ub - lb)
            sbl_merit = (-(sbl_vld[SBL_FUB, :] + sbl_vld[SBL_FLB, :]) / 2 + 
                        beta * (sbl_vld[SBL_FUB, :] - sbl_vld[SBL_FLB, :]))
            best_idx = np.argmax(sbl_merit)
            sbl_tmp = sbl_vld[:D, best_idx].copy()
            
            # Check if too close to existing samples
            if X_n.size > 0:
                min_dist = np.min(np.linalg.norm(X_n[:D, :] - sbl_tmp[:, np.newaxis], axis=0))
                if min_dist < 1e-9:
                    sbl_tmp = None
    
    # ===== Choose between db_cdpt and sbl_cdpt candidates =====
    x_n_tmp = None
    if cdpt_tmp is not None and sbl_tmp is not None:
        # Compare lower bounds - choose the one with better (higher) lower bound
        if X_n.size > 0:
            cdpt_lb = np.max((X_n[XN_FVAL, :] - feps) - fgam * np.linalg.norm(X_n[:D, :] - cdpt_tmp[:, np.newaxis], axis=0))
            sbl_lb = np.max((X_n[XN_FVAL, :] - feps) - fgam * np.linalg.norm(X_n[:D, :] - sbl_tmp[:, np.newaxis], axis=0))
            x_n_tmp = cdpt_tmp if cdpt_lb < sbl_lb else sbl_tmp
        else:
            x_n_tmp = cdpt_tmp
    elif cdpt_tmp is not None:
        x_n_tmp = cdpt_tmp
    elif sbl_tmp is not None:
        x_n_tmp = sbl_tmp
    
    # ===== Final check: exploitation threshold =====
    if x_n_tmp is not None and X_n.size > 0:
        expected_lb = np.max(
            (X_n[XN_FVAL, :] - feps) - 
            fgam * np.linalg.norm(X_n[:D, :] - x_n_tmp[:, np.newaxis], axis=0)
        )
        if expected_lb < exploit_thr:
            return x_n_tmp, True
    
    return None, False


def exploration_selection(
    db_cdpt: np.ndarray,
    X_n: np.ndarray,
    D: int,
    g_len: int,
    delta: float,
    phi: float,
    fgam: float,
    ggam: np.ndarray
) -> np.ndarray:
    """Select point for exploration."""
    
    if db_cdpt.size == 0:
        return np.random.rand(D)
    
    CDPT_F_LAMBDA = D + 4
    CDPT_G_INFO = D + 5
    CDPT_G_EST = 5
    CDPT_G_LAMBDA = 4
    CDPT_G_ROWS = 6
    
    cdpts = db_cdpt.shape[1]
    w_bst = np.ones(cdpts)
    w_unc = np.zeros(cdpts)
    valid = np.ones(cdpts, dtype=bool)
    
    for g_i in range(g_len):
        CDPT_G_I = CDPT_G_INFO + CDPT_G_ROWS * g_i
        g_valid = (db_cdpt[CDPT_G_I + CDPT_G_EST, :] <= 0)
        w_bst *= (g_valid + 1)
        w_unc += db_cdpt[CDPT_G_I + CDPT_G_LAMBDA, :] / ggam[g_i]
        valid &= g_valid
    
    w_vld = db_cdpt[CDPT_F_LAMBDA, :] * valid / fgam
    remoteness = db_cdpt[-2, :]
    age = db_cdpt[-1, :]
    
    merit = ((1 - delta) * w_vld + delta * w_unc * w_bst / (2**g_len)) * remoteness + phi * age
    
    best_idx = np.argmax(merit)
    x_selected = db_cdpt[:D, best_idx].copy()
    
    # Check distance to existing samples
    if X_n.size > 0:
        min_dist = np.min(np.linalg.norm(X_n[:D, :] - x_selected[:, np.newaxis], axis=0))
        if min_dist < 1e-9:
            merit[best_idx] = -np.inf
            if np.max(merit) > -np.inf:
                best_idx = np.argmax(merit)
                x_selected = db_cdpt[:D, best_idx].copy()
            else:
                x_selected = np.random.rand(D)
    
    return x_selected
