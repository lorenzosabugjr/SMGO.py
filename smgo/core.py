"""
Core SMGO implementation with integrated algorithms.

This is the working version with all core algorithms properly integrated.
"""

import numpy as np
from typing import Optional, Callable, Union, Tuple, List, Dict, Any
from dataclasses import dataclass
import warnings
import time

from .utils import real2normd, normd2real, calc_eps, calc_gam
from .constants import MODE_EXPLOIT, MODE_EXPLORE, get_xn_indices
from .utils import (
    update_db_cdpt,
    update_db_samp,
    update_rem_samp,
    update_regen_cdpt
)
from .algorithms import (
    update_gen_cdpt,  # Use the complete version from algorithms
    exploitation_selection,
    exploration_selection
)


@dataclass
class SMGOResult:
    """Container for SMGO optimization results."""
    opt_x: np.ndarray
    opt_z: float
    opt_c: Optional[np.ndarray] = None
    nxt_x: Optional[np.ndarray] = None
    hist_x: Optional[np.ndarray] = None
    hist_z: Optional[np.ndarray] = None
    hist_c: Optional[np.ndarray] = None
    hist_opt_x: Optional[np.ndarray] = None
    hist_opt_z: Optional[np.ndarray] = None
    hist_opt_c: Optional[np.ndarray] = None
    hist_t: Optional[np.ndarray] = None
    hist_mode: Optional[np.ndarray] = None
    hist_eps: Optional[np.ndarray] = None
    hist_gam: Optional[np.ndarray] = None
    hist_tr: Optional[np.ndarray] = None
    n_iter: int = 0
    success: bool = False


class SMGOObject:
    """
    Object-oriented interface for Set Membership Global Optimization.
    
    This is the working implementation with all core algorithms integrated.
    """
    
    def __init__(self, objfun: Callable, bounds: np.ndarray, **kwargs):
        """Initialize the SMGO optimizer."""
        
        # Store parameters
        self.objfun = objfun
        self.bounds = np.asarray(bounds, dtype=np.float64)
        self.D = self.bounds.shape[0]
        
        # Process constraint functions
        self.conlen = kwargs.get('conlen', 0)
        self.confun = kwargs.get('confun')
        if self.confun is None:
            self.confun = []
        elif callable(self.confun):
            self.confun = [self.confun]
        
        # Determine actual number of constraints
        if self.confun:
            # Test evaluate to get actual constraint count
            test_x = np.zeros(self.D)
            test_c = []
            for g_func in self.confun:
                c_val = g_func(normd2real(test_x, self.bounds))
                if isinstance(c_val, np.ndarray):
                    test_c.extend(c_val.tolist())
                else:
                    test_c.append(float(c_val))
            self.g_len = len(test_c)
        elif self.conlen > 0:
            self.g_len = self.conlen
        else:
            self.g_len = 0
        
        # Process context functions
        self.cxtfun = kwargs.get('cxtfun', [])
        if callable(self.cxtfun):
            self.cxtfun = [self.cxtfun]
        self.h_len = len(self.cxtfun)
        self.cxtrad = kwargs.get('cxtrad', 0.1) # Context radius for robustness
        
        # Iteration feedback callback
        self.iterfeedback = kwargs.get('iterfeedback')
        
        # Algorithm parameters
        self.alpha = kwargs.get('alpha', 0.005)
        self.beta = kwargs.get('beta', 0.1)
        self.delta = kwargs.get('delta', 0.2)
        self.phi = kwargs.get('phi', 1e-6)
        self.B = kwargs.get('B', 5)
        self.verbose = kwargs.get('verbose', 1)
        self.maxiter = kwargs.get('maxiter', np.inf)  # Max iterations (inf = no limit)
        
        # Candidate point filtering (cleanup old candidates)
        self.filtercdpt = kwargs.get('filtercdpt', True)
        self.filtercdpt_horiz = kwargs.get('filtercdpt_horiz', 50 * self.D)
        
        # Trust region parameters
        self.tr_size = 0.1 if kwargs.get('trustregion', True) else 5.0
        self.tr_coeff = 0.5
        self.tr_exp = 0
        self.tr_bnds = None
        
        # Time-varying parameters
        self.timev = kwargs.get('timevarying', False)
        self.T_old = kwargs.get('T_old', 100 * self.D)
        self.T_oold = kwargs.get('T_oold', 200 * self.D)
        
        # Time-varying uncertainty drift (initialized to small values)
        self.dfeps_dt = 1e-6 if self.timev else 0.0
        self.dgeps_dt = np.full(self.g_len, 1e-6) if self.timev else np.zeros(self.g_len)
        self.fgam_prev = 1e-6
        self.ggam_prev = np.full(self.g_len, 1e-6)
        
        # Linear inequalities
        ineq = kwargs.get('ineq')
        if ineq is not None:
            self.has_ineq = True
            self.A_iq = ineq['A'] @ np.diag(self.bounds[:, 1] - self.bounds[:, 0])
            self.b_iq = ineq['b'] - ineq['A'] @ self.bounds[:, 0]
        else:
            self.has_ineq = False
            self.A_iq = None
            self.b_iq = None
        
        # Noise bounds
        noise = kwargs.get('noise')
        if noise is None:
            self.eps_col = np.full(1 + self.g_len, np.nan)
        else:
            self.eps_col = np.asarray(noise)
        
        # Sobol sequence
        self.sbl_size = kwargs.get('sobolsize', 500)
        self._init_sobol()
        
        # Process starting point
        startpt = kwargs.get('startpt')
        if startpt is None:
            self.x0 = self._random_feasible_point()
        elif isinstance(startpt, str) and startpt == "random":
            self.x0 = self._random_feasible_point()
        else:
            self.x0 = real2normd(np.asarray(startpt), self.bounds)
        
        # Process initial samples
        startX = kwargs.get('startX')
        if startX is not None:
            # Make a copy to avoid modifying user's original array
            self.X0 = np.asarray(startX).copy()
            # Normalize coordinates (X0 is in REAL coordinates, need to convert to normalized)
            if self.X0.shape[0] > self.D:
                self.X0[:self.D, :] = real2normd(self.X0[:self.D, :], self.bounds)
            self.X0_len = self.X0.shape[1]
        else:
            self.X0 = None
            self.X0_len = 0
        
        # Initialize state
        self._init_state()
        
    def _init_sobol(self):
        """Initialize Sobol sequence."""
        if self.sbl_size > 0:
            try:
                from sobol_seq import i4_sobol_generate
                self.sbl_seq = i4_sobol_generate(self.D - self.h_len, self.sbl_size + 1).T
                # Remove second point (MATLAB compatibility)
                self.sbl_seq = np.delete(self.sbl_seq, 1, axis=1)
                
                # Filter points outside linear inequalities
                if self.has_ineq:
                    valid_idx = []
                    for i in range(self.sbl_seq.shape[1]):
                        if np.all(self.A_iq @ self.sbl_seq[:, i] <= self.b_iq):
                            valid_idx.append(i)
                    self.sbl_seq = self.sbl_seq[:, valid_idx]
                    self.sbl_size = self.sbl_seq.shape[1]
            except ImportError:
                # Fallback to random
                self.sbl_seq = np.random.rand(self.D - self.h_len, self.sbl_size)
        else:
            self.sbl_seq = np.array([])
    
    def _init_state(self):
        """Initialize algorithm state variables."""
        # Diameter of search space
        self.diam = np.sqrt(self.D)
        
        # Lipschitz constants and noise
        self.fgam = 1e-6
        self.ggam = np.full(self.g_len, 1e-6)
        self.fgam_prev = 1e-6
        self.ggam_prev = np.full(self.g_len, 1e-6)
        self.feps = 0.0
        self.geps = np.zeros(self.g_len)
        
        # Databases - proper structure
        self.X_n = np.empty((self.D + 2 + self.g_len, 0))
        self.T_n = np.empty((2 + self.g_len, 0))
        self.R_n = np.array([])
        self.xn_id = 1
        
        # Candidate points database
        self.db_cdpt = np.array([])
        self.db_cdpt_cn = np.array([])
        self.sbl_cdpt = np.array([])
        
        # Sample points database (for time-varying)
        self.db_samp = np.array([])
        self.db_samp_cn = np.array([])
        
        # Best solution
        self.opt_x = np.full(self.D, np.nan)
        self.opt_z = np.inf
        self.opt_c = np.full(self.g_len, np.nan)
        self.opt_z_old = np.inf
        
        # Mode tracking
        self.mode_prev = MODE_EXPLOIT
        self.exploit_thr = np.inf
        
        # Iteration counter
        self.iter = 0
        
        # Current sampling point
        self.x_n = self.x0.copy() if self.x0 is not None else None
        
        # History
        self.hist_opt_x = []
        self.hist_opt_z = []
        self.hist_opt_c = []
        self.hist_mode = []
        self.hist_eps = []
        self.hist_gam = []
        self.hist_tr = []
        self.hist_t = []
        
        # Load initial samples if provided
        if self.X0 is not None and self.X0_len > 0:
            for i in range(self.X0_len):
                sample = np.hstack([
                    self.X0[:self.D, i],
                    self.X0[self.D:, i],
                    i + 1,
                    0  # timestamp
                ])
                if self.X_n.size == 0:
                    self.X_n = sample.reshape(-1, 1)
                else:
                    self.X_n = np.hstack([self.X_n, sample.reshape(-1, 1)])
                
                # Add to T_n
                t_sample = np.hstack([i + 1, np.zeros(1 + self.g_len)])
                if self.T_n.size == 0:
                    self.T_n = t_sample.reshape(-1, 1)
                else:
                    self.T_n = np.hstack([self.T_n, t_sample.reshape(-1, 1)])
                
                self.R_n = np.append(self.R_n, 0)
            
            self.xn_id = self.X0_len + 1
            
            # Don't use x0 if we have initial samples
            if self.x_n is not None and np.array_equal(self.x_n, self.x0):
                self.x_n = None
    
    def _random_feasible_point(self) -> np.ndarray:
        """Generate a random feasible starting point."""
        max_attempts = 1000
        for _ in range(max_attempts):
            x = np.random.rand(self.D)
            if not self.has_ineq or np.all(self.A_iq @ x <= self.b_iq):
                return x
        # If no feasible point found, return center
        return np.full(self.D, 0.5)
    
    def iterate(self) -> bool:
        """
        Perform one iteration of the SMGO algorithm.
        
        Returns:
            bool: True if optimization should continue, False if converged.
        """
        self.iter += 1
        iter_start = time.time()
        
        # Time-varying: add uncertainty drift to all existing samples BEFORE adding new ones
        # This models how older samples become less reliable over time
        if self.timev and self.T_n.size > 0:
            uncertainty_drift = np.vstack([
                np.full((1, self.T_n.shape[1]), self.dfeps_dt),
                np.tile(self.dgeps_dt.reshape(-1, 1), (1, self.T_n.shape[1]))
            ])
            self.T_n[1:, :] += uncertainty_drift
        
        # Track old sample count
        X_n_len_old = self.X_n.shape[1] if self.X_n.size > 0 else 0
        
        # Step 1: Evaluate objective at current point(s)
        if self.x_n is not None:
            if self.x_n.ndim == 1:
                x_n_batch = self.x_n.reshape(-1, 1)
            else:
                x_n_batch = self.x_n
            
            # Evaluate context variables if present
            # MATLAB convention: context variables are in the LAST h_len dimensions
            # Decision variables: indices 0 to D-h_len-1
            # Context variables: indices D-h_len to D-1
            if self.h_len > 0 and self.cxtfun:
                h_vals = []
                for h_func in self.cxtfun:
                    h_vals.append(float(h_func()))
                # Normalize using context bounds (last h_len rows of bounds)
                h_vec = real2normd(np.array(h_vals), self.bounds[self.D-self.h_len:, :])
                
                # Update context in x_n (last h_len dimensions)
                x_n_batch[self.D-self.h_len:, :] = h_vec.reshape(-1, 1)
                self.h_n = h_vec
            else:
                self.h_n = None

            for j in range(x_n_batch.shape[1]):
                x_real = normd2real(x_n_batch[:, j], self.bounds)
                
                # Call objective function
                res = self.objfun(x_real)
                
                # Handle combined (f, g) return
                if isinstance(res, tuple):
                    z_n = float(res[0])
                    c_res = res[1]
                elif isinstance(res, (list, np.ndarray)) and self.conlen > 0:
                    # Assuming [f, g1, g2...]
                    res_arr = np.asarray(res).flatten()
                    z_n = float(res_arr[0])
                    c_res = res_arr[1:]
                else:
                    z_n = float(res)
                    c_res = None
                
                # Evaluate constraints if separate
                c_n = []
                if c_res is not None:
                    if isinstance(c_res, (list, np.ndarray)):
                        c_n.extend(np.asarray(c_res).flatten().tolist())
                    else:
                        c_n.append(float(c_res))
                
                # Evaluate external constraint functions
                for g_func in self.confun:
                    c_val = g_func(x_real)
                    if isinstance(c_val, np.ndarray):
                        c_n.extend(c_val.tolist())
                    else:
                        c_n.append(float(c_val))
                
                c_n = np.array(c_n) if c_n else np.array([])
                
                # Add to database
                new_sample = np.hstack([
                    x_n_batch[:, j],
                    z_n,
                    c_n,
                    self.xn_id,
                    self.iter
                ])
                
                if self.X_n.size == 0:
                    self.X_n = new_sample.reshape(-1, 1)
                else:
                    self.X_n = np.hstack([self.X_n, new_sample.reshape(-1, 1)])
                
                # Add to T_n
                new_t = np.hstack([self.xn_id, np.zeros(1 + self.g_len)])
                if self.T_n.size == 0:
                    self.T_n = new_t.reshape(-1, 1)
                else:
                    self.T_n = np.hstack([self.T_n, new_t.reshape(-1, 1)])
                
                self.R_n = np.append(self.R_n, np.nan)
                self.xn_id += 1
        
        # Step 2: Calculate noise and Lipschitz constants
        # MATLAB: For time-varying, eps/gam calculated only at iter==1
        #         For static, eps/gam recalculated every iteration
        should_calc_eps_gam = False
        if self.timev:
            # Time-varying: only calculate at iter==1
            if self.iter == 1 and (self.X0_len > 0 or self.X_n.shape[1] > 0):
                should_calc_eps_gam = True
        else:
            # Static: calculate every iteration after first sample
            if self.iter > 1 or self.X0_len > 1:
                should_calc_eps_gam = True
        
        if should_calc_eps_gam:
            self.feps, self.geps = calc_eps(
                self.X_n, self.D, self.g_len, self.diam, self.eps_col
            )
            self.fgam_prev = self.fgam
            self.ggam_prev = self.ggam.copy()
            self.fgam, self.ggam = calc_gam(
                self.X_n, self.D, self.g_len, self.feps, self.geps
            )
            
        # Time-varying: calculate degree of violation of existing bounds by new samples
        if self.timev and self.iter > 1 and X_n_len_old > 0:
            x_n_len = self.X_n.shape[1] - X_n_len_old
            self.dfeps_dt = 0.0
            
            for j in range(x_n_len):
                new_idx = X_n_len_old + j
                new_pt = self.X_n[:self.D, new_idx]
                new_fval = self.X_n[self.D, new_idx]
                
                # Distances to all old samples
                pt_dst = np.linalg.norm(
                    self.X_n[:self.D, :X_n_len_old] - new_pt.reshape(-1, 1), axis=0
                )
                
                # Existing upper bound at new sample location (using old fgam)
                f_up_bnd = np.min(self.X_n[self.D, :X_n_len_old] + self.fgam_prev * pt_dst)
                # Existing lower bound
                f_lo_bnd = np.max(self.X_n[self.D, :X_n_len_old] - self.fgam_prev * pt_dst)
                
                # Violation of upper bound
                dfeps_up = max((new_fval + self.feps) - f_up_bnd, 0)
                # Violation of lower bound
                dfeps_lo = max(f_lo_bnd - (new_fval - self.feps), 0)
                
                self.dfeps_dt = max(self.dfeps_dt, dfeps_up, dfeps_lo)
        
        # Step 3: Update best sample
        self._update_best_sample()
        
        # Step 4: Build/update SM model
        x_n_for_upd = self.x_n if self.x_n is not None else np.array([])
        if self.iter > 1:
            # Update existing candidate points
            update_db_cdpt(
                self.db_cdpt, self.db_cdpt_cn,
                self.X_n, self.T_n, x_n_for_upd,
                self.D, self.g_len,
                self.fgam, self.fgam_prev,
                self.ggam, self.ggam_prev,
                self.feps, self.geps,
                X_n_len_old, self.diam
            )
        
        # Update samples database (time-varying)
        if self.timev and self.X_n.shape[1] > 1:
            self.db_samp, self.db_samp_cn = update_db_samp(
                self.db_samp, self.db_samp_cn,
                self.X_n, self.T_n, x_n_for_upd,
                self.D, self.g_len,
                self.fgam, self.fgam_prev,
                self.ggam, self.ggam_prev,
                self.feps, self.geps
            )
            if not should_calc_eps_gam:
                self.fgam_prev = self.fgam
                self.ggam_prev = self.ggam.copy()
        
        # Generate new candidate points
        x_n_for_gen = self.x_n if self.x_n is not None else np.array([])
        self.db_cdpt, self.db_cdpt_cn = update_gen_cdpt(
            self.db_cdpt, self.db_cdpt_cn,
            self.X_n, self.T_n, x_n_for_gen,
            X_n_len_old,  # Position in X_n where new samples start
            self.sbl_seq, self.D, self.g_len, self.B,
            self.fgam, self.ggam, self.feps, self.geps,
            self.diam, self.delta,
            self.has_ineq, self.A_iq, self.b_iq,
            iter=self.iter
        )
        
        # Contextual regeneration
        if self.h_len > 0 and self.h_n is not None:
            self.db_cdpt = update_regen_cdpt(
                self.db_cdpt, self.X_n, self.T_n,
                self.h_n, self.D, self.g_len, self.h_len, self.B,
                self.fgam, self.ggam, self.delta, self.diam
            )

        # Remove old samples (time-varying)
        if self.timev:
            self.X_n, self.T_n, self.R_n, self.db_cdpt, self.db_cdpt_cn, self.db_samp, self.db_samp_cn = update_rem_samp(
                self.X_n, self.T_n, self.R_n,
                self.db_cdpt, self.db_cdpt_cn,
                self.db_samp, self.db_samp_cn,
                self.iter, self.D, self.g_len,
                self.T_old, self.T_oold,
                self.fgam, self.ggam,
                self.feps, self.geps
            )
        
        # Step 5: Update trust region
        self._update_trust_region()
        
        # Step 6: Generate Sobol candidates if in trust region
        if self.opt_z < np.inf and self.sbl_size > 0:
            self._generate_sobol_candidates()
        
        # Step 7: Exploitation
        x_exploit, mode1_ok = exploitation_selection(
            self.db_cdpt, self.sbl_cdpt, self.X_n,
            self.tr_bnds if self.tr_bnds is not None else np.array([[-1, 1]] * self.D),
            self.opt_z, self.D, self.g_len,
            self.alpha, self.beta, self.delta,
            self.fgam, self.feps,
            self.has_ineq, self.A_iq, self.b_iq
        )
        
        if mode1_ok and x_exploit is not None:
            self.x_n = x_exploit
            self.hist_mode.append(MODE_EXPLOIT)
            self.mode_prev = MODE_EXPLOIT
        else:
            # MATLAB: filtercdpt cleanup - remove old/low-merit candidates before exploration
            if self.filtercdpt and self.iter >= self.filtercdpt_horiz and self.db_cdpt.size > 0:
                self._filter_cdpt()
            
            # Step 8: Exploration
            self.x_n = exploration_selection(
                self.db_cdpt, self.X_n,
                self.D, self.g_len,
                self.delta, self.phi,
                self.fgam, self.ggam
            )
            self.hist_mode.append(MODE_EXPLORE)
            self.mode_prev = MODE_EXPLORE
        
        # Remove selected point from candidate database
        if self.db_cdpt.size > 0 and self.x_n is not None:
            # Find and remove the selected candidate
            distances = np.linalg.norm(self.db_cdpt[:self.D, :] - self.x_n[:, np.newaxis], axis=0)
            if np.min(distances) < 1e-9:
                idx_remove = np.argmin(distances)
                self.db_cdpt = np.delete(self.db_cdpt, idx_remove, axis=1)
                if self.db_cdpt_cn.size > 0:
                    self.db_cdpt_cn = np.delete(self.db_cdpt_cn, idx_remove, axis=1)
        
        # Clip x_n to bounds
        if self.x_n is not None:
            self.x_n = np.clip(self.x_n, 0.0, 1.0)
        
        # Update history
        self.hist_opt_x.append(self.opt_x.copy())
        self.hist_opt_z.append(self.opt_z)
        self.hist_opt_c.append(self.opt_c.copy() if self.g_len > 0 else None)
        self.hist_eps.append(np.hstack([self.feps, self.geps]))
        self.hist_gam.append(np.hstack([self.fgam, self.ggam]))
        self.hist_tr.append(self.tr_exp)
        self.hist_t.append(time.time() - iter_start)
        
        # Print progress
        if self.verbose > 0 and self.iter % 10 == 0:
            print(f"Iteration {self.iter}: Best z = {self.opt_z:.6f}, "
                  f"Mode = {'EXPLOIT' if self.mode_prev == MODE_EXPLOIT else 'EXPLORE'}")
        
        # Iteration feedback callback
        if self.iterfeedback:
            self.iterfeedback(self.get_result())
        
        # Continue if under max iterations
        return self.iter < self.maxiter
    
    def _update_best_sample(self):
        """Update the best feasible sample found so far."""
        if self.X_n.size == 0:
            return
        
        # Find feasible samples
        XN_FVAL = self.D
        XN_GVAL = self.D + 1
        
        if self.g_len > 0:
            feasible = np.all(
                self.X_n[XN_GVAL:XN_GVAL + self.g_len, :] <= 0,
                axis=0
            )
        else:
            feasible = np.ones(self.X_n.shape[1], dtype=bool)
        
        if np.any(feasible):
            X_feasible = self.X_n[:, feasible]
            best_idx = np.argmin(X_feasible[XN_FVAL, :])
            
            new_opt_z = X_feasible[XN_FVAL, best_idx]
            
            # MATLAB: Time-varying uses "!=" (track changes), static uses "<" (only improvements)
            should_update = False
            if self.timev:
                # Time-varying: update if value changed (optimum can move)
                should_update = (new_opt_z != self.opt_z_old)
            else:
                # Static: only update if strictly better
                should_update = (new_opt_z < self.opt_z_old)
            
            if should_update:
                self.opt_z = new_opt_z
                self.opt_x = X_feasible[:self.D, best_idx]
                if self.g_len > 0:
                    self.opt_c = X_feasible[XN_GVAL:XN_GVAL + self.g_len, best_idx]
                self.opt_z_old = self.opt_z
    
    def _filter_cdpt(self):
        """
        Filter out old/low-merit candidate points to prevent database growth.
        MATLAB: filtercdpt mechanism removes candidates unlikely to be selected.
        """
        if self.db_cdpt.size == 0:
            return
        
        CDPT_F_LAMBDA = self.D + 4
        CDPT_G_INFO = self.D + 5
        CDPT_G_EST = 5
        CDPT_G_LAMBDA = 4
        CDPT_G_ROWS = 6
        
        cdpts = self.db_cdpt.shape[1]
        w_bst = np.ones(cdpts)
        w_unc = np.zeros(cdpts)
        valid = np.ones(cdpts, dtype=bool)
        
        # Calculate merit (same as exploration_selection)
        for g_i in range(self.g_len):
            CDPT_G_I = CDPT_G_INFO + CDPT_G_ROWS * g_i
            g_valid = (self.db_cdpt[CDPT_G_I + CDPT_G_EST, :] <= 0)
            w_bst *= (g_valid + 1)
            w_unc += self.db_cdpt[CDPT_G_I + CDPT_G_LAMBDA, :] / self.ggam[g_i] if self.ggam[g_i] > 0 else 0
            valid &= g_valid
        
        w_vld = self.db_cdpt[CDPT_F_LAMBDA, :] * valid / self.fgam if self.fgam > 0 else np.zeros(cdpts)
        remoteness = self.db_cdpt[-2, :]
        age = self.db_cdpt[-1, :]
        
        mode2_mrt = ((1 - self.delta) * w_vld + self.delta * w_unc * w_bst / (2**self.g_len)) * remoteness + self.phi * age
        
        # Remove candidates with low merit (age lag >= filtercdpt_horiz)
        max_mrt = np.max(mode2_mrt)
        cdpt_clnup_idx = ((max_mrt - mode2_mrt) / self.phi >= self.filtercdpt_horiz)
        
        # Don't remove Sobol points (first sbl_size entries)
        sbl_size = self.sbl_seq.shape[1] if self.sbl_seq.size > 0 else 0
        if sbl_size > 0 and cdpts > sbl_size:
            cdpt_clnup_idx[:sbl_size] = False
        
        # Apply cleanup
        if np.any(cdpt_clnup_idx):
            keep_mask = ~cdpt_clnup_idx
            self.db_cdpt = self.db_cdpt[:, keep_mask]
            if self.db_cdpt_cn.size > 0:
                self.db_cdpt_cn = self.db_cdpt_cn[:, keep_mask]
    
    def _update_trust_region(self):
        """Update trust region bounds."""
        if self.opt_z >= np.inf:
            # No trust region if no feasible point
            self.tr_bnds = np.array([[0, 1]] * self.D)
            return
        
        # MATLAB: Trust region expansion/contraction is SKIPPED for contextual case
        # (see update_tr_exp.m line 1: "if ~h_len && iter > 1")
        if self.h_len == 0 and self.iter > 1 and self.mode_prev == MODE_EXPLOIT:
            # Check if exploitation was successful
            if hasattr(self, 'z_n_prev') and hasattr(self, 'exploit_thr'):
                if self.z_n_prev < self.exploit_thr:
                    # Success - expand trust region
                    self.tr_exp = max(0, self.tr_exp - 1)
                else:
                    # Failure - shrink trust region
                    self.tr_exp = min(10, self.tr_exp + 1)
        
        # Calculate trust region bounds
        # MATLAB: tr_bnds = ones(D, 1) * [-0.5 0.5] * tr_size * (tr_coeff ^ tr_exp) + opt_x
        # So the half-width is 0.5 * tr_size * (tr_coeff ^ tr_exp)
        tr_half_width = 0.5 * self.tr_size * (self.tr_coeff ** self.tr_exp)
        self.tr_bnds = np.zeros((self.D, 2))
        self.tr_bnds[:, 0] = self.opt_x - tr_half_width
        self.tr_bnds[:, 1] = self.opt_x + tr_half_width
        self.tr_bnds = np.clip(self.tr_bnds, 0.0, 1.0)
        
        # MATLAB: For contextual case, set context dimensions to current context value
        # (see update_tr_exp.m lines 18-20)
        # Context is in LAST h_len dimensions (Python convention)
        if self.h_len > 0 and self.h_n is not None:
            self.tr_bnds[self.D - self.h_len:, 0] = self.h_n
            self.tr_bnds[self.D - self.h_len:, 1] = self.h_n
        
        # Update exploitation threshold
        self.exploit_thr = self.opt_z - self.alpha * self.fgam
    
    def _generate_sobol_candidates(self):
        """Generate Sobol-based candidate points in trust region."""
        if self.sbl_seq.size == 0 or self.tr_bnds is None:
            self.sbl_cdpt = np.array([])
            return
        
        # Scale Sobol points to trust region
        # For contextual case: Sobol has D-h_len dims, trust region has D dims
        tr_width = self.tr_bnds[:, 1] - self.tr_bnds[:, 0]
        tr_min = self.tr_bnds[:, 0]
        
        # Initialize Sobol candidates
        sbl_size = min(self.sbl_size, self.sbl_seq.shape[1])
        sbl_dim = self.sbl_seq.shape[0]  # D - h_len for contextual case
        self.sbl_cdpt = np.zeros((self.D + 2 + 2 * self.g_len, sbl_size))
        
        for i in range(sbl_size):
            # Scale decision variables to trust region
            # Sobol sequence covers first sbl_dim dimensions (decision vars)
            self.sbl_cdpt[:sbl_dim, i] = tr_min[:sbl_dim] + self.sbl_seq[:, i] * tr_width[:sbl_dim]
            
            # Set context dimensions to current context value (last h_len dims)
            if self.h_len > 0 and self.h_n is not None:
                self.sbl_cdpt[self.D - self.h_len:self.D, i] = self.h_n
            
            # Calculate bounds
            if self.X_n.size > 0:
                pt_dst = np.linalg.norm(
                    self.X_n[:self.D, :] - self.sbl_cdpt[:self.D, i:i+1],
                    axis=0
                )
                
                # Objective bounds
                f_ub = np.min(self.X_n[self.D, :] + self.feps + self.fgam * pt_dst)
                f_lb = np.max(self.X_n[self.D, :] - self.feps - self.fgam * pt_dst)
                self.sbl_cdpt[self.D, i] = f_ub
                self.sbl_cdpt[self.D + 1, i] = f_lb
                
                # Constraint bounds
                for g_i in range(self.g_len):
                    g_ub = np.min(self.X_n[self.D + 1 + g_i, :] + self.geps[g_i] + self.ggam[g_i] * pt_dst)
                    g_lb = np.max(self.X_n[self.D + 1 + g_i, :] - self.geps[g_i] - self.ggam[g_i] * pt_dst)
                    self.sbl_cdpt[self.D + 2 + 2*g_i, i] = g_ub
                    self.sbl_cdpt[self.D + 3 + 2*g_i, i] = g_lb
    
    def get_result(self) -> SMGOResult:
        """Get the current optimization result."""
        # Extract hist_x, hist_z, hist_c from X_n
        xn_idx = get_xn_indices(self.D, self.g_len)
        XN_FVAL = xn_idx['XN_FVAL']
        XN_GVAL = xn_idx['XN_GVAL']
        
        if self.X_n.size > 0:
            hist_x = self.X_n[:self.D, :]  # All sampled coordinates (normalized)
            hist_z = self.X_n[XN_FVAL, :]  # All objective values
            hist_c = self.X_n[XN_GVAL:XN_GVAL+self.g_len, :] if self.g_len > 0 else None
        else:
            hist_x = None
            hist_z = None
            hist_c = None
        
        return SMGOResult(
            opt_x=normd2real(self.opt_x, self.bounds) if not np.any(np.isnan(self.opt_x)) else self.opt_x,
            opt_z=self.opt_z,
            opt_c=self.opt_c if self.g_len > 0 else None,
            nxt_x=normd2real(self.x_n, self.bounds) if self.x_n is not None else None,
            hist_x=hist_x,
            hist_z=hist_z,
            hist_c=hist_c,
            hist_opt_x=np.array(self.hist_opt_x) if self.hist_opt_x else None,
            hist_opt_z=np.array(self.hist_opt_z) if self.hist_opt_z else None,
            hist_opt_c=np.array(self.hist_opt_c) if self.hist_opt_c else None,
            hist_mode=np.array(self.hist_mode) if self.hist_mode else None,
            hist_eps=np.array(self.hist_eps) if self.hist_eps else None,
            hist_gam=np.array(self.hist_gam) if self.hist_gam else None,
            hist_tr=np.array(self.hist_tr) if self.hist_tr else None,
            hist_t=np.array(self.hist_t) if self.hist_t else None,
            n_iter=self.iter,
            success=self.opt_z < np.inf
        )


def smgo(objfun: Callable, bounds: np.ndarray, maxiter: int = 100, **kwargs) -> SMGOResult:
    """
    Run SMGO optimization.
    
    Parameters:
        objfun: Objective function to minimize
        bounds: Search space bounds, shape (D, 2)
        maxiter: Maximum number of iterations
        **kwargs: Additional parameters passed to SMGOObject
        
    Returns:
        SMGOResult object with optimization results
    """
    # Create optimizer
    optimizer = SMGOObject(objfun, bounds, **kwargs)
    
    if kwargs.get('verbose', 1) > 0:
        print("============")
        print("Running SMGO") 
        print("============")
    
    # Run optimization
    for i in range(maxiter):
        if not optimizer.iterate():
            break
    
    if kwargs.get('verbose', 1) > 0:
        print(f"Optimization complete after {optimizer.iter} iterations.")
        print(f"Best value: {optimizer.opt_z:.6f}")
    
    return optimizer.get_result()
