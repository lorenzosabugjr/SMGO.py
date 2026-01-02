"""
Constants and definitions for SMGO algorithm.

This module contains all the constant definitions used throughout the SMGO
implementation, including mode flags, array indices, and default values.
"""

import numpy as np

# SMGO modes
MODE_EXPLOIT = 1
MODE_EXPLORE = 2

# Large number representing infinity
INFTY = 1e25

# Row definitions for samples set (X_n)
def get_xn_indices(D: int, g_len: int) -> dict:
    """
    Get row indices for X_n matrix.
    
    Parameters:
        D: Number of dimensions
        g_len: Number of constraints
        
    Returns:
        Dictionary with index definitions
    """
    return {
        'XN_FVAL': D,  # objective value
        'XN_GVAL': D + 1,  # constraints values (if present)
        'XN_ID': D + 1 + g_len,  # sample ID
        'XN_TSTMP': D + 2 + g_len,  # timestamp
    }


# Sobol sequence-based exploitation array indices
def get_sbl_indices(D: int) -> dict:
    """
    Get indices for Sobol candidate points.
    
    Parameters:
        D: Number of dimensions
        
    Returns:
        Dictionary with index definitions
    """
    return {
        'SBL_FUB': D,
        'SBL_FLB': D + 1,
        'SBL_G_INFO': D + 2,
        'SBL_GUB': 0,
        'SBL_GLB': 1,
    }


# Candidate points database definitions (non-contextual)
def get_cdpt_indices_noncontext(D: int) -> dict:
    """
    Get indices for candidate points database (non-contextual case).
    
    Parameters:
        D: Number of dimensions
        
    Returns:
        Dictionary with index definitions
    """
    return {
        'CDPT_F_UB_VTX': D,
        'CDPT_F_UB_HGT': D + 1,
        'CDPT_F_LB_VTX': D + 2,
        'CDPT_F_LB_HGT': D + 3,
        'CDPT_F_LAMBDA': D + 4,
        'CDPT_F_ROWS': 5,
        'CDPT_G_INFO': D + 5,
        'CDPT_G_UB_VTX': 0,
        'CDPT_G_UB_HGT': 1,
        'CDPT_G_LB_VTX': 2,
        'CDPT_G_LB_HGT': 3,
        'CDPT_G_LAMBDA': 4,
        'CDPT_G_EST': 5,
        'CDPT_G_ROWS': 6,
    }


# Candidate points database definitions (contextual)
def get_cdpt_indices_context(D: int) -> dict:
    """
    Get indices for candidate points database (contextual case).
    
    Parameters:
        D: Number of dimensions
        
    Returns:
        Dictionary with index definitions
    """
    return {
        'CDPT_F_UB': D,
        'CDPT_F_LB': D + 1,
        'CDPT_F_LAMBDA': D + 2,
        'CDPT_F_ROWS': 3,
    }


# Cone-generator array indices
def get_cdptcn_indices() -> dict:
    """
    Get indices for cone-generator arrays.
    
    Returns:
        Dictionary with index definitions
    """
    return {
        'CDPTCN_UB': 0,
        'CDPTCN_LB': 1,
    }


# Sampled points database indices
def get_samp_indices() -> dict:
    """
    Get indices for sampled points database.
    
    Returns:
        Dictionary with index definitions
    """
    return {
        'SAMP_F_UB_VTX': 0,
        'SAMP_F_UB_HGT': 1,
        'SAMP_F_LB_VTX': 2,
        'SAMP_F_LB_HGT': 3,
        'SAMP_G_INFO': 4,
        'SAMP_G_UB_VTX': 0,
        'SAMP_G_UB_HGT': 1,
        'SAMP_G_LB_VTX': 2,
        'SAMP_G_LB_HGT': 3,
    }
