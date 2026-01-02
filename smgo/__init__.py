"""
SMGO - Set Membership Global Optimization

A Python implementation of the Set Membership Global Optimization algorithm
for black-box optimization with bounded noise and Lipschitz continuous functions.

Main Components:
    - SMGOObject: Object-oriented interface for iterative optimization
    - smgo: Functional interface for batch optimization
    - TestFunctions: Collection of benchmark test functions

Example:
    >>> from smgo import smgo, SMGOObject
    >>> import numpy as np
    >>> 
    >>> # Define objective function
    >>> def objective(x):
    ...     return np.sum(x**2)
    >>> 
    >>> # Set bounds
    >>> bounds = np.array([[-5, 5], [-5, 5]])
    >>> 
    >>> # Run optimization
    >>> result = smgo(objective, bounds, maxiter=100)
    >>> print(f"Optimal value: {result.opt_z}")
    >>> print(f"Optimal point: {result.opt_x}")
"""

from .core import SMGOObject, smgo, SMGOResult
from .test_functions import TestFunctions
from .utils import real2normd, normd2real

__version__ = "1.0.0"
__all__ = ["SMGOObject", "smgo", "SMGOResult", "TestFunctions", "real2normd", "normd2real"]
