"""
Test functions for SMGO optimization.

This module contains a collection of benchmark test functions commonly used
to evaluate global optimization algorithms. Functions are ported from the
original MATLAB implementation.
"""

import numpy as np
from typing import Callable, Tuple, Optional, Dict, Any


class TestFunctions:
    """Collection of benchmark test functions for optimization."""
    
    @staticmethod
    def rosenbrock(x: np.ndarray) -> float:
        """
        Rosenbrock function (banana function).
        
        Global minimum: f(1, 1, ..., 1) = 0
        
        Parameters:
            x: Input vector of any dimension
            
        Returns:
            Function value
        """
        x = np.atleast_1d(x)
        sum_val = 0.0
        for i in range(len(x) - 1):
            sum_val += 100 * (x[i+1] - x[i]**2)**2 + (1 - x[i])**2
        return sum_val
    
    @staticmethod
    def schwefel(x: np.ndarray) -> float:
        """
        Schwefel function.
        
        Global minimum: f(420.9687, ..., 420.9687) ≈ 0
        
        Parameters:
            x: Input vector, typically in range [-500, 500]
            
        Returns:
            Function value
        """
        x = np.atleast_1d(x)
        n = len(x)
        return 418.9829 * n - np.sum(x * np.sin(np.sqrt(np.abs(x))))
    
    @staticmethod
    def styblinski(x: np.ndarray) -> float:
        """
        Styblinski-Tang function.
        
        Global minimum: f(-2.903534, ..., -2.903534) ≈ -39.16599 * n
        
        Parameters:
            x: Input vector, typically in range [-5, 5]
            
        Returns:
            Function value
        """
        x = np.atleast_1d(x)
        return 0.5 * np.sum(x**4 - 16*x**2 + 5*x)
    
    @staticmethod
    def salomon(x: np.ndarray) -> float:
        """
        Salomon function.
        
        Global minimum: f(0, 0, ..., 0) = 0
        
        Parameters:
            x: Input vector
            
        Returns:
            Function value
        """
        x = np.atleast_1d(x)
        norm = np.linalg.norm(x)
        return 1 - np.cos(2 * np.pi * norm) + 0.1 * norm
    
    @staticmethod
    def parabola(x: np.ndarray) -> float:
        """
        Simple parabola (sphere) function.
        
        Global minimum: f(0, 0, ..., 0) = 0
        
        Parameters:
            x: Input vector
            
        Returns:
            Function value
        """
        x = np.atleast_1d(x)
        return np.sum(x**2)
    
    @staticmethod
    def plane(x: np.ndarray) -> float:
        """
        Plane function (linear).
        
        Parameters:
            x: Input vector
            
        Returns:
            Function value
        """
        x = np.atleast_1d(x)
        return np.sum(x)
    
    @staticmethod
    def g04(x: np.ndarray) -> Tuple[float, np.ndarray]:
        """
        G04 constrained optimization problem.
        
        Minimum: f(78, 33, 29.995, 45, 36.776) = -30665.539
        Subject to 5 inequality constraints
        
        Parameters:
            x: Input vector of dimension 5
            
        Returns:
            (objective, constraints) where constraints <= 0 are feasible
        """
        if len(x) != 5:
            raise ValueError("g04 requires exactly 5 dimensions")
            
        # Objective
        f = 5.3578547 * x[2]**2 + 0.8356891 * x[0] * x[4] + 37.293239 * x[0] - 40792.141
        
        # Constraints (g <= 0)
        g = np.zeros(6)
        g[0] = 85.334407 + 0.0056858 * x[1] * x[4] + 0.0006262 * x[0] * x[3] - 0.0022053 * x[2] * x[4] - 92
        g[1] = -85.334407 - 0.0056858 * x[1] * x[4] - 0.0006262 * x[0] * x[3] + 0.0022053 * x[2] * x[4]
        g[2] = 80.51249 + 0.0071317 * x[1] * x[4] + 0.0029955 * x[0] * x[1] + 0.0021813 * x[2]**2 - 110
        g[3] = -80.51249 - 0.0071317 * x[1] * x[4] - 0.0029955 * x[0] * x[1] - 0.0021813 * x[2]**2 + 90
        g[4] = 9.300961 + 0.0047026 * x[2] * x[4] + 0.0012547 * x[0] * x[2] + 0.0019085 * x[2] * x[3] - 25
        g[5] = -9.300961 - 0.0047026 * x[2] * x[4] - 0.0012547 * x[0] * x[2] - 0.0019085 * x[2] * x[3] + 20
        
        return f, g
    
    @staticmethod
    def g06(x: np.ndarray) -> Tuple[float, np.ndarray]:
        """
        G06 constrained optimization problem.
        
        Minimum: f(14.095, 0.84296) = -6961.814
        Subject to 2 inequality constraints
        
        Parameters:
            x: Input vector of dimension 2
            
        Returns:
            (objective, constraints) where constraints <= 0 are feasible
        """
        if len(x) != 2:
            raise ValueError("g06 requires exactly 2 dimensions")
            
        # Objective
        f = (x[0] - 10)**3 + (x[1] - 20)**3
        
        # Constraints (g <= 0)
        g = np.zeros(2)
        g[0] = -(x[0] - 5)**2 - (x[1] - 5)**2 + 100
        g[1] = (x[0] - 6)**2 + (x[1] - 5)**2 - 82.81
        
        return f, g
    
    @staticmethod
    def create_noisy_function(func: Callable, noise_level: float = 0.1) -> Callable:
        """
        Create a noisy version of a function.
        
        Parameters:
            func: Original function
            noise_level: Standard deviation of Gaussian noise
            
        Returns:
            Noisy function
        """
        def noisy_func(x):
            return func(x) + np.random.normal(0, noise_level)
        return noisy_func
    
    @staticmethod
    def create_time_varying_function(func: Callable, 
                                    variation_func: Optional[Callable] = None) -> Callable:
        """
        Create a time-varying version of a function.
        
        Parameters:
            func: Original function
            variation_func: Function that takes time and returns a modifier
            
        Returns:
            Time-varying function
        """
        if variation_func is None:
            # Default sinusoidal variation
            variation_func = lambda t: 1.0 + 0.2 * np.sin(0.1 * t)
            
        counter = [0]  # Use list to make it mutable in closure
        
        def time_varying_func(x):
            counter[0] += 1
            modifier = variation_func(counter[0])
            return func(x) * modifier
            
        return time_varying_func
    
    @staticmethod
    def get_standard_bounds(func_name: str) -> np.ndarray:
        """
        Get standard search bounds for a test function.
        
        Parameters:
            func_name: Name of the test function
            
        Returns:
            Bounds array of shape (D, 2)
        """
        bounds_dict = {
            'rosenbrock': [[-2, 2], [-2, 2]],
            'schwefel': [[-500, 500], [-500, 500]],
            'styblinski': [[-5, 5], [-5, 5]],
            'salomon': [[-100, 100], [-100, 100]],
            'parabola': [[-5, 5], [-5, 5]],
            'plane': [[-5, 5], [-5, 5]],
            'g04': [[78, 102], [33, 45], [27, 45], [27, 45], [27, 45]],
            'g06': [[13, 100], [0, 100]],
        }
        
        if func_name not in bounds_dict:
            # Default bounds
            return np.array([[-10, 10], [-10, 10]])
            
        return np.array(bounds_dict[func_name])
    
    @classmethod
    def get_test_problem(cls, name: str) -> Dict[str, Any]:
        """
        Get a complete test problem specification.
        
        Parameters:
            name: Name of the test problem
            
        Returns:
            Dictionary with 'objfun', 'bounds', and optionally 'confun'
        """
        # Map of function names to methods
        func_map = {
            'rosenbrock': cls.rosenbrock,
            'schwefel': cls.schwefel,
            'styblinski': cls.styblinski,
            'salomon': cls.salomon,
            'parabola': cls.parabola,
            'plane': cls.plane,
        }
        
        # Constrained problems
        constrained_map = {
            'g04': cls.g04,
            'g06': cls.g06,
        }
        
        if name in func_map:
            return {
                'objfun': func_map[name],
                'bounds': cls.get_standard_bounds(name),
                'confun': None
            }
        elif name in constrained_map:
            # Create separate objective and constraint functions
            combined_func = constrained_map[name]
            
            def obj_func(x):
                f, _ = combined_func(x)
                return f
                
            def con_func(x):
                _, g = combined_func(x)
                return g
                
            return {
                'objfun': obj_func,
                'bounds': cls.get_standard_bounds(name),
                'confun': con_func
            }
        else:
            raise ValueError(f"Unknown test problem: {name}")


# Convenience function for quick testing
def run_test_optimization(problem_name: str, maxiter: int = 100, verbose: int = 1):
    """
    Run SMGO on a test problem.
    
    Parameters:
        problem_name: Name of the test problem
        maxiter: Maximum iterations
        verbose: Verbosity level
        
    Returns:
        SMGOResult object
    """
    from .core import smgo
    
    problem = TestFunctions.get_test_problem(problem_name)
    result = smgo(
        objfun=problem['objfun'],
        bounds=problem['bounds'],
        confun=problem['confun'],
        maxiter=maxiter,
        verbose=verbose
    )
    
    print(f"\nOptimization Results for {problem_name}:")
    print(f"  Best value: {result.opt_z:.6f}")
    print(f"  Best point: {result.opt_x}")
    if result.opt_c is not None:
        print(f"  Constraints: {result.opt_c}")
    print(f"  Iterations: {result.n_iter}")
    
    return result
