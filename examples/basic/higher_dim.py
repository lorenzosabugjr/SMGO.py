#!/usr/bin/env python3
"""
SMGO: Higher-dimensional test case
This example runs SMGO with the minimal required arguments, but with 
dimensionality D=7 using Deb's function #1.

Corresponds to MATLAB example: basic4.mlx
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from smgo import smgo
from examples.test_functions import TestFunctions
from smgo.utils import normd2real

# Output directory for plots
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), '..', 'output')
os.makedirs(OUTPUT_DIR, exist_ok=True)

def main():
    print("SMGO: Higher-Dimensional Test Case (D=7)")
    
    # 1. Setup options
    # Objective: Deb's function #1 (7D)
    # This function has many local minima, with global minimum at f(x*) = -1
    objfun = TestFunctions.deb1
    
    # Bounds: [-1, 1] for all 7 dimensions
    bounds = np.array([[-1, 1]] * 7)
    
    # Max budget
    maxiter = 250
    
    # 2. Run SMGO
    result = smgo(objfun, bounds, maxiter=maxiter, verbose=1)
    
    # 3. Plot results
    # We only show the first two dimensions here
    if result.hist_x is not None:
        X_real = normd2real(result.hist_x, bounds)
        
        plt.figure()
        plt.plot(X_real[0, :], X_real[1, :], '.')
        plt.grid(True)
        plt.title('Sampled points (only first 2 dimensions)')
        plt.xlabel('x1')
        plt.ylabel('x2')
        plt.xlim([-1, 1])
        plt.ylim([-1, 1])
        
        output_path = os.path.join(OUTPUT_DIR, 'higher_dim.png')
        plt.savefig(output_path)
        print(f"Plot saved to {output_path}")
        
        # Print info about best solution
        print(f"\nBest objective value: {result.opt_z:.6f}")
        print(f"Best point (first 3 dims): {result.opt_x[:3]}")
        print(f"(Optimal value for Deb1 is -1.0)")

if __name__ == "__main__":
    main()
