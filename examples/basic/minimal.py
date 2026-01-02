#!/usr/bin/env python3
"""
SMGO: Minimal usage
This example runs SMGO with the minimal required arguments.
Corresponds to MATLAB example: basic_usage.mlx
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
    print("SMGO: Minimal Usage Example")
    
    # 1. Setup options
    # Objective: Styblinski-Tang (2D)
    objfun = TestFunctions.styblinski
    
    # Bounds: [-5, 5] for both dimensions
    bounds = np.array([[-5, 5], [-5, 5]])
    
    # Max budget
    maxiter = 250
    
    # 2. Run SMGO
    result = smgo(objfun, bounds, maxiter=maxiter, verbose=1)
    
    # 3. Plot results
    if result.hist_x is not None:
        # Convert normalized samples back to real coordinates for plotting
        X_real = normd2real(result.hist_x, bounds)
        
        plt.figure()
        plt.plot(X_real[0, :], X_real[1, :], '.')
        plt.grid(True)
        plt.title('Sampled points')
        plt.xlabel('x1')
        plt.ylabel('x2')
        plt.xlim([-5, 5])
        plt.ylim([-5, 5])
        output_path = os.path.join(OUTPUT_DIR, 'minimal_usage.png')
        plt.savefig(output_path)
        print(f"Plot saved to {output_path}")

if __name__ == "__main__":
    main()
