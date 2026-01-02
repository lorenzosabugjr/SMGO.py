#!/usr/bin/env python3
"""
SMGO: Using initial sampling points
This example uses SMGO with an initial set of sampling points using `startpt`.
SMGO samples these points before beginning the first iteration.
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
    print("SMGO: Initial Sampling Points Example")
    
    # Setup
    objfun = TestFunctions.styblinski
    bounds = np.array([[-5, 5], [-5, 5]])
    maxiter = 250
    
    # Generate 100 random initial points in real coordinates
    # Shape (D, N)
    rng = np.random.default_rng(42)
    startpt = -5 + 10 * rng.random((2, 100))
    
    # Run SMGO
    result = smgo(objfun, bounds, maxiter=maxiter, startpt=startpt, verbose=1)
    
    # Plot
    X_real = normd2real(result.hist_x, bounds)
    
    plt.figure()
    # Plot all samples
    plt.plot(X_real[0, :], X_real[1, :], '.', label='All samples')
    # Highlight initial points
    plt.plot(startpt[0, :], startpt[1, :], 'o', mfc='none', label='Initial points')
    
    plt.grid(True)
    plt.title('Sampled points')
    plt.xlabel('x1')
    plt.ylabel('x2')
    plt.legend()
    output_path = os.path.join(OUTPUT_DIR, 'start_points.png')
    plt.savefig(output_path)
    print(f"Plot saved to {output_path}")

if __name__ == "__main__":
    main()
