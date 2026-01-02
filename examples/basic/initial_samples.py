#!/usr/bin/env python3
"""
SMGO: Using initial samples
This example supplies SMGO with initial samples (points + evaluations) using `startX`.
This is a warm-start scenario where evaluations are already known.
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
    print("SMGO: Initial Samples (Warm-start) Example")
    
    objfun = TestFunctions.styblinski
    bounds = np.array([[-5, 5], [-5, 5]])
    maxiter = 250
    
    # Generate 50 random initial SAMPLES (X0)
    # X0 format: (D+1+S) x N0
    # Here S=0 (unconstrained), so rows are [x1, x2, f]
    rng = np.random.default_rng(1)
    N0 = 50
    D = 2
    
    # Create random points in bounds
    x_vals = -5 + 10 * rng.random((D, N0))
    
    # Evaluate them
    f_vals = np.array([objfun(x_vals[:, i]) for i in range(N0)])
    
    # Construct X0
    X0 = np.vstack([x_vals, f_vals])
    
    # Run SMGO
    result = smgo(objfun, bounds, maxiter=maxiter, startX=X0, verbose=1)
    
    # Plot
    X_real = normd2real(result.hist_x, bounds)
    
    plt.figure()
    plt.plot(X_real[0, :], X_real[1, :], '.', label='All samples')
    plt.plot(X0[0, :], X0[1, :], 'o', mfc='none', label='Initial X0')
    
    plt.grid(True)
    plt.title('Sampled points')
    plt.legend()
    output_path = os.path.join(OUTPUT_DIR, 'initial_samples.png')
    plt.savefig(output_path)
    print(f"Plot saved to {output_path}")

if __name__ == "__main__":
    main()
