#!/usr/bin/env python3
"""
SMGO: Using a black-box constraint
This example demonstrates optimization with a single black-box constraint function.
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
    print("SMGO: Black-box Constraint Example")
    
    objfun = TestFunctions.styblinski
    bounds = np.array([[-5, 5], [-5, 5]])
    maxiter = 250
    
    # Constraint: Parabola function <= 0
    confun = [TestFunctions.parabola]
    
    result = smgo(objfun, bounds, maxiter=maxiter, confun=confun, verbose=1)
    
    # Plot
    X_real = normd2real(result.hist_x, bounds)
    
    plt.figure()
    plt.plot(X_real[0, :], X_real[1, :], '.')
    plt.grid(True)
    plt.title('Sampled points (constrained)')
    plt.xlim([-5, 5])
    plt.ylim([-5, 5])
    
    # Overlay feasible region (approximate circle)
    theta = np.linspace(0, 2*np.pi, 100)
    r = np.sqrt(64) # from fn_parab definition
    cx, cy = -5, -5
    plt.plot(cx + r*np.cos(theta), cy + r*np.sin(theta), 'r--', label='Boundary')
    
    output_path = os.path.join(OUTPUT_DIR, 'constraint_single.png')
    plt.savefig(output_path)
    print(f"Plot saved to {output_path}")

if __name__ == "__main__":
    main()
