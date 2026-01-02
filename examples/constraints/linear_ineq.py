#!/usr/bin/env python3
"""
SMGO: Handling linear inequalities
Demonstrates optimization subject to Ax <= b constraints.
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
    print("SMGO: Linear Inequalities Example")
    
    objfun = TestFunctions.styblinski
    bounds = np.array([[-5, 5], [-5, 5]])
    maxiter = 250
    
    # Linear inequalities: Ax <= b
    # -x1 + 0.5*x2 <= 1
    # 0.5*x1 + x2 <= 2
    ineq = {
        'A': np.array([[-1.0, 0.5], [0.5, 1.0]]),
        'b': np.array([1.0, 2.0])
    }
    
    result = smgo(objfun, bounds, maxiter=maxiter, ineq=ineq, verbose=1)
    
    X_real = normd2real(result.hist_x, bounds)
    
    plt.figure()
    plt.plot(X_real[0, :], X_real[1, :], '.')
    plt.grid(True)
    plt.title('Sampled points (with linear inequalities)')
    plt.xlim([-5, 5])
    plt.ylim([-5, 5])
    
    # Visualize lines
    x = np.linspace(-5, 5, 100)
    # Line 1: 0.5*x2 <= 1 + x1 => x2 <= 2 + 2*x1
    y1 = 2 + 2*x
    # Line 2: x2 <= 2 - 0.5*x1
    y2 = 2 - 0.5*x
    
    plt.plot(x, y1, 'r--', label='-x1 + 0.5x2 = 1')
    plt.plot(x, y2, 'g--', label='0.5x1 + x2 = 2')
    plt.legend()
    
    output_path = os.path.join(OUTPUT_DIR, 'linear_ineq.png')
    plt.savefig(output_path)
    print(f"Plot saved to {output_path}")

if __name__ == "__main__":
    main()
