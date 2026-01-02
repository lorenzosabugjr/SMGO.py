#!/usr/bin/env python3
"""
SMGO: Constraints contained in objective evaluation
This example handles cases where the objective function returns a vector [f, g1, g2...].
Example used: G09 (7 dimensions, 4 constraints).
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
    print("SMGO: Combined Objective+Constraints (G09) Example")
    
    # G09 returns [f, g1, g2, g3, g4]
    objfun = TestFunctions.g09
    bounds = np.array([[-10, 10]] * 7)
    maxiter = 500
    
    # Specify conlen=4 to tell SMGO to split the result
    result = smgo(objfun, bounds, maxiter=maxiter, conlen=4, verbose=1)
    
    X_real = normd2real(result.hist_x, bounds)
    
    plt.figure()
    plt.plot(X_real[0, :], X_real[1, :], '.')
    plt.grid(True)
    plt.title('Sampled points (dims 1 vs 2)')
    plt.xlabel('x1')
    plt.ylabel('x2')
    output_path = os.path.join(OUTPUT_DIR, 'combined_g09.png')
    plt.savefig(output_path)
    print(f"Plot saved to {output_path}")

if __name__ == "__main__":
    main()
