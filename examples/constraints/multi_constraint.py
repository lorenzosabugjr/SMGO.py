#!/usr/bin/env python3
"""
SMGO: Multiple constraints
This example uses multiple black-box inequality constraints.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from smgo import smgo
from examples.test_functions import TestFunctions
from smgo.utils import normd2real

# Output directory for plots
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), '..', 'output')
os.makedirs(OUTPUT_DIR, exist_ok=True)

def main():
    print("SMGO: Multiple Constraints Example")
    
    objfun = TestFunctions.styblinski
    bounds = np.array([[-5, 5], [-5, 5]])
    maxiter = 250
    
    # Constraints: Plane and Parabola
    confun = [TestFunctions.plane, TestFunctions.parabola]
    
    result = smgo(objfun, bounds, maxiter=maxiter, confun=confun, verbose=1)
    
    X_real = normd2real(result.hist_x, bounds)
    
    # 2D Plot
    plt.figure()
    plt.plot(X_real[0, :], X_real[1, :], '.')
    plt.grid(True)
    plt.title('Sampled points')
    plt.savefig(os.path.join(OUTPUT_DIR, 'constraint_multi_2d.png'))
    print("Saved constraint_multi_2d.png")
    
    # 3D Plots
    # Objective
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    ax.plot3D(X_real[0, :], X_real[1, :], result.hist_z, '.')
    ax.set_title('Objective')
    plt.savefig(os.path.join(OUTPUT_DIR, 'constraint_multi_obj.png'))
    
    # Constraint 1
    if result.hist_c is not None:
        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')
        ax.plot3D(X_real[0, :], X_real[1, :], result.hist_c[0, :], '.')
        ax.set_title('Constraint 1 (Plane)')
        plt.savefig(os.path.join(OUTPUT_DIR, 'constraint_multi_c1.png'))
        
        # Constraint 2
        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')
        ax.plot3D(X_real[0, :], X_real[1, :], result.hist_c[1, :], '.')
        ax.set_title('Constraint 2 (Parabola)')
        plt.savefig(os.path.join(OUTPUT_DIR, 'constraint_multi_c2.png'))

if __name__ == "__main__":
    main()
