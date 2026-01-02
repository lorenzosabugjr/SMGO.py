#!/usr/bin/env python3
"""
SMGO: Iterative (Manual) Optimization Example

This example demonstrates manual iteration control using iterate().
Instead of calling smgo() which runs internally, we:
1. Create an SMGOObject
2. Call iterate() in a loop
3. Get the next point to evaluate via get_result().nxt_x
4. Evaluate externally and feed back via warm-starting

This pattern is useful when:
- Evaluation happens on external hardware
- You need custom stopping criteria
- You want to interleave optimization with other processes

Corresponds to MATLAB example: iterative/iterative1.m
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from smgo import SMGOObject
from smgo.utils import normd2real
from examples.test_functions import TestFunctions

# Output directory for plots
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), '..', 'output')
os.makedirs(OUTPUT_DIR, exist_ok=True)


def main():
    print("SMGO: Iterative (Manual) Optimization Example")
    print("=" * 50)
    
    # Problem setup
    bounds = np.array([[-5, 5], [-5, 5]])
    D = bounds.shape[0]
    
    # External evaluation function (simulating external hardware)
    def external_evaluate(x):
        """Simulate external evaluation - could be hardware, simulation, etc."""
        return TestFunctions.styblinski(x)
    
    # Generate initial random samples
    n_initial = 50
    print(f"Generating {n_initial} initial random samples...")
    
    X0 = np.random.uniform(-5, 5, (D, n_initial))  # Random points in real coords
    Z0 = np.array([external_evaluate(X0[:, i]) for i in range(n_initial)])
    
    # Stack into startX format: [X; Z] with shape (D+1, N)
    startX = np.vstack([X0, Z0.reshape(1, -1)])
    
    print(f"Initial best value: {np.min(Z0):.6f}")
    
    # Create optimizer with initial samples
    opt = SMGOObject(
        objfun=external_evaluate,  # Still needed for internal model building
        bounds=bounds,
        startX=startX,
        maxiter=250,
        verbose=0  # We'll do our own logging
    )
    
    # Track history for plotting
    all_x = [X0[:, i] for i in range(n_initial)]
    all_z = list(Z0)
    best_history = [np.min(Z0)]
    
    # Manual iteration loop
    print("\nStarting iterative optimization...")
    print("-" * 50)
    
    iteration = 0
    while True:
        # Run one iteration of SMGO
        should_continue = opt.iterate()
        iteration += 1
        
        # Get result including next point to evaluate
        result = opt.get_result()
        
        # The next point to evaluate is in result.nxt_x (real coordinates)
        if result.nxt_x is not None:
            # Evaluate externally
            nxt_z = external_evaluate(result.nxt_x)
            
            # Track for plotting
            all_x.append(result.nxt_x.copy())
            all_z.append(nxt_z)
            best_history.append(result.opt_z)
            
            # Log progress
            if iteration % 25 == 0:
                print(f"Iter {iteration:4d}: Evaluated at [{result.nxt_x[0]:7.4f}, {result.nxt_x[1]:7.4f}] "
                      f"-> f = {nxt_z:10.6f}, Best so far = {result.opt_z:10.6f}")
        
        if not should_continue:
            break
    
    # Final result
    final_result = opt.get_result()
    print("-" * 50)
    print(f"\nOptimization complete after {iteration} iterations")
    print(f"Best value found: {final_result.opt_z:.6f}")
    print(f"Best point: [{final_result.opt_x[0]:.4f}, {final_result.opt_x[1]:.4f}]")
    print(f"(Styblinski-Tang optimum is ~-78.33 at [-2.9035, -2.9035])")
    
    # Plot results
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Plot 1: Sampled points
    X_plot = np.array(all_x).T
    axes[0].scatter(X_plot[0, :n_initial], X_plot[1, :n_initial], 
                    c='blue', alpha=0.5, label='Initial samples', s=20)
    axes[0].scatter(X_plot[0, n_initial:], X_plot[1, n_initial:], 
                    c='red', alpha=0.7, label='Optimization samples', s=20)
    axes[0].scatter(final_result.opt_x[0], final_result.opt_x[1], 
                    c='green', marker='*', s=200, label='Best found')
    axes[0].set_xlim([-5, 5])
    axes[0].set_ylim([-5, 5])
    axes[0].set_xlabel('x1')
    axes[0].set_ylabel('x2')
    axes[0].set_title('Sampled Points')
    axes[0].legend()
    axes[0].grid(True)
    
    # Plot 2: Convergence
    axes[1].plot(best_history, 'b-', linewidth=1.5)
    axes[1].axhline(y=-78.33, color='r', linestyle='--', label='Global optimum')
    axes[1].set_xlabel('Iteration')
    axes[1].set_ylabel('Best f')
    axes[1].set_title('Convergence History')
    axes[1].legend()
    axes[1].grid(True)
    
    plt.tight_layout()
    output_path = os.path.join(OUTPUT_DIR, 'iterative_manual.png')
    plt.savefig(output_path, dpi=150)
    print(f"\nPlot saved to {output_path}")


if __name__ == "__main__":
    main()
