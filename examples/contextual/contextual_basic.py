#!/usr/bin/env python3
"""
SMGO: Contextual Optimization Example

This example demonstrates contextual optimization where the objective
function depends on external "context" variables that are observable
but not controllable.

In this setup:
- x[0] is the controllable decision variable (we optimize this)
- The context is an external variable we can measure but not control

The optimizer builds a model that accounts for varying context,
allowing it to find optimal decisions for any given context.

Use cases:
- Manufacturing optimization under varying ambient conditions
- Robot control with changing environmental factors
- Process optimization with varying input material properties

Corresponds to MATLAB example: contextual/contextual1.m
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from smgo import smgo, SMGOObject
from smgo.utils import normd2real
from examples.test_functions import TestFunctions

# Output directory for plots
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), '..', 'output')
os.makedirs(OUTPUT_DIR, exist_ok=True)


class ContextGenerator:
    """
    Generates context values that simulate external conditions.
    Three modes:
    - 'random': Jump randomly in context space
    - 'moving': Slowly drift with small random steps
    - 'constant': Fixed context value
    """
    
    def __init__(self, mode='random', seed=42):
        self.mode = mode
        self.rng = np.random.default_rng(seed)
        self.prev_context = None
    
    def get_context(self, D=1):
        """Get the current context value."""
        if self.mode == 'constant':
            return 0.5 * np.ones(D)
        
        elif self.mode == 'random':
            return self.rng.uniform(0, 1, D)
        
        elif self.mode == 'moving':
            if self.prev_context is None:
                self.prev_context = self.rng.uniform(0, 1, D)
            else:
                # Small random step
                step = 0.1 * (self.rng.uniform(0, 1, D) - 0.5)
                self.prev_context = np.clip(self.prev_context + step, 0, 1)
            return self.prev_context.copy()
        
        else:
            raise ValueError(f"Unknown mode: {self.mode}")


def main():
    print("SMGO: Contextual Optimization Example")
    print("=" * 50)
    
    # Problem setup
    # We have 2D input: 1 controllable variable + 1 context variable
    # But the context is provided externally via cxtfun
    bounds = np.array([[-5, 5], [-5, 5]])  # Full bounds for both dims
    
    # Create context generator (simulating external measurements)
    context_gen = ContextGenerator(mode='random', seed=42)
    
    # Context function that SMGO will call to get current context
    # Returns context in REAL coordinates (will be normalized internally)
    def get_current_context():
        # Get normalized context [0,1] and convert to real [-5, 5]
        ctx_normd = context_gen.get_context(D=1)
        ctx_real = normd2real(ctx_normd.reshape(-1, 1), bounds[1:2, :]).flatten()
        return ctx_real
    
    # Objective: Styblinski-Tang function
    # x[0] is decision variable, x[1] is context
    objfun = TestFunctions.styblinski
    
    maxiter = 500
    
    print(f"Bounds: {bounds}")
    print(f"Objective: Styblinski-Tang (2D)")
    print(f"Decision variable: x[0] in [-5, 5]")
    print(f"Context variable: x[1] in [-5, 5] (randomly changing)")
    print(f"Max iterations: {maxiter}")
    print("-" * 50)
    
    # Run SMGO with contextual optimization
    result = smgo(
        objfun=objfun,
        bounds=bounds,
        cxtfun=get_current_context,  # Context measurement function
        cxtrad=0.5,                   # Context radius for local modeling
        maxiter=maxiter,
        alpha=0.005,
        beta=0.1,
        filtercdpt=True,
        verbose=1
    )
    
    print("-" * 50)
    print(f"\nOptimization complete!")
    print(f"Total samples: {result.n_iter}")
    print(f"Best value found: {result.opt_z:.6f}")
    print(f"Best point: {result.opt_x}")
    
    # Plot results
    if result.hist_x is not None:
        X_real = normd2real(result.hist_x, bounds)
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # Plot 1: Sampled points in decision-context space
        scatter = axes[0].scatter(X_real[0, :], X_real[1, :], 
                                   c=np.arange(X_real.shape[1]), 
                                   cmap='viridis', alpha=0.7, s=20)
        axes[0].scatter(result.opt_x[0], result.opt_x[1], 
                        c='red', marker='*', s=200, label='Best found')
        axes[0].set_xlabel('Decision variable (x1)')
        axes[0].set_ylabel('Context variable (x2)')
        axes[0].set_title('Sampled Points')
        axes[0].set_xlim([-5, 5])
        axes[0].set_ylim([-5, 5])
        axes[0].legend()
        axes[0].grid(True)
        plt.colorbar(scatter, ax=axes[0], label='Sample order')
        
        # Plot 2: Objective values over time
        axes[1].plot(result.hist_z, 'b.', alpha=0.5, markersize=3)
        axes[1].plot(result.hist_opt_z, 'r-', linewidth=1.5, label='Best so far')
        axes[1].set_xlabel('Iteration')
        axes[1].set_ylabel('Objective value')
        axes[1].set_title('Objective History')
        axes[1].legend()
        axes[1].grid(True)
        
        # Plot 3: Context values over time
        axes[2].plot(X_real[1, :], 'g-', alpha=0.7, linewidth=1)
        axes[2].set_xlabel('Iteration')
        axes[2].set_ylabel('Context value')
        axes[2].set_title('Context Trajectory')
        axes[2].set_ylim([-5, 5])
        axes[2].grid(True)
        
        plt.tight_layout()
        output_path = os.path.join(OUTPUT_DIR, 'contextual_basic.png')
        plt.savefig(output_path, dpi=150)
        print(f"Plot saved to {output_path}")


if __name__ == "__main__":
    main()
