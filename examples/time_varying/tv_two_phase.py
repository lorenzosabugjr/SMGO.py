#!/usr/bin/env python3
"""
SMGO: Time-varying functions
Demonstrates warm-starting and time-varying optimization with feedback callback.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from smgo import smgo, SMGOObject
from examples.test_functions import TestFunctions, StyblinskiTV
from smgo.utils import normd2real

# Output directory for plots
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), '..', 'output')
os.makedirs(OUTPUT_DIR, exist_ok=True)

def main():
    print("SMGO: Time-Varying Optimization Example")
    
    bounds = np.array([[-5, 5], [-5, 5]])
    
    # Phase 1: Initial model extraction (static)
    print("\n--- Phase 1: Initial Static Model ---")
    init_res = smgo(TestFunctions.styblinski, bounds, maxiter=250, verbose=1)
    
    # Prepare warm-start data
    # Convert normalized samples to real coordinates for startX
    X_real = normd2real(init_res.hist_x, bounds)
    # Stack with objective values: [x1; x2; f]
    startX = np.vstack([X_real, init_res.hist_z])
    
    # Phase 2: Time-varying run
    print("\n--- Phase 2: Time-Varying Run ---")
    
    # Initialize TV function (resets internal counter)
    tv_obj = StyblinskiTV()
    
    # Create optimizer
    opt = SMGOObject(
        objfun=tv_obj,
        bounds=bounds,
        timevarying=True,
        startX=startX,
        verbose=0,
        T_old=200,
        T_oold=400
    )
    
    # Track ALL sampled points (not just retained ones)
    all_samples_x = []
    history_z = []
    
    # Manual loop
    maxiter_tv = 3000
    for i in range(maxiter_tv):
        cont = opt.iterate()
        res = opt.get_result()
        
        # Store the point that was just sampled (nxt_x from previous iteration is now sampled)
        # We can get it from the last column of X_n which is the most recent sample
        if opt.X_n is not None and opt.X_n.size > 0:
            # Get the last sampled point (in normalized coordinates)
            last_sample = opt.X_n[:opt.D, -1]
            # Convert to real coordinates
            last_sample_real = normd2real(last_sample, bounds)
            all_samples_x.append(last_sample_real.copy())
        
        history_z.append(res.opt_z)
        
        # Print every 100 iterations
        if (i + 1) % 100 == 0:
            # res.opt_x is already in real coordinates (converted in get_result())
            n_active = opt.X_n.shape[1] if opt.X_n is not None else 0
            n_cdpt = opt.db_cdpt.shape[1] if opt.db_cdpt is not None and opt.db_cdpt.size > 0 else 0
            print(f"TV Iter {i + 1:4d}: Best f = {res.opt_z:10.6f}, Best x = [{res.opt_x[0]:7.4f}, {res.opt_x[1]:7.4f}], Samples: {n_active}, Cdpts: {n_cdpt}")
        
        if not cont:
            break
            
    # Get final result
    final_result = opt.get_result()
    
    # Plot 1: Best value tracking
    plt.figure()
    plt.plot(history_z)
    plt.title('Best Value Tracking (Time-Varying)')
    plt.xlabel('Iteration')
    plt.ylabel('Best f')
    plt.grid(True)
    output_path = os.path.join(OUTPUT_DIR, 'time_varying_tracking.png')
    plt.savefig(output_path)
    print(f"Plot saved to {output_path}")
    
    # Plot 2: ALL sampled points (collected during iteration)
    if all_samples_x:
        X_all = np.array(all_samples_x).T  # Shape: (D, N)
        
        plt.figure()
        plt.plot(X_all[0, :], X_all[1, :], '.', markersize=2)
        plt.grid(True)
        plt.title(f'All sampled points ({X_all.shape[1]} samples over {len(history_z)} iterations)')
        plt.xlabel('x1')
        plt.ylabel('x2')
        plt.xlim([-5, 5])
        plt.ylim([-5, 5])
        
        # Mark the current optimum
        if final_result.opt_x is not None:
            plt.plot(final_result.opt_x[0], final_result.opt_x[1], 'r*', markersize=15, label='Current optimum')
            plt.legend()
        
        output_path2 = os.path.join(OUTPUT_DIR, 'time_varying_samples.png')
        plt.savefig(output_path2)
        print(f"Plot saved to {output_path2}")
        print(f"Total samples collected: {len(all_samples_x)}")

if __name__ == "__main__":
    main()
