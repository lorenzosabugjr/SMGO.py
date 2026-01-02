#!/usr/bin/env python3
"""
SMGO: TCP Server Example
Run SMGO as a server that delegates evaluation to a TCP client.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from smgo import smgo
from smgo.tcp import TcpObjectiveServer
from smgo.utils import normd2real

# Output directory for plots
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), '..', 'output')
os.makedirs(OUTPUT_DIR, exist_ok=True)

def main():
    print("SMGO: TCP Server Example")
    print("Please run 'python examples/network/tcp_client.py' in another terminal.")
    
    # Create TCP objective adapter
    # This will block until client connects
    objfun = TcpObjectiveServer(host='localhost', port=51001, timeout=60)
    
    bounds = np.array([[-5, 5], [-5, 5]])
    maxiter = 100
    
    try:
        # Run SMGO
        result = smgo(objfun, bounds, maxiter=maxiter, verbose=1)
        
        X_real = normd2real(result.hist_x, bounds)
        
        plt.figure()
        ax = plt.axes(projection='3d')
        ax.plot3D(X_real[0, :], X_real[1, :], result.hist_z, '.')
        plt.title('Sampled points (TCP)')
        output_path = os.path.join(OUTPUT_DIR, 'tcp_server.png')
        plt.savefig(output_path)
        print(f"Plot saved to {output_path}")
        
    except Exception as e:
        print(f"Optimization failed: {e}")
    finally:
        objfun.close()

if __name__ == "__main__":
    main()
