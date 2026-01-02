#!/usr/bin/env python3
"""
SMGO: TCP Client Example
Connects to SMGO TCP Server, receives sample points, evaluates objective, and sends back result.
"""

import sys
import socket
import numpy as np
from examples.test_functions import TestFunctions

def main():
    host = 'localhost'
    port = 51001
    
    print(f"Connecting to SMGO Server at {host}:{port}...")
    
    try:
        sock = socket.create_connection((host, port), timeout=30.0)
        sock.settimeout(30.0) # 30s timeout
        print("Connected!")
        
        while True:
            # Wait for data (x)
            # Protocol: space-separated floats, newline terminated
            try:
                data = sock.recv(4096)
                if not data:
                    print("Server closed connection.")
                    break
                    
                msg = data.decode('utf-8').strip()
                if not msg:
                    continue
                    
                print(f"Received point: {msg}")
                
                # Parse
                x = np.fromstring(msg, sep=' ')
                if len(x) == 0:
                    continue
                    
                # Evaluate
                val = TestFunctions.styblinski(x)
                
                # Send back
                # Protocol: "f\n"
                resp = f"{val:.8f}\n"
                sock.sendall(resp.encode('utf-8'))
                print(f"Sent value: {resp.strip()}")
                
            except socket.timeout:
                print("Timeout waiting for data.")
                break
                
    except ConnectionRefusedError:
        print("Could not connect. Is the server running?")
    except Exception as e:
        print(f"Error: {e}")
    finally:
        if 'sock' in locals():
            sock.close()

if __name__ == "__main__":
    main()
