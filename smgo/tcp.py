import socket
import time
import numpy as np
from typing import Optional, Union, Tuple

class TcpObjectiveServer:
    """
    TCP-based objective function adapter for SMGO.
    Acts as a server that waits for a client to connect, then sends
    sample points (x) and receives objective values (f, and optionally g).
    """
    
    def __init__(self, host: str = 'localhost', port: int = 51001, timeout: float = 30.0):
        self.host = host
        self.port = port
        self.timeout = timeout
        self.server_sock = None
        self.client_sock = None
        self.addr = None
        self._connected = False
        
    def _ensure_connected(self):
        """Establish connection if not already connected."""
        if self._connected:
            return
            
        print(f"SMGO TCP Server: Listening on {self.host}:{self.port}...")
        self.server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.server_sock.bind((self.host, self.port))
        self.server_sock.listen(1)
        self.server_sock.settimeout(self.timeout)
        
        try:
            self.client_sock, self.addr = self.server_sock.accept()
            self.client_sock.settimeout(self.timeout)
            print(f"SMGO TCP Server: Connected to client {self.addr}")
            self._connected = True
        except socket.timeout:
            raise TimeoutError("Timed out waiting for TCP client connection.")
            
    def __call__(self, x: np.ndarray) -> Union[float, np.ndarray]:
        """
        Send x to client and receive objective value(s).
        
        Protocol:
        - Send: "x1 x2 ... xD\n" (space separated, newline terminated)
        - Recv: "z1 z2 ... zM" (space separated, M >= 1)
          where z1 is objective, z2... are constraints (if any)
        """
        self._ensure_connected()
        
        # Format message
        x_flat = np.asarray(x).flatten()
        msg = " ".join(f"{val:.8f}" for val in x_flat) + "\n"
        
        try:
            # Send
            self.client_sock.sendall(msg.encode('utf-8'))
            
            # Receive (buffered read until newline or sufficient data)
            # For simplicity in this example adapter, we assume small messages fitting in 4096 bytes
            # and that the client sends a single packet or we read once.
            # A robust implementation would read until \n.
            data = self.client_sock.recv(4096).decode('utf-8').strip()
            
            if not data:
                raise ConnectionError("Client closed connection or sent empty data.")
                
            # Parse response
            vals = np.fromstring(data, sep=' ')
            
            if len(vals) == 0:
                raise ValueError(f"Received invalid data from client: {data}")
                
            if len(vals) == 1:
                return float(vals[0])
            else:
                return vals # Return vector [f, g1, g2...]
                
        except Exception as e:
            print(f"TCP Error: {e}")
            self.close()
            raise
            
    def close(self):
        """Close connections."""
        if self.client_sock:
            try:
                self.client_sock.close()
            except:
                pass
        if self.server_sock:
            try:
                self.server_sock.close()
            except:
                pass
        self._connected = False
        self.client_sock = None
        self.server_sock = None

    def __del__(self):
        self.close()
