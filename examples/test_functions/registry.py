import numpy as np
from typing import Dict, Any, Callable
from .core import TestFunctions, StyblinskiTV

def get_test_problem(name: str, D: int = 2) -> Dict[str, Any]:
    """
    Get test problem definition by name.
    
    Parameters:
        name: Name of the test function
        D: Dimension (for scalable functions)
        
    Returns:
        Dictionary with keys:
            - objfun: The objective function callable
            - bounds: Default search bounds
            - optimum: Known global optimum value (if available)
            - opt_x: Known global optimum location (if available)
    """
    name = name.lower()
    
    if name == 'rosenbrock':
        return {
            'objfun': TestFunctions.rosenbrock,
            'bounds': np.array([[-5, 10]] * D),
            'optimum': 0.0,
            'opt_x': np.ones(D)
        }
    
    elif name == 'schwefel':
        return {
            'objfun': TestFunctions.schwefel,
            'bounds': np.array([[-500, 500]] * D),
            'optimum': -418.9829 * D,
            'opt_x': np.full(D, 420.9687)
        }
        
    elif name == 'styblinski':
        return {
            'objfun': TestFunctions.styblinski,
            'bounds': np.array([[-5, 5]] * D),
            'optimum': -39.16616 * D,
            'opt_x': np.full(D, -2.903534)
        }
        
    elif name == 'styblinski_tv':
        # Returns a new instance each time to reset counter
        return {
            'objfun': StyblinskiTV(),
            'bounds': np.array([[-5, 5]] * D),
            'optimum': None, # Time varying
        }
        
    elif name == 'salomon':
        return {
            'objfun': TestFunctions.salomon,
            'bounds': np.array([[-100, 100]] * D),
            'optimum': 0.0,
            'opt_x': np.zeros(D)
        }
        
    elif name == 'parabola' or name == 'parab':
        return {
            'objfun': TestFunctions.parabola,
            'bounds': np.array([[-10, 10]] * D),
            'optimum': -64.0, # Approx (noisy)
        }
        
    elif name == 'plane':
        return {
            'objfun': TestFunctions.plane,
            'bounds': np.array([[-10, 10]] * D),
        }
        
    elif name == 'deb1':
        return {
            'objfun': TestFunctions.deb1,
            'bounds': np.array([[-1, 1]] * D),
            'optimum': -1.0,
        }
        
    elif name == 'deb2':
        return {
            'objfun': TestFunctions.deb2,
            'bounds': np.array([[-1, 1]] * D),
            'optimum': -1.0,
        }
        
    # Constrained problems (fixed dimensions usually)
    elif name == 'g04':
        return {
            'objfun': TestFunctions.g04,
            'bounds': np.array([
                [78, 102],
                [33, 45],
                [27, 45],
                [27, 45],
                [27, 45]
            ]),
            'optimum': -30665.539,
        }
        
    elif name == 'g06':
        return {
            'objfun': TestFunctions.g06,
            'bounds': np.array([
                [13, 100],
                [0, 100]
            ]),
            'optimum': -6961.814,
        }
        
    elif name == 'g09':
        return {
            'objfun': TestFunctions.g09,
            'bounds': np.array([[-10, 10]] * 7),
            'optimum': 680.630, 
        }
        
    elif name == 'g24':
        return {
            'objfun': TestFunctions.g24,
            'bounds': np.array([[0, 3], [0, 4]]),
            'optimum': -5.5080,
        }
    
    # Default fallback
    raise ValueError(f"Unknown test function: {name}")
