import numpy as np
from typing import Union, Tuple, Optional

class TestFunctions:
    """
    Collection of benchmark test functions for optimization.
    Includes unconstrained, constrained, and time-varying problems.
    """

    @staticmethod
    def rosenbrock(x: np.ndarray) -> float:
        """Rosenbrock function."""
        x = np.atleast_1d(x)
        return np.sum(100.0 * (x[1:] - x[:-1]**2.0)**2.0 + (1 - x[:-1])**2.0)

    @staticmethod
    def schwefel(x: np.ndarray) -> float:
        """Schwefel function."""
        x = np.atleast_1d(x)
        n = len(x)
        return -np.sum(x * np.sin(np.sqrt(np.abs(x))))

    @staticmethod
    def styblinski(x: np.ndarray) -> float:
        """Styblinski-Tang function (static, noisy)."""
        x = np.atleast_1d(x)
        # Matches MATLAB: sum(x.^4 - 16*x.^2 + 5*x)/2 + 2*(rand-0.5)
        # We'll make the noise deterministic by default for tests, or allow it
        noise = 2.0 * (np.random.rand() - 0.5)
        return np.sum(x**4 - 16*x**2 + 5*x) / 2.0 + noise

    @staticmethod
    def salomon(x: np.ndarray) -> float:
        """Salomon function."""
        x = np.atleast_1d(x)
        norm_x = np.sqrt(np.sum(x**2))
        return 1.0 - np.cos(2.0 * np.pi * norm_x) + 0.1 * norm_x

    @staticmethod
    def parabola(x: np.ndarray) -> float:
        """Parabola function (shifted sphere with noise)."""
        x = np.atleast_1d(x)
        # Matches MATLAB fn_parab.m
        return np.sum((x - np.array([-5.0, -5.0]))**2) - 64.0 + 0.25 * (np.random.rand() - 0.5)

    @staticmethod
    def plane(x: np.ndarray) -> float:
        """Plane function."""
        x = np.atleast_1d(x)
        return x[0] - x[1]

    @staticmethod
    def deb1(x: np.ndarray) -> float:
        """Deb's function #1."""
        x = np.atleast_1d(x)
        n = len(x)
        return -1.0 / n * np.sum(np.sin(5 * np.pi * x)**6)

    @staticmethod
    def deb2(x: np.ndarray) -> float:
        """Deb's function #2."""
        x = np.atleast_1d(x)
        n = len(x)
        return -1.0 / n * np.sum(np.sin(5 * np.pi * (x**0.75 - 0.05))**6)

    # Constrained G-series (returning [f, g1, g2...])

    @staticmethod
    def g04(x: np.ndarray) -> np.ndarray:
        """G04 constrained problem."""
        f = 5.3578547 * x[2]**2 + 0.8356891 * x[0] * x[4] + 37.293239 * x[0] - 40792.141
        g1 = 85.334407 + 0.0056858 * x[1] * x[4] + 0.0006262 * x[0] * x[3] - 0.0022053 * x[2] * x[4] - 92
        g2 = -85.334407 - 0.0056858 * x[1] * x[4] - 0.0006262 * x[0] * x[3] + 0.0022053 * x[2] * x[4]
        g3 = 80.51249 + 0.0071317 * x[1] * x[4] + 0.0029955 * x[0] * x[1] + 0.0021813 * x[2]**2 - 110
        g4 = -80.51249 - 0.0071317 * x[1] * x[4] - 0.0029955 * x[0] * x[1] - 0.0021813 * x[2]**2 + 90
        g5 = 9.300961 + 0.0047026 * x[2] * x[4] + 0.0012547 * x[0] * x[2] + 0.0019085 * x[2] * x[3] - 25
        g6 = -9.300961 - 0.0047026 * x[2] * x[4] - 0.0012547 * x[0] * x[2] - 0.0019085 * x[2] * x[3] + 20
        return np.array([f, g1, g2, g3, g4, g5, g6])

    @staticmethod
    def g05(x: np.ndarray) -> np.ndarray:
        """G05 constrained problem."""
        f = 3*x[0] + 1e-6*x[0]**3 + 2*x[1] + (2e-6/3)*x[1]**3
        g1 = -x[3] + x[2] - 0.55
        g2 = -x[2] + x[3] - 0.55
        g3 = 1000*np.sin(-x[2] - 0.25) + 1000*np.sin(-x[3] - 0.25) + 894.8 - x[0]
        g4 = 1000*np.sin(x[2] - 0.25) + 1000*np.sin(x[2] - x[3] - 0.25) + 894.8 - x[1]
        g5 = 1000*np.sin(x[3] - 0.25) + 1000*np.sin(x[3] - x[2] - 0.25) + 1294.8
        return np.array([f, g1, g2, g3, g4, g5])

    @staticmethod
    def g06(x: np.ndarray) -> np.ndarray:
        """G06 constrained problem."""
        f = (x[0] - 10)**3 + (x[1] - 20)**3
        g1 = -(x[0] - 5)**2 - (x[1] - 5)**2 + 100
        g2 = (x[0] - 6)**2 + (x[1] - 5)**2 - 82.81
        return np.array([f, g1, g2])

    @staticmethod
    def g08(x: np.ndarray) -> np.ndarray:
        """G08 constrained problem."""
        # Avoid div by zero
        f = -(np.sin(2*np.pi*x[0])**3 * np.sin(2*np.pi*x[1])) / (x[0]**3 * (x[0] + x[1]))
        g1 = x[0]**2 - x[1] + 1
        g2 = 1 - x[0] + (x[1] - 4)**2
        return np.array([f, g1, g2])

    @staticmethod
    def g09(x: np.ndarray) -> np.ndarray:
        """G09 constrained problem."""
        f = (x[0]-10)**2 + 5*(x[1]-12)**2 + x[2]**4 + 3*(x[3]-11)**2 + \
            10*x[4]**6 + 7*x[5]**2 + x[6]**4 - 4*x[5]*x[6] - 10*x[5] - 8*x[6]
        g1 = -127 + 2*x[0]**2 + 3*x[1]**4 + x[2] + 4*x[3]**2 + 5*x[4]
        g2 = -282 + 7*x[0] + 3*x[1] + 10*x[2]**2 + x[3] - x[4]
        g3 = -196 + 23*x[0] + x[1]**2 + 6*x[5]**2 - 8*x[6]
        g4 = 4*x[0]**2 + x[1]**2 - 3*x[0]*x[1] + 2*x[2]**2 + 5*x[5] - 11*x[6]
        return np.array([f, g1, g2, g3, g4])

    @staticmethod
    def g10(x: np.ndarray) -> np.ndarray:
        """G10 constrained problem."""
        f = x[0] + x[1] + x[2]
        g1 = -1 + 0.0025 * (x[3] + x[5])
        g2 = -1 + 0.0025 * (x[4] + x[6] - x[3])
        g3 = -1 + 0.01 * (x[7] - x[4])
        g4 = -x[0]*x[5] + 833.33252*x[3] + 100*x[0] - 83333.333
        g5 = -x[1]*x[6] + 1250*x[4] + x[1]*x[3] - 1250*x[3]
        g6 = -x[2]*x[7] + 1250000 + x[2]*x[4] - 2500*x[4]
        return np.array([f, g1, g2, g3, g4, g5, g6])

    @staticmethod
    def g12(x: np.ndarray) -> np.ndarray:
        """G12 constrained problem."""
        def s2g(val):
            r = round(val)
            if r == 10: return 9
            if r == 0: return 1
            return r
        
        f = -(100 - (x[0]-5)**2 - (x[1]-5)**2 - (x[2]-5)**2) / 100.0
        g1 = (x[0] - s2g(x[0]))**2 + (x[1] - s2g(x[1]))**2 + (x[2] - s2g(x[2]))**2 - 0.0625
        return np.array([f, g1])

    @staticmethod
    def g23(x: np.ndarray) -> np.ndarray:
        """G23 constrained problem."""
        f = -9*x[4] - 15*x[7] + 6*x[0] + 16*x[1] + 10*(x[5] + x[6])
        g1 = x[8]*x[2] + 0.02*x[5] - 0.025*x[4]
        g2 = x[8]*x[3] + 0.02*x[6] - 0.015*x[7]
        return np.array([f, g1, g2])

    @staticmethod
    def g24(x: np.ndarray) -> np.ndarray:
        """G24 constrained problem."""
        f = -x[0] - x[1]
        g1 = -2*x[0]**4 + 8*x[0]**3 - 8*x[0]**2 + x[1] - 2
        g2 = -4*x[0]**4 + 32*x[0]**3 - 88*x[0]**2 + 96*x[0] + x[1] - 36
        return np.array([f, g1, g2])

    @staticmethod
    def t1(x: np.ndarray) -> np.ndarray:
        """T1 constrained problem."""
        f = x[0] + x[1]
        g1 = 0.5 * np.sin(2 * np.pi * (x[0]**2 - 2*x[1])) + x[0] + 2*x[1] - 1.5
        g2 = -x[0]**2 - x[1]**2 + 1.5
        return np.array([f, g1, g2])

    # Utility/Other functions
    @staticmethod
    def ariafar1(x: np.ndarray) -> float:
        return x[0] + x[1]

    @staticmethod
    def ariafar2(x: np.ndarray) -> float:
        return 0.5*np.sin(2*np.pi*(x[0]**2 - 2*x[1])) + x[0] + 2*x[1] - 1.5

    @staticmethod
    def ariafar3(x: np.ndarray) -> float:
        return -x[0]**2 - x[1]**2 + 1.5

    @staticmethod
    def gardner1(x: np.ndarray) -> float:
        return np.sin(x[0]) + x[1]

    @staticmethod
    def gardner2(x: np.ndarray) -> float:
        return -np.sin(x[0])*np.sin(x[1]) - 0.95

    @staticmethod
    def parabplane(x: np.ndarray) -> float:
        x = np.atleast_1d(x)
        term1 = 4 - np.sum((x + 3.0)**2)
        term2 = np.sum((x - np.array([-5.0, -5.0]))**2) - 64
        noise = 0.5 * (np.random.rand() - 0.5)
        return max(term1, term2) + noise

    @staticmethod
    def nparabplane(x: np.ndarray) -> float:
        x = np.atleast_1d(x)
        return -max(3 - np.sum((x + 1.5)**2), np.sum(x))

    @staticmethod
    def const(x: np.ndarray) -> float:
        return 10.0 * (np.random.rand() - 0.5)


class StyblinskiTV:
    """Time-varying Styblinski-Tang function."""
    def __init__(self):
        self.ctr = 0
    
    def __call__(self, x: np.ndarray) -> float:
        self.ctr += 1
        x = np.atleast_1d(x)
        
        if len(x) == 2:
            theta = self.ctr / 25.0
            rad = np.radians(theta)
            c, s = np.cos(rad), np.sin(rad)
            R = np.array([[c, -s], [s, c]])
            x = R @ x
            
        noise = 2.0 * (np.random.rand() - 0.5)
        return np.sum(x**4 - 16*x**2 + 5*x) / 2.0 + noise
