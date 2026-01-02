"""
Basic tests for SMGO.py.
"""

import numpy as np
import pytest
from smgo import smgo, SMGOObject, TestFunctions
from smgo.utils import real2normd, normd2real


class TestCoordinateTransforms:
    """Test coordinate transformation functions."""
    
    def test_real2normd_scalar(self):
        """Test scalar coordinate transformation."""
        bounds = np.array([[0, 10]])
        x_real = 5.0
        x_norm = real2normd(x_real, bounds)
        assert np.isclose(x_norm, 0.5)
        
    def test_real2normd_vector(self):
        """Test vector coordinate transformation."""
        bounds = np.array([[-1, 1], [0, 10]])
        x_real = np.array([0, 5])
        x_norm = real2normd(x_real, bounds)
        expected = np.array([0.5, 0.5])
        assert np.allclose(x_norm, expected)
        
    def test_normd2real_scalar(self):
        """Test inverse scalar transformation."""
        bounds = np.array([[0, 10]])
        x_norm = 0.5
        x_real = normd2real(x_norm, bounds)
        assert np.isclose(x_real, 5.0)
        
    def test_roundtrip(self):
        """Test roundtrip transformation."""
        bounds = np.array([[-5, 5], [-10, 10]])
        x_real = np.array([2.5, -3.7])
        x_norm = real2normd(x_real, bounds)
        x_back = normd2real(x_norm, bounds)
        assert np.allclose(x_real, x_back)


class TestSMGOObject:
    """Test SMGOObject class."""
    
    def test_initialization(self):
        """Test object initialization."""
        def obj(x):
            return np.sum(x**2)
        
        bounds = np.array([[-1, 1], [-1, 1]])
        optimizer = SMGOObject(obj, bounds)
        
        assert optimizer.D == 2
        assert optimizer.g_len == 0
        assert optimizer.h_len == 0
        assert optimizer.iter == 0
        
    def test_single_iteration(self):
        """Test single iteration."""
        def obj(x):
            return np.sum(x**2)
        
        bounds = np.array([[-1, 1]])
        optimizer = SMGOObject(obj, bounds, verbose=0)
        
        # Run one iteration
        continue_opt = optimizer.iterate()
        
        assert continue_opt is True
        assert optimizer.iter == 1
        assert optimizer.X_n.shape[1] >= 1
        
    def test_with_constraints(self):
        """Test with constraint functions."""
        def obj(x):
            return x[0]**2 + x[1]**2
            
        def con(x):
            return np.array([x[0] + x[1] - 1])
        
        bounds = np.array([[-2, 2], [-2, 2]])
        optimizer = SMGOObject(obj, bounds, confun=con, verbose=0)
        
        assert optimizer.g_len == 1
        
        # Run a few iterations
        for _ in range(5):
            optimizer.iterate()
            
        result = optimizer.get_result()
        assert result.opt_c is not None
        assert len(result.opt_c) == 1


class TestSMGOFunction:
    """Test smgo function."""
    
    def test_simple_optimization(self):
        """Test simple unconstrained optimization."""
        def sphere(x):
            return np.sum(x**2)
        
        bounds = np.array([[-1, 1], [-1, 1]])
        result = smgo(sphere, bounds, maxiter=20, verbose=0)
        
        assert result.success
        assert result.n_iter == 20
        assert result.opt_z < 1.0  # Should find something better than corners
        
    def test_with_initial_samples(self):
        """Test optimization with initial samples."""
        def sphere(x):
            return np.sum(x**2)
        
        bounds = np.array([[-1, 1], [-1, 1]])
        
        # Provide initial samples
        initial = np.array([
            [0.5, 0.5, 0.5],  # x1=0.5, x2=0.5, f=0.5
            [-0.5, -0.5, 0.5],  # x1=-0.5, x2=-0.5, f=0.5
        ]).T
        
        result = smgo(sphere, bounds, startX=initial, maxiter=10, verbose=0)
        
        assert result.success
        assert result.opt_z <= 0.5  # Should be at least as good as initial


class TestTestFunctions:
    """Test the test functions module."""
    
    def test_rosenbrock(self):
        """Test Rosenbrock function."""
        x_opt = np.array([1.0, 1.0])
        f_opt = TestFunctions.rosenbrock(x_opt)
        assert np.isclose(f_opt, 0.0)
        
        x_test = np.array([0.0, 0.0])
        f_test = TestFunctions.rosenbrock(x_test)
        assert f_test > 0
        
    def test_sphere(self):
        """Test parabola (sphere) function."""
        x_opt = np.array([0.0, 0.0, 0.0])
        f_opt = TestFunctions.parabola(x_opt)
        assert np.isclose(f_opt, 0.0)
        
    def test_g06_constraints(self):
        """Test G06 constrained problem."""
        x = np.array([14.095, 0.84296])
        f, g = TestFunctions.g06(x)
        
        assert np.isclose(f, -6961.814, rtol=1e-4)
        assert np.all(g <= 1e-5)  # Should be approximately feasible
        
    def test_get_test_problem(self):
        """Test getting complete test problem."""
        problem = TestFunctions.get_test_problem('rosenbrock')
        
        assert 'objfun' in problem
        assert 'bounds' in problem
        assert problem['bounds'].shape == (2, 2)
        
    def test_noisy_function(self):
        """Test noisy function creation."""
        def clean(x):
            return 1.0
            
        noisy = TestFunctions.create_noisy_function(clean, noise_level=0.1)
        
        # Run multiple times and check variance
        values = [noisy(np.array([0])) for _ in range(100)]
        mean_val = np.mean(values)
        std_val = np.std(values)
        
        assert np.abs(mean_val - 1.0) < 0.1  # Mean should be close to 1
        assert 0.05 < std_val < 0.15  # Std should be close to noise_level


def test_imports():
    """Test that all main components can be imported."""
    from smgo import SMGOObject, smgo, TestFunctions
    from smgo.utils import real2normd, normd2real
    from smgo.constants import MODE_EXPLOIT, MODE_EXPLORE
    
    assert MODE_EXPLOIT == 1
    assert MODE_EXPLORE == 2


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
