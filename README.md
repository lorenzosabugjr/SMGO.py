# SMGO.py: Set Membership Global Optimization

[![Python](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Tests](https://github.com/lorenzosabugjr/smgo-py/actions/workflows/tests.yml/badge.svg)](https://github.com/lorenzosabugjr/smgo-py/actions/workflows/tests.yml)

**SMGO.py** is a high-performance Python implementation of the Set Membership Global Optimization algorithm. It is designed for robust global optimization of expensive black-box functions, handling measurement noise and constraints with mathematical guarantees.

---

## 📚 Documentation

Full documentation is available in the [`docs/`](docs/) directory.

- [**Introduction & Overview**](docs/index.md)
- [**Installation Guide**](docs/installation.md)
- [**Quick Start & Usage**](docs/usage.md)
- [**Algorithm Theory**](docs/algorithm.md)
- [**API Reference**](docs/api.md)

## 🚀 Quick Start

```python
import numpy as np
from smgo import smgo

# 1. Define your objective
def objective(x):
    return np.sum(x**2)

# 2. Define bounds (2D example)
bounds = np.array([[-5, 5], [-5, 5]])

# 3. Run optimization
result = smgo(objective, bounds, maxiter=50)

print(f"Optimum found: {result.opt_z:.6f} at {result.opt_x}")
```

## ✨ Features

- **Guaranteed Convergence**: Based on Lipschitz optimization theory.
- **Noise Robustness**: Automatically handles noisy objective evaluations.
- **Constraints**: Supports linear and non-linear black-box constraints.
- **Time-Varying Optimization**: Track moving optima with forgetting mechanisms.
- **Contextual Optimization**: Handle context-dependent objectives.
- **Manual Iteration Control**: Fine-grained control via `SMGOObject.iterate()`.
- **Warm-Starting**: Initialize with historical data.
- **Vectorized Core**: Highly optimized using NumPy/SciPy for speed.

## 🏗 Project Structure

```
smgo-py/
├── docs/               # Comprehensive documentation
├── smgo/               # Source code
│   ├── core.py         # Main optimizer class (smgo, SMGOObject)
│   ├── algorithms.py   # Vectorized SMGO algorithms
│   └── utils.py        # Helper functions
├── examples/           # Usage examples
│   ├── basic/          # Basic optimization examples
│   ├── constraints/    # Constrained optimization
│   ├── time_varying/   # Time-varying optimization
│   ├── contextual/     # Contextual optimization
│   └── iterative/      # Manual iteration control
├── tests/              # Unit tests
└── mkdocs.yml          # Documentation configuration
```

## 📜 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 📧 Contact

- Lorenzo Sabug Jr. - [lorenzojr.sabug@polimi.it](mailto:lorenzojr.sabug@polimi.it), [l.sabug21@imperial.ac.uk](mailto:l.sabug21@imperial.ac.uk)
