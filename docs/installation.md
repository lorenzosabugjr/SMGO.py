# Installation

## Standard Installation

The easiest way to install SMGO.py is via pip (once published):

```bash
pip install smgo-py
```

## Development Installation

If you want to modify the code or use the latest version from source:

1. Clone the repository:
   ```bash
   git clone https://github.com/lorenzosabugjr/smgo-py.git
   cd smgo-py
   ```

2. Install in editable mode with dependencies:
   ```bash
   pip install -e .
   ```

## Requirements

- **Python**: 3.8 or higher
- **NumPy**: >= 1.20.0 (Essential for matrix operations)
- **SciPy**: >= 1.7.0 (Used for `linprog`, `pdist`, `cdist`)
- **Matplotlib**: >= 3.4.0 (Optional, for visualization examples)
- **sobol_seq**: (Optional, highly recommended for better random sampling)

If `sobol_seq` is not present, the optimizer falls back to standard uniform random sampling, which is less efficient for covering high-dimensional spaces.

## Next Steps

- See the [User Guide](usage.md) for the quick start and interface contract.
- See the [API Reference](api.md) for the full parameter list.
