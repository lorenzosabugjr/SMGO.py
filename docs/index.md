# SMGO.py: Set Membership Global Optimization

**SMGO.py** is a robust Python implementation of the Set Membership Global Optimization algorithm. It is designed for expensive black-box optimization problems where function evaluations are costly or time-consuming.

The library provides a mathematically grounded approach to global optimization using Lipschitz continuity and set membership theory to guarantee convergence and handle measurement noise effectively.

## Key Features

- **Guaranteed Convergence**: Based on Set Membership theory with rigorous bounds.
- **Noise Robustness**: Automatically estimates and handles bounded measurement noise.
- **Constraints Handling**: Non-linear constraints, linear inequalities, and combined objective+constraint functions.
- **Time-Varying Optimization**: Track moving optima with automatic sample forgetting.
- **Contextual Optimization**: Handle objectives that depend on external context variables.
- **Warm-Starting**: Initialize with historical data or continue previous runs.
- **Distributed Evaluation**: TCP client-server architecture for remote function evaluation.
- **Modern Architecture**: Clean, modular Object-Oriented design with vectorized algorithms.

## Vibe-code quickstart (contract)

If you are generating SMGO code (human or agent), keep this contract consistent:

- **Entry point**: `smgo(objfun, bounds, maxiter=100, **kwargs)`
- **Objective**: `objfun(x)` where `x` is a 1D NumPy array of length `D` in **real** coordinates, returns a scalar (or `[f, g1, ...]` when using `conlen`)
- **Bounds**: `bounds` is a NumPy array of shape `(D, 2)` with `[lower, upper]` per row (real coordinates)
- **startpt**: optional array of points to evaluate first, shape `(D,)` or `(D, N)` (real coordinates)
- **startX**: optional evaluated samples, shape `(D + 1 + g_len, N)` with rows `[x; f; g...]` (real coordinates)
- **Results**: `opt_x` and `nxt_x` are real coordinates; `hist_x` is normalized `[0, 1]` (convert with `normd2real`)

See the [User Guide](usage.md#vibe-code-interface-contract) and [API Reference](api.md#interface-contract-vibe-code) for details.

## Why SMGO?

Unlike heuristic methods (Genetic Algorithms, PSO), SMGO builds a deterministic model of the search space:

1. It maintains **Upper and Lower Bounds** for the objective function across the entire domain.
2. It identifies **valid regions** where the global optimum could potentially exist.
3. It balances **Exploration** (reducing global uncertainty) and **Exploitation** (refining bounds near promising areas).

## Project Structure

This implementation is a modernization of the original MATLAB SMGO toolbox, offering:
- 🚀 **Faster execution** via NumPy vectorization.
- 📦 **Better packaging** for Python workflows.
- 🔧 **Maintainability** through modular design.

## Academic Background

This implementation is based on the following research papers. If you use SMGO in your work, please consider citing the relevant publications:

### 1. Core Algorithm & Constraints (SMGO-Δ)
> **SMGO-Δ: Balancing caution and reward in global optimization with black-box constraints**  
> *Lorenzo Sabug, Fredy Ruiz, Lorenzo Fagiano*  
> Information Sciences, 2022  
> [DOI: 10.1016/j.ins.2022.05.017](https://doi.org/10.1016/j.ins.2022.05.017)

This paper introduces the foundational SMGO algorithm and the "Delta" variant for handling black-box constraints, which is the core of this library's `smgo` function.

### 2. Time-Varying Optimization
> **A Set Membership Approach to Black-Box Optimization for Time-Varying Problems**  
> *Lorenzo Sabug, Fredy Ruiz, Lorenzo Fagiano*  
> IFAC World Congress, 2023  
> [DOI: 10.1016/j.ifacol.2023.10.1343](https://doi.org/10.1016/j.ifacol.2023.10.1343)

Details the adaptation of SMGO for dynamic environments, introducing the concept of "sample age" and time-based uncertainty growth.

### 3. Contextual Optimization
> **Sample-Based Trust Region Dynamics in Contextual Global Optimization**  
> *Lorenzo Sabug, Lorenzo Fagiano, Fredy Ruiz*  
> IEEE Control Systems Letters (L-CSS), 2024  
> [DOI: 10.1109/LCSYS.2024.3414970](https://doi.org/10.1109/LCSYS.2024.3414970)

Describes the extension of SMGO to "contextual" problems where the optimization landscape changes based on observable context variables.

## Quick Links

| Topic | Documentation | Example |
|-------|---------------|---------|
| Interface Contract | [User Guide](usage.md#vibe-code-interface-contract) | — |
| Basic Usage | [User Guide](usage.md#quick-start) | [`minimal.py`](../examples/basic/minimal.py) |
| Constraints | [User Guide](usage.md#constrained-optimization) | [`single_constraint.py`](../examples/constraints/single_constraint.py) |
| Time-Varying | [User Guide](usage.md#time-varying-optimization) | [`tv_two_phase.py`](../examples/time_varying/tv_two_phase.py) |
| Contextual | [User Guide](usage.md#contextual-optimization) | [`contextual_basic.py`](../examples/contextual/contextual_basic.py) |
| Manual Iteration | [User Guide](usage.md#manual-iteration-control) | [`iterative_manual.py`](../examples/iterative/iterative_manual.py) |
| Warm-Starting | [User Guide](usage.md#warm-starting-with-initial-samples) | [`initial_samples.py`](../examples/basic/initial_samples.py) |
| Network/TCP | [User Guide](usage.md#distributed--network-evaluation) | [`tcp_server.py`](../examples/network/tcp_server.py) |
| Full API | [API Reference](api.md) | — |

[Get Started](installation.md){ .md-button .md-button--primary }
[View API](api.md){ .md-button }
[Browse Examples](../examples/){ .md-button }
