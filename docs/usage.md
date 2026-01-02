# User Guide

This guide covers practical usage of SMGO (Set Membership Global Optimization) for derivative-free black-box optimization. Each section includes code snippets you can adapt for your use case.

---

## Vibe-code interface contract

If you are generating SMGO code (human or agent), keep these rules consistent. This matches the actual behavior of `smgo()` and `SMGOObject`.

### One-line signature

```python
smgo(objfun, bounds, maxiter=100, **kwargs)
```

### Data shape cheat sheet

| Item | Shape/Type | Notes |
|------|------------|------|
| `objfun` | `Callable` | `objfun(x)` where `x` is a 1D array `(D,)` in **real** coordinates. Return a scalar, or `[f, g1, ...]` when using `conlen`. |
| `bounds` | `np.ndarray` | Shape `(D, 2)` with `[lower, upper]` per row (real coordinates). |
| `confun` | `Callable` or `list[Callable]` | Each `g(x) <= 0` is feasible. |
| `conlen` | `int` | Number of constraints when `objfun` returns `[f, g1, ...]`. |
| `ineq` | `dict` | `{'A': A, 'b': b}` for `A x <= b`. |
| `startpt` | `np.ndarray` | Shape `(D,)` or `(D, N)`, points to evaluate first (real coordinates). |
| `startX` | `np.ndarray` | Shape `(D + 1 + g_len, N)` with rows `[x; f; g...]` (real coordinates). |
| `cxtfun` | `Callable` or `list[Callable]` | Context values in real coordinates. Context dims are the **last** `h_len` rows of `bounds`. |
| `result` | `SMGOResult` | `opt_x`/`nxt_x` are real; `hist_x` is normalized `[0, 1]`. |

### Coordinate conventions (important)

- **All inputs and primary outputs are in real coordinates.**
- SMGO normalizes internally to `[0, 1]` for stability.
- `SMGOResult.hist_x` and `hist_opt_x` are normalized; convert with `normd2real(...)`.

For the complete parameter list, see the [API Reference](api.md#interface-contract-vibe-code).

---

## Installation

### Prerequisites
- Python 3.8+
- NumPy
- SciPy

For full installation options, see [Installation Guide](installation.md).

### Installing from Source

```bash
git clone https://github.com/lorenzosabugjr/smgo-py.git
cd smgo-py
pip install -e .
```

---

## Quick Start

The simplest way to use SMGO is via the `smgo()` function.

> 📁 **Example file**: [`examples/basic/minimal.py`](../examples/basic/minimal.py)

```python
import numpy as np
from smgo import smgo

# Define objective function (must accept numpy array, return scalar)
def sphere(x):
    return np.sum(x**2)

# Define bounds: shape (D, 2) where D is number of dimensions
bounds = np.array([[-5, 5], [-5, 5]])  # 2D, each dim from -5 to 5

# Run optimization
result = smgo(objfun=sphere, bounds=bounds, maxiter=100)

print(f"Best value: {result.opt_z:.6f}")
print(f"Best point: {result.opt_x}")
print(f"Iterations: {result.n_iter}")
```

---

## Coming from other BBO libraries?

SMGO uses a direct `objfun(x)` + `bounds` + `maxiter` interface. Here is a simple mapping to the most common patterns:

| Library | Typical pattern | SMGO equivalent |
|---------|------------------|-----------------|
| scikit-optimize | `gp_minimize(func, dimensions, n_calls)` | `smgo(func, bounds, maxiter=n_calls)` |
| Hyperopt | `fmin(fn, space, max_evals)` | `smgo(fn, bounds, maxiter=max_evals)` |
| Optuna | `objective(trial)` with `trial.suggest_*` | Wrap suggestions into a vector `x` and use `smgo(objfun, bounds, ...)` |
| bayesian-optimization | `BayesianOptimization(f, pbounds).maximize(n_iter)` | `smgo(f, bounds, maxiter=n_iter)` |

If you need ask/tell style control, see [Manual Iteration Control](usage.md#manual-iteration-control).

---

## Higher-Dimensional Optimization

SMGO scales to higher dimensions. The algorithm automatically adjusts internal parameters.

> 📁 **Example file**: [`examples/basic/higher_dim.py`](../examples/basic/higher_dim.py)

```python
import numpy as np
from smgo import smgo

def deb1(x):
    """Deb's function #1 - many local minima, global min at f(x*) = -1"""
    n = len(x)
    return -1.0 / n * np.sum(np.sin(5 * np.pi * x)**6)

# 7-dimensional problem
bounds = np.array([[-1, 1]] * 7)

result = smgo(objfun=deb1, bounds=bounds, maxiter=250, verbose=1)

print(f"Best value: {result.opt_z:.6f} (optimal is -1.0)")
```

---

## Constrained Optimization

SMGO supports three types of constraints:

### 1. Non-linear Constraints

Pass constraint functions via `confun`. Each function must return a value where $g(x) \le 0$ indicates feasibility.

> 📁 **Example file**: [`examples/constraints/single_constraint.py`](../examples/constraints/single_constraint.py)

```python
import numpy as np
from smgo import smgo

def objective(x):
    return x[0]**2 + x[1]**2

def constraint1(x):
    """x[0] + x[1] <= 1  →  x[0] + x[1] - 1 <= 0"""
    return x[0] + x[1] - 1

def constraint2(x):
    """x[0] >= 0.2  →  0.2 - x[0] <= 0"""
    return 0.2 - x[0]

bounds = np.array([[-5, 5], [-5, 5]])

result = smgo(
    objfun=objective,
    bounds=bounds,
    confun=[constraint1, constraint2],  # List of constraint functions
    maxiter=150
)
```

> 📁 **Example file**: [`examples/constraints/multi_constraint.py`](../examples/constraints/multi_constraint.py)

### 2. Linear Inequality Constraints

For constraints of the form $Ax \le b$, use the `ineq` parameter. This is more efficient than generic non-linear constraints.

> 📁 **Example file**: [`examples/constraints/linear_ineq.py`](../examples/constraints/linear_ineq.py)

```python
import numpy as np
from smgo import smgo

def objective(x):
    return x[0]**2 + x[1]**2

# Constraints: x[0] + x[1] <= 1  AND  x[0] - x[1] <= 0.5
A = np.array([
    [1, 1],    # x[0] + x[1]
    [1, -1]    # x[0] - x[1]
])
b = np.array([1, 0.5])

bounds = np.array([[-5, 5], [-5, 5]])

result = smgo(
    objfun=objective,
    bounds=bounds,
    ineq={'A': A, 'b': b},
    maxiter=100
)
```

### 3. Combined Objective + Constraints

When your black-box returns both objective and constraint values in one call, use `conlen` to specify how many constraint values are returned.

> 📁 **Example file**: [`examples/constraints/combined_g09.py`](../examples/constraints/combined_g09.py)

```python
import numpy as np
from smgo import smgo

def combined_function(x):
    """Returns [f, g1, g2, g3, g4] as a single vector"""
    f = (x[0] - 10)**2 + 5*(x[1] - 12)**2  # Objective
    g1 = x[0] + x[1] - 5   # Constraint 1
    g2 = x[0] - x[1] - 3   # Constraint 2
    g3 = x[2]**2 - 1       # Constraint 3
    g4 = -x[3]             # Constraint 4
    return np.array([f, g1, g2, g3, g4])

bounds = np.array([[-10, 10]] * 7)

result = smgo(
    objfun=combined_function,
    bounds=bounds,
    conlen=4,  # Tell SMGO: last 4 values are constraints
    maxiter=500
)
```

---

## Time-Varying Optimization

SMGO can track a moving optimum when the objective function changes over time. This is enabled via `timevarying=True` with a **forgetting mechanism** that removes old samples.

> 📁 **Example file**: [`examples/time_varying/tv_two_phase.py`](../examples/time_varying/tv_two_phase.py)

### Key Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `timevarying` | `False` | Enable time-varying mode |
| `T_old` | `100*D` | Age (iterations) after which samples become *candidates* for removal |
| `T_oold` | `200*D` | Age after which samples are *forcefully* removed |

### Two-Phase Approach

A common pattern is to first build an initial model with static optimization, then switch to time-varying mode:

```python
import numpy as np
from smgo import smgo, SMGOObject
from smgo.utils import normd2real

bounds = np.array([[-5, 5], [-5, 5]])

# Phase 1: Build initial model (static)
init_result = smgo(static_objective, bounds, maxiter=250, verbose=1)

# Prepare warm-start data
X_real = normd2real(init_result.hist_x, bounds)
startX = np.vstack([X_real, init_result.hist_z])

# Phase 2: Time-varying tracking
opt = SMGOObject(
    objfun=time_varying_objective,
    bounds=bounds,
    timevarying=True,
    startX=startX,
    T_old=200,
    T_oold=400,
    verbose=0
)

# Manual iteration loop for fine-grained control
for i in range(3000):
    cont = opt.iterate()
    res = opt.get_result()
    
    if (i + 1) % 100 == 0:
        print(f"Iter {i+1}: Best f = {res.opt_z:.4f}, "
              f"Best x = {res.opt_x}, "
              f"Active samples: {opt.X_n.shape[1]}")
    
    if not cont:
        break
```

---

## Contextual Optimization

When your objective depends on external context variables (e.g., ambient temperature, system load), use contextual optimization. SMGO builds local models based on nearby context values.

> 📁 **Example file**: [`examples/contextual/contextual_basic.py`](../examples/contextual/contextual_basic.py)

### Key Parameters

| Parameter | Type | Description |
|-----------|------|-------------|
| `cxtfun` | `Callable` or `list[Callable]` | Function(s) returning current context value(s) |
| `cxtrad` | `float` | Radius defining "nearby" context for local modeling |

### How It Works

In contextual optimization:
- **Decision variables**: You control these (e.g., process parameters)
- **Context variables**: External factors you can measure but not control (e.g., temperature)

The bounds array includes both decision and context dimensions. The `cxtfun` provides the current context measurement.

```python
import numpy as np
from smgo import smgo
from smgo.utils import normd2real

# Context generator (simulates external measurements)
class ContextGenerator:
    def __init__(self, seed=42):
        self.rng = np.random.default_rng(seed)
    
    def get_context(self):
        # Returns context in normalized [0, 1] space
        return self.rng.uniform(0, 1, 1)

context_gen = ContextGenerator()

# Context function returns values in REAL coordinates
def get_current_context():
    ctx_normd = context_gen.get_context()
    # Convert from [0,1] to [-5, 5]
    return ctx_normd * 10 - 5

# Objective: Styblinski-Tang (2D)
# x[0] = decision variable, x[1] = context variable
def objective(x):
    return 0.5 * (x[0]**4 - 16*x[0]**2 + 5*x[0] + 
                  x[1]**4 - 16*x[1]**2 + 5*x[1])

# Bounds for BOTH decision and context variables
bounds = np.array([[-5, 5], [-5, 5]])

result = smgo(
    objfun=objective,
    bounds=bounds,
    cxtfun=get_current_context,  # Context measurement function
    cxtrad=0.5,                   # Context radius for local modeling
    maxiter=500,
    verbose=1
)
```

---

## Warm-Starting with Initial Samples

There are two warm-start modes:

- **`startpt`**: points without objective values (SMGO evaluates them first)
- **`startX`**: evaluated samples with objective values (and optional constraints)

These are useful for:
- Continuing a previous optimization run
- Incorporating historical experimental data
- Warm-starting time-varying optimization

> 📁 **Example file**: [`examples/basic/initial_samples.py`](../examples/basic/initial_samples.py)

### `startpt`: initial points without objective values

`startpt` can be a single point with shape `(D,)` or a batch with shape `(D, N)` in **real** coordinates. SMGO will evaluate these points before proceeding with its standard sampling.

> 📁 **Example file**: [`examples/basic/start_points.py`](../examples/basic/start_points.py)

```python
import numpy as np
from smgo import smgo

def objective(x):
    return np.sum(x**2)

bounds = np.array([[-5, 5], [-5, 5]])

# 20 initial points in 2D (real coordinates)
rng = np.random.default_rng(42)
startpt = -5 + 10 * rng.random((2, 20))

result = smgo(
    objfun=objective,
    bounds=bounds,
    startpt=startpt,
    maxiter=80
)
```

### `startX`: warm-start with evaluated samples

#### Format

`startX` should be a 2D array with shape `(D + 1 + g_len, N)` where:
- First `D` rows: decision variable values (in **real** coordinates)
- Next row: objective values
- Remaining `g_len` rows: constraint values (if any)

```python
import numpy as np
from smgo import smgo

# Previous data: 10 samples in 2D
N = 10
X_data = np.random.uniform(-5, 5, (2, N))  # Decision variables
Z_data = np.sum(X_data**2, axis=0).reshape(1, -1)  # Objective values

# Stack together
startX = np.vstack([X_data, Z_data])

bounds = np.array([[-5, 5], [-5, 5]])

result = smgo(
    objfun=lambda x: np.sum(x**2),
    bounds=bounds,
    startX=startX,
    maxiter=50  # Additional iterations beyond initial samples
)
```

---

## Distributed / Network Evaluation

For expensive evaluations or when the objective runs on external hardware, SMGO provides a TCP client-server model.

> 📁 **Example files**: 
> - Server: [`examples/network/tcp_server.py`](../examples/network/tcp_server.py)
> - Client: [`examples/network/tcp_client.py`](../examples/network/tcp_client.py)

### Server (runs SMGO, sends points to evaluate)

```python
from smgo import smgo
from smgo.tcp import TcpObjectiveServer

# Create TCP adapter - blocks until client connects
objfun = TcpObjectiveServer(host='localhost', port=51001, timeout=60)

bounds = np.array([[-5, 5], [-5, 5]])

try:
    result = smgo(objfun, bounds, maxiter=100, verbose=1)
finally:
    objfun.close()
```

### Client (receives points, evaluates, sends back results)

```python
from smgo.tcp import TcpObjectiveClient

def my_expensive_evaluation(x):
    # Your actual evaluation code here
    return np.sum(x**2)

client = TcpObjectiveClient(host='localhost', port=51001)
client.serve(my_expensive_evaluation)
```

---

## Manual Iteration Control

For fine-grained control over the optimization loop, use `SMGOObject` with `iterate()`. This is useful when:
- Evaluation happens on external hardware
- You need custom stopping criteria  
- You want to interleave optimization with other processes
- You need access to internal state during optimization

Note: `iterate()` calls `objfun` internally. For true external evaluation, use the TCP adapter or wrap your external system inside `objfun`. `result.nxt_x` is mainly for introspection and logging.

> 📁 **Example file**: [`examples/iterative/iterative_manual.py`](../examples/iterative/iterative_manual.py)

```python
import numpy as np
from smgo import SMGOObject
from smgo.utils import normd2real

bounds = np.array([[-5, 5], [-5, 5]])

# External evaluation function (could be hardware, simulation, etc.)
def external_evaluate(x):
    return np.sum(x**2)

# Generate initial random samples
n_initial = 50
X0 = np.random.uniform(-5, 5, (2, n_initial))
Z0 = np.array([external_evaluate(X0[:, i]) for i in range(n_initial)])
startX = np.vstack([X0, Z0.reshape(1, -1)])

# Create optimizer with initial samples
opt = SMGOObject(
    objfun=external_evaluate,
    bounds=bounds,
    startX=startX,
    maxiter=250,
    verbose=0
)

# Manual iteration loop
iteration = 0
while True:
    should_continue = opt.iterate()
    iteration += 1
    
    result = opt.get_result()
    
    # Access next point to evaluate externally
    if result.nxt_x is not None:
        nxt_z = external_evaluate(result.nxt_x)
        # The optimizer already evaluated this internally,
        # but you could use nxt_x for external hardware
    
    # Custom logging
    if iteration % 50 == 0:
        print(f"Iter {iteration}: Best = {result.opt_z:.6f}")
    
    # Custom stopping criteria
    if result.opt_z < 0.01 or not should_continue:
        break

print(f"Converged after {iteration} iterations")
print(f"Best: {result.opt_z:.6f} at {result.opt_x}")
```

---

## Iteration Callbacks

For monitoring or custom logging, use the `iterfeedback` parameter:

```python
from smgo import smgo

def my_callback(result):
    print(f"Current best: {result.opt_z:.6f}")

result = smgo(
    objfun=sphere,
    bounds=bounds,
    maxiter=100,
    iterfeedback=my_callback
)
```

---

## Algorithm Parameters

Fine-tune SMGO behavior with these parameters:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `alpha` | `0.005` | Exploitation threshold coefficient |
| `beta` | `0.1` | Noise estimation parameter |
| `delta` | `0.2` | Exploration vs. exploitation balance |
| `phi` | `1e-6` | Age bonus coefficient for candidate selection |
| `B` | `5` | Number of candidate points per sample |
| `sobolsize` | `500` | Size of Sobol sequence for trust region |
| `trustregion` | `True` | Enable trust region for exploitation |
| `filtercdpt` | `True` | Enable candidate point cleanup (prevents memory growth) |
| `verbose` | `1` | Verbosity level (0=silent, 1=progress) |

```python
result = smgo(
    objfun=objective,
    bounds=bounds,
    maxiter=200,
    alpha=0.01,      # More aggressive exploitation threshold
    delta=0.3,       # Favor more exploration
    B=10,            # More candidates per sample
    verbose=1
)
```

---

## Accessing Optimization History

The `SMGOResult` object contains detailed history for analysis:

```python
result = smgo(objfun, bounds, maxiter=100)

# Best solution found
print(f"Best x: {result.opt_x}")
print(f"Best f: {result.opt_z}")
print(f"Constraints at best: {result.opt_c}")

# Sample history
print(f"All sampled points: {result.hist_x.shape}")  # (D, N)
print(f"All objective values: {result.hist_z.shape}")  # (N,)

# Optimization trajectory
print(f"Best value at each iteration: {result.hist_opt_z}")

# Algorithm diagnostics
print(f"Modes (exploit/explore): {result.hist_mode}")
print(f"Time per iteration: {result.hist_t}")
```

---

## Testing

Run the test suite with pytest:

```bash
# Install test dependencies
pip install pytest

# Run all tests
pytest tests/

# Run with verbose output
pytest tests/ -v

# Run specific test file
pytest tests/test_basic.py
```

---

## Next Steps

- See the [API Reference](api.md) for complete parameter documentation
- Browse the [`examples/`](../examples/) directory for runnable scripts
- Check [`examples/test_functions/`](../examples/test_functions/) for standard benchmark functions
