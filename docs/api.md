# API Reference

Complete API documentation for SMGO (Set Membership Global Optimization).

---

## Quick Reference

| Function/Class | Purpose |
|----------------|---------|
| [`smgo()`](#smgo) | Simple one-call optimization |
| [`SMGOObject`](#smgoobject) | Object-oriented interface for fine-grained control |
| [`SMGOResult`](#smgoresult) | Container for optimization results |

---

## Interface Contract (Vibe-codeable)

If you are generating SMGO code, this is the minimal contract to follow:

- **Entry point**: `smgo(objfun, bounds, maxiter=100, **kwargs)`
- **Objective**: `objfun(x)` where `x` is a 1D array `(D,)` in **real** coordinates, returns a scalar (or `[f, g1, ...]` when using `conlen`)
- **Bounds**: `bounds` is a NumPy array `(D, 2)` with `[lower, upper]` per row (real coordinates)
- **Constraints**: use `confun` (list of `g(x) <= 0`), `conlen` (combined return), or `ineq` (`A x <= b`)
- **Context**: `cxtfun` returns real context values; context dims are the last `h_len` rows of `bounds`
- **startpt**: optional points to evaluate first, shape `(D,)` or `(D, N)` (real coordinates)
- **startX**: optional evaluated samples, shape `(D + 1 + g_len, N)` with rows `[x; f; g...]` (real coordinates)
- **Results**: `opt_x` and `nxt_x` are real coordinates; `hist_x` is normalized `[0, 1]` (convert with `normd2real`)

Coordinate conventions: SMGO normalizes internally for stability; all user inputs and primary outputs are in real coordinates.

See the [User Guide](usage.md#vibe-codeable-interface-contract) for examples.

---

## `smgo`

The main entry point for running optimization in a single function call.

```python
def smgo(
    objfun: Callable,
    bounds: np.ndarray,
    maxiter: int = 100,
    **kwargs
) -> SMGOResult
```

### Parameters

| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| `objfun` | `Callable` | ✓ | Objective function to minimize. Must accept `np.ndarray` of shape `(D,)` and return a scalar (or vector if using `conlen`). |
| `bounds` | `np.ndarray` | ✓ | Search space bounds with shape `(D, 2)`. Each row is `[lower, upper]` for that dimension. |
| `maxiter` | `int` | | Maximum iterations. Default: `100`. |
| `**kwargs` | | | Additional arguments passed to [`SMGOObject`](#smgoobject). |

Common `**kwargs`: `startpt`, `startX`, `confun`, `conlen`, `ineq`, `cxtfun`, `timevarying`, `verbose`.

### Returns

[`SMGOResult`](#smgoresult) — Container with optimization results and history.

### Example

> 📁 **See**: [`examples/basic/minimal.py`](../examples/basic/minimal.py)

```python
import numpy as np
from smgo import smgo

result = smgo(
    objfun=lambda x: np.sum(x**2),
    bounds=np.array([[-5, 5], [-5, 5]]),
    maxiter=100
)
print(f"Best: {result.opt_z} at {result.opt_x}")
```

---

## `SMGOObject`

Object-oriented interface providing fine-grained control over the optimization loop. Use this when you need:
- Manual iteration control
- Access to internal state during optimization
- Time-varying or contextual optimization
- Custom stopping criteria

```python
class SMGOObject:
    def __init__(self, objfun: Callable, bounds: np.ndarray, **kwargs)
```

### Constructor Parameters

#### Required Parameters

| Parameter | Type | Description |
|-----------|------|-------------|
| `objfun` | `Callable` | Objective function to minimize. |
| `bounds` | `np.ndarray` | Search bounds with shape `(D, 2)`. |

#### Constraint Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `confun` | `Callable` or `list[Callable]` | `None` | Constraint function(s) where $g(x) \le 0$ is feasible. |
| `conlen` | `int` | `0` | Number of constraints when `objfun` returns `[f, g1, g2, ...]`. |
| `ineq` | `dict` | `None` | Linear inequalities `{'A': A, 'b': b}` for $Ax \le b$. |

> 📁 **See**: [`examples/constraints/single_constraint.py`](../examples/constraints/single_constraint.py), [`examples/constraints/combined_g09.py`](../examples/constraints/combined_g09.py)

#### Time-Varying Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `timevarying` | `bool` | `False` | Enable time-varying optimization with forgetting mechanism. |
| `T_old` | `int` | `100*D` | Sample age (iterations) for removal candidacy. |
| `T_oold` | `int` | `200*D` | Sample age for forced removal. |

> 📁 **See**: [`examples/time_varying/tv_two_phase.py`](../examples/time_varying/tv_two_phase.py)

#### Contextual Optimization Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `cxtfun` | `Callable` or `list[Callable]` | `None` | Function(s) returning current context measurement(s). |
| `cxtrad` | `float` | `0.1` | Context radius for local modeling. |

#### Warm-Start Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `startpt` | `np.ndarray` | `None` | Initial point(s) to evaluate first, shape `(D,)` or `(D, N)` in **real** coordinates. |
| `startX` | `np.ndarray` | `None` | Initial samples with shape `(D + 1 + g_len, N)`. Rows: `[x; f; g1; g2; ...]`. Coordinates must be in **real** (not normalized) space. |

> 📁 **See**: [`examples/basic/initial_samples.py`](../examples/basic/initial_samples.py)

#### Algorithm Tuning Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `alpha` | `float` | `0.005` | Exploitation threshold coefficient. Lower = more aggressive exploitation. |
| `beta` | `float` | `0.1` | Noise bound estimation parameter. |
| `delta` | `float` | `0.2` | Exploration/exploitation balance. Higher = more exploration. |
| `phi` | `float` | `1e-6` | Age bonus coefficient for candidate point selection. |
| `B` | `int` | `5` | Number of candidate points generated per sample. |
| `sobolsize` | `int` | `500` | Size of Sobol sequence for trust region candidates. |
| `trustregion` | `bool` | `True` | Enable trust region for exploitation phase. |
| `filtercdpt` | `bool` | `True` | Enable candidate point cleanup (prevents memory growth). |
| `filtercdpt_horiz` | `int` | `50*D` | Horizon for candidate point filtering. |

#### Other Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `noise` | `list[float]` | `None` | Fixed noise bounds `[f_eps, g1_eps, ...]`. Use `NaN` for auto-estimation. |
| `maxiter` | `int` | `inf` | Maximum iterations (used by `iterate()` return value). |
| `verbose` | `int` | `1` | Verbosity: 0=silent, 1=progress. |
| `iterfeedback` | `Callable` | `None` | Callback function called after each iteration with `SMGOResult`. |

---

### Methods

#### `iterate()`

```python
def iterate(self) -> bool
```

Performs a single iteration of the SMGO algorithm:
1. Evaluates the next point
2. Updates the surrogate model
3. Selects the next point via exploitation or exploration

**Returns**: `True` if optimization should continue, `False` if `maxiter` reached.

**Example**:
```python
opt = SMGOObject(objfun, bounds, maxiter=100)

while opt.iterate():
    result = opt.get_result()
    print(f"Iter {opt.iter}: Best = {result.opt_z}")
```

---

#### `get_result()`

```python
def get_result(self) -> SMGOResult
```

Returns the current optimization state as an [`SMGOResult`](#smgoresult) object.

**Note**: Can be called at any time during optimization to inspect progress.

---

### Accessible Attributes

During optimization, you can access internal state:

| Attribute | Type | Description |
|-----------|------|-------------|
| `iter` | `int` | Current iteration number |
| `X_n` | `np.ndarray` | Sample database (normalized coordinates) |
| `T_n` | `np.ndarray` | Time/uncertainty database |
| `opt_x` | `np.ndarray` | Current best point (normalized) |
| `opt_z` | `float` | Current best objective value |
| `db_cdpt` | `np.ndarray` | Candidate point database |
| `mode_prev` | `int` | Previous mode (1=exploit, 2=explore) |

---

## `SMGOResult`

Dataclass containing optimization results and history.

```python
@dataclass
class SMGOResult:
    # Best solution
    opt_x: np.ndarray              # Best point found (real coordinates)
    opt_z: float                   # Best objective value
    opt_c: Optional[np.ndarray]    # Constraint values at best point
    
    # Next point (for external evaluation)
    nxt_x: Optional[np.ndarray]    # Next point to evaluate (real coordinates)
    
    # Sample history
    hist_x: Optional[np.ndarray]   # All sampled points (normalized [0,1]), shape (D, N)
    hist_z: Optional[np.ndarray]   # All objective values, shape (N,)
    hist_c: Optional[np.ndarray]   # All constraint values
    
    # Best-so-far trajectory
    hist_opt_x: Optional[np.ndarray]  # Best point at each iteration (normalized [0,1])
    hist_opt_z: Optional[np.ndarray]  # Best value at each iteration
    hist_opt_c: Optional[np.ndarray]  # Best constraints at each iteration
    
    # Algorithm diagnostics
    hist_t: Optional[np.ndarray]      # Time per iteration (seconds)
    hist_mode: Optional[np.ndarray]   # Mode per iteration (1=exploit, 2=explore)
    hist_eps: Optional[np.ndarray]    # Noise bounds per iteration
    hist_gam: Optional[np.ndarray]    # Lipschitz constants per iteration
    hist_tr: Optional[np.ndarray]     # Trust region exponent per iteration
    
    # Summary
    n_iter: int                    # Total iterations performed
    success: bool                  # True if feasible solution found
```

### Field Details

#### Best Solution Fields

| Field | Shape | Description |
|-------|-------|-------------|
| `opt_x` | `(D,)` | Best decision variables in **real** coordinates |
| `opt_z` | scalar | Best objective value found |
| `opt_c` | `(g_len,)` or `None` | Constraint values at `opt_x` |
| `nxt_x` | `(D,)` or `None` | Next point to evaluate in **real** coordinates |

#### History Fields

| Field | Shape | Description |
|-------|-------|-------------|
| `hist_x` | `(D, N)` | All `N` sampled points (normalized `[0,1]`) |
| `hist_z` | `(N,)` | Objective value for each sample |
| `hist_opt_x` | `(n_iter, D)` | Best-so-far point per iteration (normalized `[0,1]`) |
| `hist_opt_z` | `(n_iter,)` | Best-so-far value at each iteration |

Use `normd2real(hist_x, bounds)` and `normd2real(hist_opt_x.T, bounds)` to recover real coordinates.

#### Diagnostic Fields

| Field | Description |
|-------|-------------|
| `hist_mode` | `1` = exploitation, `2` = exploration |
| `hist_t` | Wall-clock time per iteration |
| `hist_eps` | Estimated noise bounds `[f_eps, g1_eps, ...]` |
| `hist_gam` | Estimated Lipschitz constants `[f_gam, g1_gam, ...]` |

### Example: Analyzing Results

```python
result = smgo(objfun, bounds, maxiter=100)

# Best solution
print(f"Optimum: f({result.opt_x}) = {result.opt_z}")

# Convergence analysis
import matplotlib.pyplot as plt
plt.plot(result.hist_opt_z)
plt.xlabel('Iteration')
plt.ylabel('Best f')
plt.title('Convergence')
plt.show()

# Mode distribution
n_exploit = np.sum(result.hist_mode == 1)
n_explore = np.sum(result.hist_mode == 2)
print(f"Exploitation: {n_exploit}, Exploration: {n_explore}")
```

---

## Utility Functions

### `normd2real`

Convert normalized `[0, 1]` coordinates to real coordinates.

```python
from smgo.utils import normd2real

# result.hist_x is in [0,1], convert to real bounds
X_real = normd2real(result.hist_x, bounds)
```

### `real2normd`

Convert real coordinates to normalized `[0, 1]` coordinates.

```python
from smgo.utils import real2normd

X_norm = real2normd(X_real, bounds)
```

---

## TCP Interface

For distributed/remote evaluation.

### `TcpObjectiveServer`

Wraps SMGO to send evaluation requests over TCP.

```python
from smgo.tcp import TcpObjectiveServer

objfun = TcpObjectiveServer(host='localhost', port=51001, timeout=60)
result = smgo(objfun, bounds, maxiter=100)
objfun.close()
```

> 📁 **See**: [`examples/network/tcp_server.py`](../examples/network/tcp_server.py)

### `TcpObjectiveClient`

Receives points, evaluates locally, returns results.

```python
from smgo.tcp import TcpObjectiveClient

client = TcpObjectiveClient(host='localhost', port=51001)
client.serve(my_evaluation_function)
```

> 📁 **See**: [`examples/network/tcp_client.py`](../examples/network/tcp_client.py)

---

## Example Files Index

| Category | File | Description |
|----------|------|-------------|
| **Basic** | [`minimal.py`](../examples/basic/minimal.py) | Simplest usage |
| | [`higher_dim.py`](../examples/basic/higher_dim.py) | 7D optimization |
| | [`initial_samples.py`](../examples/basic/initial_samples.py) | Warm-starting |
| | [`start_points.py`](../examples/basic/start_points.py) | Custom starting points |
| **Constraints** | [`single_constraint.py`](../examples/constraints/single_constraint.py) | One constraint |
| | [`multi_constraint.py`](../examples/constraints/multi_constraint.py) | Multiple constraints |
| | [`linear_ineq.py`](../examples/constraints/linear_ineq.py) | Linear inequalities |
| | [`combined_g09.py`](../examples/constraints/combined_g09.py) | Combined objective+constraints |
| **Time-Varying** | [`tv_two_phase.py`](../examples/time_varying/tv_two_phase.py) | Tracking moving optimum |
| **Contextual** | [`contextual_basic.py`](../examples/contextual/contextual_basic.py) | Context-dependent optimization |
| **Iterative** | [`iterative_manual.py`](../examples/iterative/iterative_manual.py) | Manual iteration control |
| **Network** | [`tcp_server.py`](../examples/network/tcp_server.py) | Server-side SMGO |
| | [`tcp_client.py`](../examples/network/tcp_client.py) | Client-side evaluation |
