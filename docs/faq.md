# Frequently Asked Questions

## Algorithm & Performance

### Why is SMGO slower than random search for my simple problem?
SMGO is a **deterministic** algorithm that builds a complex model of the search space. For very simple, convex, or low-dimensional problems ($D < 3$), the overhead of model building (calculating bounds for thousands of candidates) might outweigh the benefits. SMGO shines in **expensive** problems where every function evaluation counts.

### How does it handle noise?
SMGO automatically estimates the noise amplitude ($\epsilon$) by looking at the difference in function values between very close samples. If you know your measurement noise beforehand (e.g., sensor accuracy is $\pm 0.1$), you should provide it explicitly via the `noise` parameter to improve convergence speed.

```python
# Example: Explicit noise bound of 0.1
smgo(..., noise=[0.1])
```

### Does it support parallel evaluation?
The current Python implementation is single-threaded for the optimization loop. However, the vectorization of the internal mathematics allows it to handle large candidate sets efficiently. Parallelizing the **objective function evaluation** itself (Algorithm Part 1) is possible by batching calls if `objfun` supports it.

## Usage

### What signature should my objective function have?
Use `objfun(x)` where `x` is a 1D NumPy array of length `D` in **real** coordinates. Return a scalar objective value. If you want to return constraints together, return `[f, g1, ...]` and set `conlen` to the number of constraints. See the [User Guide contract](usage.md#vibe-codeable-interface-contract).

### Can I save and resume optimization?
Yes! You can use the `startX` parameter to pass in the history of a previous run.

```python
# Initial run
res1 = smgo(..., maxiter=50)

# Extract samples (you might need to format them correctly)
# ... logic to extract X_n ...

# Resume
res2 = smgo(..., startX=previous_samples, maxiter=50)
```

### What is the difference between `startpt` and `startX`?
Use `startpt` for points that have **not** been evaluated yet (shape `(D,)` or `(D, N)` in real coordinates). Use `startX` for evaluated samples with objective values (shape `(D + 1 + g_len, N)` with rows `[x; f; g...]`). See [Warm-Starting](usage.md#warm-starting-with-initial-samples).

### Why is `hist_x` normalized?
SMGO normalizes internal coordinates to `[0, 1]` for numerical stability. `opt_x` and `nxt_x` are already in real coordinates, but `hist_x` (and `hist_opt_x`) are normalized. Convert them with `normd2real`. See the [API Reference](api.md#smgoresult).

### What is the "Trust Region"?
The Trust Region is a heuristic used during the **Exploitation** phase. It restricts the search for a new best point to a small box around the current best point. This prevents the algorithm from jumping too wildly when trying to refine a local minimum. The region expands or contracts based on success/failure of previous steps.
