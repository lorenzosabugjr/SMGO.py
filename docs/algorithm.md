# Algorithm Details

The Set Membership Global Optimization (SMGO) algorithm is a deterministic approach based on the theory of bounded error estimation.

## Core Concepts

### 1. Lipschitz Continuity
The algorithm assumes the objective function $f(x)$ satisfies the Lipschitz condition:
$$|f(x_1) - f(x_2)| \le \gamma ||x_1 - x_2||$$
where $\gamma$ is the Lipschitz constant (estimated dynamically).

### 2. Bounded Noise
Measurements are assumed to be corrupted by bounded noise $\epsilon$:
$$y_k = f(x_k) + e_k, \quad |e_k| \le \epsilon$$

### 3. Set Membership Model
Using the Lipschitz constant and noise bounds, SMGO constructs a "hypercone" of possible function values around each sample. The intersection of these hypercones defines the **Feasible Solution Set (FSS)**, containing the upper and lower bounds of the function at any point $x$.

This approach is detailed in **Sabug et al. (2022)** for the general constrained case ("SMGO-Δ").

## Advanced Variants

### Time-Varying Optimization
Based on **Sabug et al. (2023)**, this variant introduces a time-dependent uncertainty term:
$$ |f(x, t_2) - f(x, t_1)| \le \nu |t_2 - t_1| $$
The "age" of a sample increases its uncertainty bounds over time, eventually leading to the sample being discarded when it becomes uninformative.

### Contextual Optimization
Based on **Sabug et al. (2024)**, this variant handles problems where the objective $f(x, c)$ depends on an external context variable $c$. The algorithm projects samples from previous contexts into the current context using Lipschitz bounds on the context space.

## Execution Flow

The optimization process alternates between model building (updating bounds) and sampling (exploitation/exploration).

```mermaid
graph TD
    Start([Start]) --> Init[Initialize SMGO\n(Bounds, Options)]
    Init --> CheckX0{Initial\nSamples?}
    CheckX0 -- Yes --> LoadX0[Load Samples into Database]
    CheckX0 -- No --> RandX0[Generate Random Start Point]
    LoadX0 --> LoopStart
    RandX0 --> LoopStart
    
    subgraph "Main SMGO Loop"
        LoopStart(Start Iteration) --> Eval[Evaluate Objective & Constraints\nat current x_n]
        Eval --> EstParams[Estimate Parameters\n(Noise ε & Lipschitz γ)]
        EstParams --> UpdBest[Update Best Solution Found]
        UpdBest --> SMModel[Update Set Membership Model]
        
        subgraph "Model Building"
            SMModel --> UpdExist[Update Bounds of\nExisting Candidates]
            UpdExist --> GenNew[Generate New Candidates\n(Sobol + Local)]
        end
        
        GenNew --> UpdTR[Update Trust Region]
        
        UpdTR --> CheckExploit{Can Exploit?}
        CheckExploit -- Yes --> SelExploit[Select Candidate via\nExploitation Merit Function]
        CheckExploit -- No --> SelExplore[Select Candidate via\nExploration Merit Function]
        
        SelExploit --> SetNext[Set next x_n]
        SelExplore --> SetNext
        
        SetNext --> CheckConv{Converged or\nMax Iter?}
    end
    
    CheckConv -- No --> LoopStart
    CheckConv -- Yes --> End([End])
```

## Sampling Strategies

SMGO employs a dual-mode sampling strategy:

### 1. Exploitation (Mode 1)
Focuses on regions where the lower bound of the function implies a potential improvement over the current best value ($z_{min}$).
- **Goal**: Find the global minimum quickly.
- **Mechanism**: Selects candidates within a "Trust Region" around the best point that have the lowest potential function value.

### 2. Exploration (Mode 2)
Focuses on reducing the global uncertainty of the model.
- **Goal**: Ensure no region is left unsearched.
- **Mechanism**: Selects candidates with high uncertainty (large difference between upper and lower bounds) or those in "old" unvisited regions.
