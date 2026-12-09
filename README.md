<h1 align="center">GraQ</h1>
<p align="center"><strong>Compiling Quantum Gradients into Efficient Execution Plans</strong></p>
<p align="center">
  <a href="#overview">Overview</a> &nbsp;·&nbsp;
  <a href="#motivation">Motivation</a> &nbsp;·&nbsp;
  <a href="#compilation-pipeline">Pipeline</a> &nbsp;·&nbsp;
  <a href="#results">Results</a> &nbsp;·&nbsp;
  <a href="#quick-start">Quick Start</a> &nbsp;·&nbsp;
  <a href="#repository-structure">Code</a>
</p>

---

## Overview

GraQ is a middle-end compiler and runtime for quantum reverse-mode automatic differentiation. Ahead of hardware transpilation, it lowers a quantum vector-Jacobian product (VJP) request into a statically verified **gradient execution plan**, reducing shifted derivative circuits while improving finite-shot gradient accuracy.

<p align="center">
  <img src="figures/overview.png" width="96%" alt="GraQ compilation and runtime decoding pipeline">
  <br>
  <em>Compilation and runtime decoding pipeline: CGR readout specialization, CSF causal shift fusion, plan execution, and scope-guarded GID projection.</em>
</p>

---

## Motivation

Under the parameter-shift rule with local *X*, *Y*, *Z* measurements, differentiating a *P*-parameter circuit expands a single backward pass into up to **6*P* shifted circuit configurations**. Treating these shifted circuits independently leaves three forms of static redundancy unexploited:

<p align="center">
  <img src="figures/motivation.png" width="96%" alt="Three sources of static redundancy across a quantum VJP expansion">
  <br>
  <em>Three sources of static redundancy across a quantum VJP expansion: readout, perturbation, and estimation redundancy.</em>
</p>

- **Readout redundancy (6*P* → 2*P*).** Reverse-mode AD consumes only one scalar cotangent observable, yet standard execution measures *X*, *Y*, and *Z* separately.
- **Perturbation redundancy (2*P* → 2*K*).** Parameters whose forward causal light cones do not interfere with each other's active outputs can be shifted and executed together.
- **Estimation redundancy (same 2*K* configs, lower error).** Circuit structure enforces exact, state-independent linear identities (`Ag = 0`) across gradient coordinates that noisy finite-shot estimates violate.

---

## Compilation Pipeline

GraQ rewrites a backward request through three ordered passes before lowering to hardware transpilers:

1. **CGR — Consumer- and Generator-Aware Readout.** Rotates each qubit's local *X*, *Y*, *Z* measurements into a single cotangent-aligned axis and eliminates components that commute with a parameter's effective generator.
2. **CSF — Causal Shift Fusion.** Builds a consumer-aware conflict graph and colors it with deterministic Welsh–Powell ordering to pack non-interfering parameter shifts into shared product-basis executions.
3. **GID — Gradient Identity Decoding.** Synthesizes orthonormal operator-nullspace constraints (`Ag = 0`) on bounded suffix light cones (`k_max = 6`) and applies scope-guarded Euclidean projection to denoise the reconstructed gradient at zero extra quantum cost.

CGR and CSF preserve the exact VJP in at most `2(Δ + 1)` configurations, and scope-guarded GID never increases Euclidean estimation error on any single realization.

---

## Results

| Benchmark | Setting | Key Result |
| :--- | :--- | :--- |
| Factorial ablation | 160 circuit instances | **83.1%** fewer configs (`182.0 → 30.7`, **5.9×**); **80.6%** lower MSE (**5.1×**) at matched total shots |
| Classical compilation | Up to 32 qubits, 576 params | **≤ 238 ms** planning; **32.6–36.4×** cold-transpilation and **9.6–17.6×** cached-binding speedup |
| Local-GID scaling | 4–32 qubits (`k_max = 6`) | **100%** global nullspace recovery (4–7q); **12.8–148.8 ms** & **≤ 1.88 MB** at 32q; **0 / 18,000** degradations |
| Superconducting QPU | 17-qubit processor, 660 jobs | **144 → 28** jobs/gradient (**5.1×** pure QPU speedup); **59.4%** lower paired MSE |
| Beyond XYZ readout | 32q pure-*Z*, TFIM & XXZ | **14.8–38.4×** vs. PS-*Z*; **8.2–12.0×** on top of Qiskit QWC grouping (**80.7–90.2%** lower MSE) |
| Hybrid training | SST-2, AG News, Fashion-MNIST | **71.2%** fewer circuits (**3.5×**) and **69.9%** fewer shots (**3.3×**) at matched accuracy |
| 8-qubit VQE | 48 params, 60 Adam steps | **10.3×** fewer derivative configs (`288 → 28`/step), matching PS-XYZ ground-state energy at 64 shots |

### Physical QPU Execution & Factorial Ablation

<p align="center">
  <img src="figures/eval_hw_ablation.png" width="92%" alt="17-qubit superconducting QPU execution and 160-instance factorial ablation">
  <br>
  <em>(a) 17-qubit superconducting QPU results (144 → 28 jobs, 5.1× pure QPU speedup, −59.4% MSE). (b, c) Mean circuits and MSE across 160 instances under equal total shots and fixed per-circuit budgets.</em>
</p>

### Beyond XYZ: Pure-*Z* Readout & Multi-Qubit Hamiltonians

<p align="center">
  <img src="figures/eval_readout_ham.png" width="92%" alt="32-qubit pure-Z readout and multi-qubit TFIM and XXZ Hamiltonian results">
  <br>
  <em>(a) 32-qubit configuration compression vs. native PS-Z and Qiskit QWC grouping. (b) Matched-shot MSE reduction across pure-Z, TFIM, and XXZ workloads.</em>
</p>

### End-to-End Hybrid Training

<p align="center">
  <img src="figures/eval_training.png" width="92%" alt="End-to-end hybrid training accuracy vs cumulative circuits and shots on SST-2, AG News, and Fashion-MNIST">
  <br>
  <em>Validation accuracy vs. cumulative circuits (a–c, 3.5× reduction) and shots (d–f, 3.3× reduction) across SST-2, AG News, and Fashion-MNIST.</em>
</p>

---

## Quick Start

The core compiler and exact/finite-shot simulator require only **Python 3.10+** and **NumPy**:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install numpy
```

Compile a 4-qubit workload and compare standard parameter shift (`ps_xyz`) against the full GraQ pipeline (`graq`):

```python
import numpy as np
from GraQ import Workload, compile_plan, estimate, make_case

spec = Workload(qubits=4, depth=1, topology="block", block_size=2)
x, theta, cotangent = make_case(spec, seed=42)
plan = compile_plan(spec, x, theta, cotangent)

for method in ("ps_xyz", "graq"):
    grad, stats = estimate(
        plan, method=method, shots=256, rng=np.random.default_rng(42)
    )
    print(f"{method:6s} | circuits={stats['circuits']:2d} | shots={stats['shots']}")
```

Expected output (256 shots per configuration; `consumer_axis`, `cgr`, and `cgr_csf` are also supported for stage ablations):

```text
ps_xyz | circuits=96 | shots=24576
graq   | circuits=12 | shots=3072
```

---

## Repository Structure

```text
.
├── figures/
│   ├── overview.png          # Compilation and runtime decoding pipeline
│   ├── motivation.png        # Readout, perturbation, and estimation redundancy
│   ├── eval_hw_ablation.png  # 17-qubit QPU execution & 160-instance ablation
│   ├── eval_readout_ham.png  # 32-qubit pure-Z & multi-qubit Hamiltonian scaling
│   └── eval_training.png     # End-to-end hybrid training curves
└── GraQ/
    ├── __init__.py           # Public API
    ├── cgr.py                # Consumer- and generator-aware readout pass
    ├── csf.py                # Causal conflict analysis and shift fusion pass
    ├── gid.py                # Gradient identity certificate synthesis and decoding
    ├── engine.py             # Plan compilation, execution, and resource accounting
    ├── circuit.py            # State-vector simulation and exact gradient reference
    ├── measurement.py        # Joint-bitstring sampling with shot covariance
    ├── workloads.py          # Benchmark circuit families and case generation
    ├── text_training.py      # Hybrid training loop and baseline optimizers
    └── io.py                 # Result serialization utilities
```
