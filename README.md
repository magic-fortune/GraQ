<h1 align="center">GraQ</h1>
<h3 align="center">Compiling Quantum Gradients into Efficient Execution Plans</h3>
<p align="center"><strong>A middle-end compiler and runtime for quantum reverse-mode differentiation</strong></p>
<p align="center">
  <a href="#overview">Overview</a> &nbsp; / &nbsp;
  <a href="#motivation">Motivation</a> &nbsp; / &nbsp;
  <a href="#results">Results</a> &nbsp; / &nbsp;
  <a href="#quick-start">Quick Start</a> &nbsp; / &nbsp;
  <a href="#code-guide">Code</a>
</p>

<br>

GraQ compiles an entire quantum backward request into a verifiable **gradient execution plan** ahead of hardware transpilation. It exploits the classical consumer's cotangent, causal circuit dependencies, and exact operator-nullspace gradient identities to **cut derivative circuits and improve finite-shot gradient estimates**.

<p align="center">
  <img src="figures/overview.png" width="1000" alt="GraQ compilation and runtime decoding pipeline: CGR readout specialization, CSF shift fusion, quantum execution, and scope-guarded GID projection.">
</p>

<table>
  <tr>
    <td align="center" width="25%">
      <h2>83.1% fewer</h2>
      <strong>Derivative circuits</strong><br>
      <sub>160 benchmarks (5.9×)</sub>
    </td>
    <td align="center" width="25%">
      <h2>80.6% lower</h2>
      <strong>Gradient MSE</strong><br>
      <sub>Matched total shots (5.1×)</sub>
    </td>
    <td align="center" width="25%">
      <h2>144 → 28</h2>
      <strong>QPU jobs (5.1× faster)</strong><br>
      <sub>17-qubit superconducting QPU</sub>
    </td>
    <td align="center" width="25%">
      <h2>Up to 36.4×</h2>
      <strong>Classical speedup</strong><br>
      <sub>32-qubit Qiskit transpilation</sub>
    </td>
  </tr>
</table>

## Overview

GraQ lowers a backward request $(U,\theta,x,v)$ into a statically verified intermediate representation $\mathcal{P}=(\mathcal{T},\mathcal{C},\Gamma)$ via three ordered passes:

- **CGR — Consumer- and Generator-Aware Readout.** Collapses local $X,Y,Z$ measurements along the cotangent direction into one measurement axis per qubit ($6P\to 2P$) and eliminates components commuting with each parameter's effective generator.
- **CSF — Causal Shift Fusion.** Colors a consumer-aware conflict graph (deterministic Welsh--Powell ordering) to pack non-interfering parameter shifts into shared executions under a uniquely defined product basis.
- **GID — Gradient Identity Decoding.** Synthesizes exact orthonormal linear invariants $Ag=0$ from suffix derivative operators on bounded light-cone subsystems ($k_{\max}=6$) and applies scope-guarded Euclidean projection $\widetilde g = \widehat g - A^{\mathsf T}(A\widehat g)$ at zero extra quantum cost.

> **Exact rewrites. Certified decoding.** CGR and CSF preserve the exact vector–Jacobian product within at most $2(\Delta+1)$ configurations. With a valid certificate, GID cannot increase Euclidean estimation error on any single realization.

## Motivation

<table>
  <tr>
    <td width="54%" valign="middle">
      <img src="figures/motivation.png" width="520" alt="Three sources of static redundancy across a quantum VJP expansion: readout, perturbation, and estimation redundancy.">
    </td>
    <td width="46%" valign="top">
      <h3>One backward request can generate hundreds of executions.</h3>
      <p>With <code>P</code> trainable rotations and local XYZ readouts, conventional parameter shift emits <strong>6P derivative configurations</strong> per step.</p>
      <p><strong>Readout redundancy</strong><br>
      The VJP consumes a single cotangent-weighted observable, yet execution resolves separate X, Y, and Z bases.</p>
      <p><strong>Perturbation redundancy</strong><br>
      Causally non-interfering shifts run as isolated circuits despite disjoint consumed outputs.</p>
      <p><strong>Estimation redundancy</strong><br>
      Independent finite-shot coordinates violate exact, state-independent linear identities <code>Ag = 0</code>.</p>
      <p>GraQ unifies these rewrites inside one verifiable execution plan.</p>
    </td>
  </tr>
</table>

## Results

Summary of evaluations up to 32 qubits and on a cloud-accessible 17-qubit 2D-grid superconducting quantum processor:

| Evaluation | Scope | Key result |
| :--- | :--- | :--- |
| **Factorial ablation** | 160 independent instances | **182.0 → 30.7** mean configs (**5.9×**); **80.6% lower MSE** (**5.1×**) at matched total shots |
| **Compilation & Qiskit latency** | Up to 32 qubits · 576 parameters | **≤ 238 ms** planning; **32.6×–36.4×** cold-transpilation and **9.6×–17.6×** cached-binding speedup |
| **Subsystem Local-GID** | 4–32 qubits ($k_{\max}=6$) | **100%** global nullspace recovery (4–7q); **12.8–148.8 ms** and **≤ 1.88 MB** at 32q; **0/18,000** degradations |
| **17-qubit superconducting QPU** | 660 completed hardware jobs | **144 → 28** jobs/gradient (**5.1×** pure QPU speedup); **59.4% lower paired MSE** at matched shots |
| **Beyond XYZ readout** | 32q pure-$Z$ · TFIM & XXZ Hamiltonians | **14.8×–38.4×** vs. PS-$Z$; **8.2×–12.0×** on top of Qiskit QWC grouping (**80.7–90.2%** lower MSE) |
| **Hybrid training** | SST-2 · AG News · Fashion-MNIST | **71.2% fewer circuits (3.5×)** and **69.9% fewer shots (3.3×)** at matched accuracy; **−22.1–24.0%** step MSE |
| **8-qubit VQE optimization** | 48 parameters · 60 Adam steps | **10.3× fewer derivative configs** (288 → 28/step) matching PS-XYZ ground-state energy at 64 shots |

<sub>Resource and MSE reductions are relative to standard parameter-shift execution (or Qiskit QWC grouping for multi-qubit Hamiltonians). Hybrid training totals include all forward and input-gradient circuits.</sub>

## Quick Start

The core simulator runs locally with **Python 3.10+ and NumPy**. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install numpy
```

Compile a circuit and compare parameter shift with the full GraQ pipeline:

```python
import numpy as np

from GraQ import Workload, compile_plan, estimate, make_case

spec = Workload(qubits=4, depth=1, topology="block", block_size=2)
x, theta, cotangent = make_case(spec, seed=42)
plan = compile_plan(spec, x, theta, cotangent)

for method in ("ps_xyz", "graq"):
    gradient, stats = estimate(
        plan, method=method, shots=256, rng=np.random.default_rng(42)
    )
    print(
        f"{method}: circuits={stats['circuits']}, "
        f"shots={stats['shots']}"
    )
```

<details>
<summary>Expected output and shot accounting</summary>

```text
ps_xyz: circuits=96, shots=24576
graq: circuits=12, shots=3072
```

This example uses **256 shots per configuration** and demonstrates resource reduction on a small simulated circuit. Matched-total-shot MSE comparisons redistribute the same total shot budget across each plan's emitted configurations.

Use `method="graq"` for the complete pipeline. The `consumer_axis`, `cgr`, and `cgr_csf` modes expose individual stages for ablation studies.

</details>

## Code Guide

| Component | Source | Responsibility |
| :--- | :--- | :--- |
| **CGR** | [`cgr.py`](GraQ/cgr.py) | Consumer- and generator-aware readout |
| **CSF** | [`csf.py`](GraQ/csf.py) | Causal conflict analysis and shift fusion |
| **GID** | [`gid.py`](GraQ/gid.py) | Gradient identity certificates and decoding |
| **Runtime** | [`engine.py`](GraQ/engine.py) | Plan compilation, estimation, and resource accounting |
| **Training** | [`text_training.py`](GraQ/text_training.py) | Shared hybrid-training loop and baselines |

<details>
<summary>Supporting modules</summary>

- [`circuit.py`](GraQ/circuit.py) — state-vector simulation and exact gradient references.
- [`measurement.py`](GraQ/measurement.py) — joint-bitstring sampling with shot covariance.
- [`workloads.py`](GraQ/workloads.py) — circuit families and reproducible input generation.
- [`io.py`](GraQ/io.py) — JSON result export.
- [`__init__.py`](GraQ/__init__.py) — public Python interface.

</details>
