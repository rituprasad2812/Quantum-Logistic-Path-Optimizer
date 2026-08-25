# Quantum Path Optimization for Logistics

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/)
[![Qiskit](https://img.shields.io/badge/Qiskit-1.2.0-6129A3.svg)](https://qiskit.org/)
[![PennyLane](https://img.shields.io/badge/PennyLane-0.38.0-F39C12.svg)](https://pennylane.ai/)
[![Cirq](https://img.shields.io/badge/Cirq-1.4.1-4285F4.svg)](https://quantumai.google/cirq)
[![QuTiP](https://img.shields.io/badge/QuTiP-4.7.6-2ECC71.svg)](http://qutip.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

> An interdisciplinary quantum computing project benchmarking gate-based, variational, amplitude-amplified, and adiabatic quantum optimization approaches against classical baselines for the **Travelling Salesman Problem (TSP)** in logistics.

## Table of Contents

- [Overview & Motivation](#-overview--motivation)
- [System Architecture](#-system-architecture)
- [Quantum Algorithms & Tool Mapping](#-quantum-algorithms--tool-mapping)
- [Mathematical Formulation (QUBO)](#-mathematical-formulation-qubo)
- [Key Features](#-key-features)
- [Directory Structure](#-directory-structure)
- [Installation & Setup](#-installation--setup)
- [Quick Start](#-quick-start)
- [Benchmark Results](#-benchmark-results)
- [Visualizations](#-visualizations)
- [Technical Insights](#-technical-insights)
- [Future Scope](#-future-scope)
- [License](#-license)


---


## Overview & Motivation

Logistics and supply chain networks rely heavily on solving route planning challenges such as the **Travelling Salesman Problem (TSP)** and **Vehicle Routing Problem (VRP)**. As the number of delivery nodes $n$ grows, the solution space expands factorially ($O(n!)$), rendering exact classical brute-force approaches intractable for large instances.

This project implements a unified benchmark suite that transforms custom logistics networks into **Quadratic Unconstrained Binary Optimization (QUBO)** and **Ising Hamiltonian** representations, evaluating five distinct quantum computation paradigms alongside classical baselines.

Classical Baseline (O(n!)) ◄───► Grover Amplitude Amplification (O(√N!))
QAOA Variational Circuits (Hybrid)
VQE Energy Minimization (Hybrid)
Quantum Annealing Dynamics (Adiabatic)


---


## Quantum Algorithms & Tool Mapping

| Tool | Version | Algorithm / Paradigm | Role in Project |
| :--- | :--- | :--- | :--- |
| **Qiskit** | `1.2.0` | **QAOA** (Quantum Approximate Optimization) | Formulates TSP as a `QuadraticProgram`, parameterizes cost/mixer layers ($\gamma, \beta$), and samples expectation values on `AerSimulator`. |
| **PennyLane** | `0.38.0` | **VQE** (Variational Quantum Eigensolver) | Constructs Pauli $Z$ tensor products from QUBO, optimizes parameterized $R_y$/$R_z$/CNOT circuits via Adam/COBYLA gradient descent. |
| **Cirq** | `1.4.1` | **Grover's Search Algorithm** | Implements custom phase-flip oracles marking sub-threshold routes and applies inversion-about-the-mean diffusion operators. |
| **Amazon Braket** | Latest | **Quantum Annealing** | Formulates dictionary QUBO models for D-Wave QPUs with high-performance simulated annealing fallback. |
| **QuTiP** | `4.7.6` | **Schrödinger Equation Dynamics** | Simulates continuous time evolution: $\mathcal{H}(t) = (1-s(t))\mathcal{H}_{\text{mixer}} + s(t)\mathcal{H}_{\text{problem}}$ using real distance data. |
| **Quantum Inspire** | API Ready | **OpenQASM Execution** | Compatible target for compiled gate-level circuits. |


---


## Installation & Setup

### 1. Prerequisites
- **Python 3.11** (Recommended: Python 3.11.9 from [python.org](https://www.python.org/downloads/))
- **Git**

### 2. Clone the Repository
```
git clone https://github.com/YOUR_USERNAME/quantum-logistics-optimizer.git
cd quantum-logistics-optimizer
```

### 3. Create and Activate a Virtual Environment
Windows (PowerShell):
```
python -m venv venv
.\venv\Scripts\Activate.ps1
```
Linux / macOS:
```
python3 -m venv venv
source venv/bin/activate
```

### 4. Install Dependencies
```
python -m pip install --upgrade pip
pip install -r requirements.txt
```


---


## Quick Start
Ensure your virtual environment is active, then execute:
```
python main.py
```
Interactive Workflow:
Place Cities: Left-click on the dark grid to add logistics nodes (3 to 6 cities).
Review Metrics: Live node counts and average pairwise distances display in the top corners.
Execute Solvers: Press ENTER or click ⚡ RUN OPTIMIZATION.
Inspect Outputs: Step through generated comparison plots, convergence curves, and the final directional route map.

## Future Scope
 Connect real hardware backends via qiskit-ibm-runtime and AWS Braket D-Wave QPUs.
 Implement Capacity-Constrained Vehicle Routing Problems (CVRP) with multiple delivery vehicles.
 Add realistic noisy channel simulations (Depolarizing and Thermal Relaxation noise).
 Benchmark against classical approximation algorithms (Christofides algorithm, Concorde TSP).


