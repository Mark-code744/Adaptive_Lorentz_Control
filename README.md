# Adaptive Lorentz Control: Escaping Pathological Traps

## Overview
This repository contains the simulation code and results for the **Adaptive Lorentz Control** algorithm, designed to rescue neurotransmitters from pathological trapping (autaptic deadlocks) using dynamic magnetic fields. 

The model couples **Fick's first law** (concentration-driven initial velocity) with the **Lorentz force** (orthogonal magnetic vector acceleration) in a Langevin particle dynamics framework.

## Key Results
- **High Efficiency**: Achieves a 100% escape success rate with a mean of only **1.0 magnetic pulse** per intervention.
- **Extreme Robustness**: Maintains a 100% success rate under severe pathological conditions with **time-varying viscosity** (simulating cytotoxic edema), where the uncontrolled baseline suffers a 0% survival rate.
- **Statistical Significance**: Monte Carlo simulations (N=200) demonstrate a completely separated distribution (KS test, \(p < 10^{-117}\)).

## How to Run
Run the main script using Python:
```bash
python Adaptive_Lorentz_Control.py
