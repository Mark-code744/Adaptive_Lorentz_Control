# Adaptive Lorentz Control: Escaping Pathological Traps

## Overview
This repository contains the simulation code and results for the **Adaptive Lorentz Control** algorithm, designed to rescue neurotransmitters from pathological trapping (autaptic deadlocks) using dynamic magnetic fields.

The model couples Fick's first law (concentration-driven initial velocity) with the Lorentz force (orthogonal magnetic vector acceleration) in a Langevin particle dynamics framework. It targets computational neuroscience and neuromodulation research, especially for epilepsy-related pathological conditions.

## Key Results
- High Efficiency: Achieves a 100% escape success rate with a mean of only 1.0 magnetic pulse per intervention, minimizing off-target effects.
- Extreme Robustness: Maintains a 100% success rate under severe pathological conditions with time-varying viscosity (simulating cytotoxic edema), where uncontrolled particles become fully trapped (0% success).
- Statistical Significance: Monte Carlo simulations ($N=200$) under normal conditions yield well-separated arrival-time distributions (KS test, $p < 10^{-117}$).

## Repository Structure & Figures
- `Adaptive_Lorentz_Control.py`: Main simulation script.
- `Fig1_Trajectory_Escape_Comparison.png`: Single-trajectory comparison: pathological trapping (uncontrolled) vs. adaptive Lorentz control.
- `Fig2_High_Robustness_ArrivalTime.pdf`: Monte Carlo arrival-time distribution under normal conditions, with statistical comparison against the uncontrolled group.
- `Fig3_Escape_Viscosity_Final.png`: Robustness test under time-varying viscosity (pathological edema). No uncontrolled particles escape; controlled particles retain full success.

## Dependencies & Installation
Python 3.8 or newer is recommended. Install dependencies:
```bash
pip install numpy matplotlib scipy
```

## How to Run
```bash
python Adaptive_Lorentz_Control.py
```
The script runs 200 Monte Carlo trials by default. It may take a few minutes and will generate the result figures automatically.

## Citation
If you use this code or find these results helpful in your research, please cite:
 Fu, W. (2026). Adaptive Lorentz Control: Escaping Pathological Traps via Event-Triggered Magnetic Pulses.

## License
This project is licensed under the MIT License - see the LICENSE file for details.

## Author
Wenkai Fu
Hubei University of Arts and Science
