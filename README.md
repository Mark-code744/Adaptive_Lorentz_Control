# Digital Micro-Brain: Adaptive Lorentz Control & Closed-Loop Neuromodulation

## Overview
This repository contains the simulation code and results for an independent computational neuroscience project. The work progresses from single-neuron chaotic dynamics to micro-scale particle escape (Langevin-Lorentz), then scales up to a macro-scale E/I balanced network (Brian2), and finally implements an event-triggered closed-loop intervention with a Fail-Safe recovery buffer. 

## Repository Structure & Figures

### 🧠 00. Single Neuron Dynamics (Theoretical Background)
*   `Fig0_Single_Neuron_Chaos_Dynamics.png`: HR model showing the transition from chaotic to bursting firing under autaptic feedback and electromagnetic intervention.

### 🔬 Experiment 1: Micro-scale Particle Escape (Langevin & Lorentz)
*   `Exp1_Adaptive_Lorentz_Control.py`: Simulation of neurotransmitter escape using coupled Fick's law and Lorentz force.
*   `Fig1_Exp1_Trajectory_Escape_Comparison.png`: Trajectory comparison between uncontrolled trapping and adaptive escape.
*   `Fig2_Exp1_Escape_Viscosity_Final.pdf`: Monte Carlo histogram demonstrating 100% success under time-varying viscosity (edema).
*   `Fig3_Exp1_Normal_ArrivalTime_Distribution.png`: Normal state Monte Carlo arrival time distribution.

### 🌐 Experiment 2: Macro-scale E/I Balanced Network (Brian2)
*   `Exp2_EI_Balance_Network.py`: Brian2 simulation of an 80-neuron E/I balanced network with Poisson feedforward input.
*   `Fig4_Exp2_Raster_Plot.png`: Raster plot showing healthy asynchronous irregular firing (CV of ISI ≈ 1.0).

### 🛡️ Experiment 3: Event-triggered Safe Intervention (Fail-Safe Override)
*   `Exp3_FailSafe_Override.py`: Closed-loop controller with human override and exponential-decay buffer.
*   `Fig5_Exp3_Safe_Intervention_FailSafe.png`: Parameter sweep showing state-dependent buffer dynamics across different excitability levels.

## Dependencies & Installation
Python 3.8+ is recommended. Install dependencies:
```bash
pip install numpy<2.0 scipy matplotlib brian2
