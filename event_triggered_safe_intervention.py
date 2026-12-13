from brian2 import *
prefs.codegen.target = "numpy"

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Global network parameters
N_E = 64
N_I = 16
N = N_E + N_I

tau_m = 20*ms
v_rest = -70*mV
v_thresh = -52*mV   # Spiking threshold
v_reset = -65*mV

tau_e = 5*ms
tau_i = 5*ms

# Synaptic conductance weights
g_ee = 0.05 * nS
g_ei = 0.6 * nS
g_ie = 1.2 * nS
g_ii = 1.0 * nS

E_e = 0*mV
E_i = -80*mV

rate_threshold = 15 * Hz
tau_buffer = 600*ms
stim_amp = -150 * pA   # Negative current = hyperpolarizing inhibitory input
override_time = 1200*ms
sim_duration = 2000*ms


def run_simulation(enable_buffer: bool):
    start_scope()
    eqs = '''
    dv/dt = (v_rest - v)/tau_m + (g_e*(E_e - v) + g_i*(E_i - v)) / Cm : volt (unless refractory)
    dg_e/dt = -g_e / tau_e : siemens
    dg_i/dt = -g_i / tau_i : siemens
    Cm : farad
    '''
    neurons = NeuronGroup(
        N,
        model=eqs,
        threshold='v>v_thresh',
        reset='v=v_reset',
        refractory=2*ms,
        method='euler'
    )
    neurons.Cm = 200*pF
    neurons.v = v_rest
    neurons.g_e = 0*nS
    neurons.g_i = 0*nS

    exc = neurons[:N_E]
    inh = neurons[N_E:]

    S_ee = Synapses(exc, exc, on_pre='g_e += g_ee')
    S_ee.connect(p=0.3)
    S_ei = Synapses(exc, inh, on_pre='g_e += g_ei')
    S_ei.connect(p=0.3)
    S_ie = Synapses(inh, exc, on_pre='g_i += g_ie')
    S_ie.connect(p=0.3)
    S_ii = Synapses(inh, inh, on_pre='g_i += g_ii')
    S_ii.connect(p=0.3)

    # External Poisson feed‑forward input to drive network activity
    poisson_input = PoissonGroup(N_E, rates=150*Hz)
    S_input = Synapses(poisson_input, exc, on_pre='g_e += 2.5*nS')
    S_input.connect(j='i')

    spike_mon = SpikeMonitor(neurons)
    rate_mon = PopulationRateMonitor(neurons)

    human_override = False
    buffer_current = 0 * amp

    t_arr = []
    rate_arr = []
    stim_signal_arr = []
    buffer_arr = []

    dt_step = 5 * ms
    net = Network(neurons, S_ee, S_ei, S_ie, S_ii, poisson_input, S_input, spike_mon, rate_mon)

    t = 0 * ms
    while t < sim_duration:
        net.run(dt_step)
        t += dt_step

        current_rate = rate_mon.rate[-1] if len(rate_mon.rate) > 0 else 0 * Hz

        if t >= override_time and not human_override:
            human_override = True

        stim_current = 0 * amp
        if not human_override:
            stim_current = stim_amp if current_rate > rate_threshold else 0*amp

        if enable_buffer:
            if not human_override:
                buffer_current = stim_current
            else:
                buffer_current = buffer_current * np.exp(-dt_step / tau_buffer)
        else:
            buffer_current = 0*amp if human_override else stim_current

        neurons.v += (stim_current + buffer_current) * dt_step / neurons.Cm

        t_arr.append(t / ms)
        rate_arr.append(current_rate / Hz)
        stim_signal_arr.append(stim_current / pA)
        buffer_arr.append(buffer_current / pA)

    print(f"    Total spike count: {len(spike_mon.t)}")
    return (
        np.array(t_arr),
        np.array(rate_arr),
        np.array(stim_signal_arr),
        np.array(buffer_arr),
        spike_mon,
        rate_mon
    )


print("Running simulation WITHOUT fail‑safe buffer ...")
t_nobuf, rate_nobuf, stim_nobuf, buf_nobuf, spikes_nobuf, rmon_nobuf = run_simulation(enable_buffer=False)

print("Running simulation WITH fail‑safe exponential‑decay buffer ...")
t_buf, rate_buf, stim_buf, buf_buf, spikes_buf, rmon_buf = run_simulation(enable_buffer=True)

fig, axes = plt.subplots(3, 2, figsize=(14, 9), sharex=True)

ax0 = axes[0, 0]
ax0.plot(spikes_nobuf.t / ms, spikes_nobuf.i, '.k', markersize=2)
ax0.axvline(x=override_time / ms, color='red', linestyle='--', label="Human Override")
ax0.set_title("Without Fail‑Safe Buffer | Raster Plot")
ax0.set_ylabel("Neuron index")
ax0.legend()

ax1 = axes[1, 0]
ax1.plot(t_nobuf, rate_nobuf, color='darkblue')
ax1.axvline(x=override_time / ms, color='red', linestyle='--')
ax1.set_ylabel("Firing Rate (Hz)")

ax2 = axes[2, 0]
ax2.plot(t_nobuf, stim_nobuf, label="Stim current", color="#1f77b4")
ax2.plot(t_nobuf, buf_nobuf, label="Buffer current", color="#ff7f0e", linestyle="--")
ax2.axvline(x=override_time / ms, color='red', linestyle='--')
ax2.set_ylabel("Current (pA)")
ax2.set_xlabel("Time (ms)")
ax2.legend()

ax3 = axes[0, 1]
ax3.plot(spikes_buf.t / ms, spikes_buf.i, '.k', markersize=2)
ax3.axvline(x=override_time / ms, color='red', linestyle='--', label="Human Override")
ax3.set_title("With Exponential‑Decay Fail‑Safe Buffer | Raster Plot")
ax3.legend()

ax4 = axes[1, 1]
ax4.plot(t_buf, rate_buf, color='darkblue')
ax4.axvline(x=override_time / ms, color='red', linestyle='--')

ax5 = axes[2, 1]
ax5.plot(t_buf, stim_buf, label="Stim current", color="#1f77b4")
ax5.plot(t_buf, buf_buf, label="Buffer current", color="#ff7f0e", linestyle="--")
ax5.axvline(x=override_time / ms, color='red', linestyle='--')
ax5.set_xlabel("Time (ms)")
ax5.legend()

plt.tight_layout()
plt.savefig("Fig4_Safe_Intervention_FailSafe.png", dpi=300, bbox_inches="tight")
plt.close(fig)
print("✅ Figure saved: Fig4_Safe_Intervention_FailSafe.png")
