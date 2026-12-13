from brian2 import *
import matplotlib.pyplot as plt
prefs.codegen.target = "numpy"
np.random.seed(42)

eqs = '''
dv/dt = (v_rest - v)/tau + I_syn/C + sigma * xi / sqrt(tau) : volt
dI_syn/dt = -I_syn / tau_syn : amp
v_rest : volt
tau : second
C : farad
sigma : volt
tau_syn : second
'''

N_E = 64
N_I = 16
N = N_E + N_I

neurons = NeuronGroup(N, eqs, threshold='v > -50*mV', reset='v = -75*mV', method='euler')
neurons.v_rest = -75*mV
neurons.tau = 20*ms
neurons.C = 200*pF
neurons.sigma = 2.0*mV
neurons.tau_syn = 5*ms
neurons.v = "v_rest + rand() * 4*mV"
neurons.I_syn = 0*nA

# Elevated Poisson input rate
N_input = 30
input_spk = PoissonGroup(N_input, rates=20*Hz)

ff_syn = Synapses(input_spk, neurons, on_pre='I_syn += 0.22*nA')
ff_syn.connect(p=0.25)

E = neurons[:N_E]
I = neurons[N_E:]

rec_E = Synapses(E, neurons, on_pre='I_syn += 0.18*nA')
rec_E.connect(p=0.12)

# Sufficient inhibitory weight for network stabilization
rec_I = Synapses(I, neurons, on_pre='I_syn -= 0.45*nA')
rec_I.connect(p=0.3)

spike_mon = SpikeMonitor(neurons)
run(600*ms)

plt.figure(figsize=(10,4))
plt.plot(spike_mon.t/ms, spike_mon.i, '.k', markersize=2)
plt.axhline(y=N_E - 0.5, c='r', ls='--', lw=1, label='E / I boundary')
plt.xlabel("Time (ms)")
plt.ylabel("Neuron index")
plt.title("E–I balanced recurrent network with Poisson feedforward input")
plt.xlim(0, 600)
plt.legend()
plt.tight_layout()
plt.show()
