import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import ks_2samp
import warnings

# Suppress redundant warnings for cleaner console output
warnings.filterwarnings("ignore", category=UserWarning)

# ===================== Fundamental Physical Parameters =====================
D = 0.8
q = 1.0
gamma_base = 0.6    # Baseline viscosity
m = 1.0
noise_strength = 0.2
dt = 0.01
T_total = 24.0
n_step = int(T_total / dt)
vortex_coeff = 0.8  # Strong pathological vortex trap


def grad_C(x, y):
    # Force driven by concentration gradient (Fick's law for diffusion)
    return np.array([-0.12 * np.exp(-0.12 * x), 0.0])


def E_vortex(x, y):
    # Pathological vortex electric field that causes particle dead‑lock
    return np.array([-vortex_coeff * y, vortex_coeff * x])


def calculate_optimal_pulse(current_v, current_r, current_gamma):
    """
    Core adaptive control law: compute optimal magnetic field, pulse duration and driving force
    """
    v_mag = np.linalg.norm(current_v)
    if v_mag < 0.1:
        return 0.0, 0.0, 0.0

    # Target acceleration: overcome vortex centripetal force & elevated viscous drag
    a_target = 2.0 * vortex_coeff * v_mag + current_gamma * v_mag

    # Derive magnetic field magnitude from Lorentz force F = qvB
    optimal_B = (m * a_target) / (q * v_mag)

    # Pulse duration derived from required velocity increment
    target_velocity_change = 2.0
    optimal_tau = target_velocity_change / a_target

    # Upper bounds to avoid over‑stimulation
    optimal_B = min(optimal_B, 2.5)
    optimal_tau = min(optimal_tau, 4.0)

    # Directed electric boost with viscosity compensation: stronger thrust in more viscous environments
    optimal_E_boost = 15.0 * (current_gamma / gamma_base)
    return optimal_B, optimal_tau, optimal_E_boost


def simulate_with_dynamic_control(enable_control=True):
    r = np.array([0.2, 0.0])
    v = np.array([0.0, 0.0])
    traj = [r.copy()]

    # Control finite‑state machine
    trapped_counter = 0
    in_pulse = False
    pulse_timer = 0.0
    cooldown_timer = 0.0
    current_B = 0.0
    current_E_boost = 0.0

    arrive_time = None
    exit_flag = None
    pulse_count = 0

    for i in range(n_step):
        x, y = r
        vx, vy = v

        # Core modification: time‑dependent viscosity simulating pathological edema
        current_gamma = gamma_base + 0.05 * (i * dt)

        # Base physical forces
        F_diff = -D * grad_C(x, y)
        F_elec = q * E_vortex(x, y)
        F_rand = np.random.randn(2) * noise_strength

        # ================= Control Logic =================
        if enable_control:
            target_pos = np.array([10.0, 0.0])
            dist_to_target = np.linalg.norm(target_pos - r)

            # 1. Dead‑lock detection from recent displacement
            if i > 50:
                recent_disp = np.linalg.norm(traj[-1] - traj[-50])
                if recent_disp < 1.0 and np.linalg.norm(v) > 0.2:
                    trapped_counter += 1
                else:
                    trapped_counter = max(0, trapped_counter - 1)

            # 2. Trigger condition: event‑based dead‑lock or velocity decay
            is_slowing_down = np.linalg.norm(v) < 0.5 and dist_to_target > 1.0

            if (trapped_counter > 20 or is_slowing_down) and not in_pulse and cooldown_timer <= 0.0:
                best_B, best_tau, best_E = calculate_optimal_pulse(v, r, current_gamma)
                if best_B > 0 and best_tau > 0:
                    in_pulse = True
                    pulse_timer = best_tau
                    current_B = best_B
                    current_E_boost = best_E
                    trapped_counter = 0
                    pulse_count += 1
                    cooldown_timer = 0.3

            # 3. Countdown timers for pulse and cooldown
            if in_pulse:
                pulse_timer -= dt
                if pulse_timer <= 0:
                    in_pulse = False
                    current_B = 0.0
                    current_E_boost = 0.0

            if cooldown_timer > 0:
                cooldown_timer -= dt

            # 4. Apply Lorentz force and directional boost during active pulse
            if in_pulse:
                F_B = np.array([q * current_B * vy, -q * current_B * vx])
                unit_vector = (target_pos - r) / dist_to_target if dist_to_target > 0.1 else np.array([1.0, 0.0])
                F_boost = current_E_boost * unit_vector
            else:
                F_B = np.array([0.0, 0.0])
                F_boost = np.array([0.0, 0.0])
        else:
            F_B = np.array([0.0, 0.0])
            F_boost = np.array([0.0, 0.0])

        # ================= Dynamics Update =================
        F_total = F_diff + F_elec + F_B + F_boost + F_rand
        dvdt = (F_total - current_gamma * v) / m
        v = v + dvdt * dt
        r = r + v * dt
        traj.append(r.copy())

        # ================= Termination Conditions =================
        if r[0] > 10.0:
            arrive_time = i * dt
            exit_flag = "success"
            break
        if r[0] < -5.0 or np.linalg.norm(r) > 30.0:
            exit_flag = "out_of_bound"
            break

    return np.array(traj), arrive_time, exit_flag, pulse_count


# ===================== Monte‑Carlo Batch Simulation =====================
N_runs = 200
success_ctrl = 0
success_noctrl = 0
arrival_times_ctrl = []
arrival_times_noctrl = []
total_pulses = 0

print("Starting Monte‑Carlo simulation (N=200) — time‑varying viscosity pathological environment...")
for idx in range(N_runs):
    # Controlled group
    _, t_ctrl, flag_ctrl, pulses = simulate_with_dynamic_control(enable_control=True)
    if flag_ctrl == "success":
        success_ctrl += 1
        arrival_times_ctrl.append(t_ctrl)
        total_pulses += pulses

    # Uncontrolled baseline group
    _, t_nc, flag_nc, _ = simulate_with_dynamic_control(enable_control=False)
    if flag_nc == "success":
        success_noctrl += 1
        arrival_times_noctrl.append(t_nc)

    if (idx + 1) % 50 == 0:
        print(f"Finished {idx + 1}/{N_runs}")

# Compute summary statistics
p_ctrl = success_ctrl / N_runs
p_nc = success_noctrl / N_runs
mean_ctrl = np.mean(arrival_times_ctrl) if arrival_times_ctrl else np.nan
mean_nc = np.mean(arrival_times_noctrl) if arrival_times_noctrl else np.nan
avg_pulses = total_pulses / success_ctrl if success_ctrl > 0 else 0

print("\n===== Final Simulation Statistics =====")
print(f"[Controlled Group]: Success rate = {p_ctrl * 100:.1f}%, Mean arrival time = {mean_ctrl:.2f} s, Mean pulse count = {avg_pulses:.2f}")
print(f"[Uncontrolled Group]: Success rate = {p_nc * 100:.1f}%, Mean arrival time = {mean_nc:.2f} s")

# Kolmogorov‑Smirnov test with safety guard
if len(arrival_times_ctrl) > 0 and len(arrival_times_noctrl) > 0:
    stat, p_value = ks_2samp(arrival_times_ctrl, arrival_times_noctrl)
    ks_text = f"KS test: p = {p_value:.1e}, D = {stat:.2f}"
    print(f"\nKolmogorov‑Smirnov Test: statistic={stat:.4f}, p‑value={p_value:.4e}")
else:
    ks_text = "No particles succeeded in uncontrolled group (100% trapped), KS test skipped."
    print("\n[Notice]: Uncontrolled group is fully trapped; KS test cannot be performed.")

# ===================== Figure Plotting =====================
fig, ax = plt.subplots(figsize=(10, 5.5))

if arrival_times_ctrl:
    ax.hist(arrival_times_ctrl, bins=20, alpha=0.85, color='tab:blue', edgecolor='black',
            label=f"Adaptive Control (Success: {p_ctrl * 100:.1f}%)")
if arrival_times_noctrl:
    ax.hist(arrival_times_noctrl, bins=20, alpha=0.65, color='tab:red', edgecolor='black',
            label=f"No Control (Success: {p_nc * 100:.1f}%)")

# Plot vertical mean lines
if not np.isnan(mean_ctrl):
    ax.axvline(x=mean_ctrl, color='tab:blue', linestyle='dashed', linewidth=1.5,
               label=f"Mean Controlled Time ({mean_ctrl:.2f} s)")
if not np.isnan(mean_nc):
    ax.axvline(x=mean_nc, color='tab:red', linestyle='dashed', linewidth=1.5,
               label=f"Mean Uncontrolled Time ({mean_nc:.2f} s)")

# Text box for KS‑test result
ax.text(6.0, 27, ks_text,
        fontsize=11, ha='center', color='#333333',
        bbox=dict(facecolor='white', alpha=0.8, edgecolor='lightgray', boxstyle='round,pad=0.3'))

ax.set_xlabel("Arrival Time (s)", fontsize=12)
ax.set_ylabel("Count (Particles)", fontsize=12)
ax.set_title("Monte Carlo Simulation under Time‑Varying Viscosity (Pathological Edema)", fontsize=13)
ax.grid(alpha=0.15, linestyle='--')

# Deduplicate legend entries
handles, labels = ax.get_legend_handles_labels()
by_label = dict(zip(labels, handles))
ax.legend(by_label.values(), by_label.keys(), loc='upper right', fontsize=10, framealpha=0.9)

plt.subplots_adjust(left=0.1, right=0.95, top=0.9, bottom=0.15)
plt.savefig("Fig2_Escape_Viscosity_Final.png", format='png', bbox_inches='tight')
plt.show()
