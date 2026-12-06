import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import ks_2samp
import warnings

# 忽略多余的警告，让控制台更干净
warnings.filterwarnings("ignore", category=UserWarning)

# ===================== 基础物理参数 =====================
D = 0.8
q = 1.0
gamma_base = 0.6  # 基础粘度
m = 1.0
noise_strength = 0.2
dt = 0.01
T_total = 24.0
n_step = int(T_total / dt)
vortex_coeff = 0.8  # 保持强涡旋陷阱


def grad_C(x, y):
    # 顺浓度梯度的力（模拟菲克定律的扩散）
    return np.array([-0.12 * np.exp(-0.12 * x), 0.0])


def E_vortex(x, y):
    # 病理性涡旋电场（导致死锁的元凶）
    return np.array([-vortex_coeff * y, vortex_coeff * x])


def calculate_optimal_pulse(current_v, current_r, current_gamma):
    """
    自适应控制律核心：根据当前状态计算最优磁场、脉冲时间和牵引力
    """
    v_mag = np.linalg.norm(current_v)
    if v_mag < 0.1:
        return 0.0, 0.0, 0.0

    # 目标加速度：克服涡旋向心力 + 克服增加的粘滞阻力
    a_target = 2.0 * vortex_coeff * v_mag + current_gamma * v_mag

    # 根据洛伦兹力 F = qvB 反推磁场
    optimal_B = (m * a_target) / (q * v_mag)

    # 脉冲时间：根据需要的速度改变量
    target_velocity_change = 2.0
    optimal_tau = target_velocity_change / a_target

    # 限制最大值（防止过度刺激）
    optimal_B = min(optimal_B, 2.5)
    optimal_tau = min(optimal_tau, 4.0)

    # 定向电场推力（加入粘度补偿：环境越粘，推力越大）
    optimal_E_boost = 15.0 * (current_gamma / gamma_base)
    return optimal_B, optimal_tau, optimal_E_boost


def simulate_with_dynamic_control(enable_control=True):
    r = np.array([0.2, 0.0])
    v = np.array([0.0, 0.0])
    traj = [r.copy()]

    # 控制状态机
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

        # 【核心修改：时变粘度模型】随时间推进，粘度从 0.6 逐渐增加
        current_gamma = gamma_base + 0.05 * (i * dt)

        # 基础物理力
        F_diff = -D * grad_C(x, y)
        F_elec = q * E_vortex(x, y)
        F_rand = np.random.randn(2) * noise_strength

        # ================= 核心控制逻辑 =================
        if enable_control:
            target_pos = np.array([10.0, 0.0])
            dist_to_target = np.linalg.norm(target_pos - r)

            # 1. 检测是否死锁（历史位移太小）
            if i > 50:
                recent_disp = np.linalg.norm(traj[-1] - traj[-50])
                if recent_disp < 1.0 and np.linalg.norm(v) > 0.2:
                    trapped_counter += 1
                else:
                    trapped_counter = max(0, trapped_counter - 1)

            # 2. 触发条件判断（事件触发 + 速度衰减触发）
            # 因为粘度越来越大，速度会自然衰减，这里非常容易触发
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

            # 3. 状态倒计时
            if in_pulse:
                pulse_timer -= dt
                if pulse_timer <= 0:
                    in_pulse = False
                    current_B = 0.0
                    current_E_boost = 0.0

            if cooldown_timer > 0:
                cooldown_timer -= dt

            # 4. 施加控制力（洛伦兹力 + 矢量牵引力）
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

        # ================= 动力学更新 =================
        F_total = F_diff + F_elec + F_B + F_boost + F_rand

        # 使用动态变化的 current_gamma 计算阻尼
        dvdt = (F_total - current_gamma * v) / m
        v = v + dvdt * dt
        r = r + v * dt
        traj.append(r.copy())

        # ================= 退出条件 =================
        if r[0] > 10.0:
            arrive_time = i * dt
            exit_flag = "success"
            break
        if r[0] < -5.0 or np.linalg.norm(r) > 30.0:
            exit_flag = "out_of_bound"
            break

    return np.array(traj), arrive_time, exit_flag, pulse_count


# ===================== 批量统计部分 =====================
N_runs = 200
success_ctrl = 0
success_noctrl = 0
arrival_times_ctrl = []
arrival_times_noctrl = []
total_pulses = 0

print("开始跑蒙特卡洛模拟 (N=200) - 模拟变粘度病理环境...")
for idx in range(N_runs):
    # 实验组
    _, t_ctrl, flag_ctrl, pulses = simulate_with_dynamic_control(enable_control=True)
    if flag_ctrl == "success":
        success_ctrl += 1
        arrival_times_ctrl.append(t_ctrl)
        total_pulses += pulses

    # 对照组
    _, t_nc, flag_nc, _ = simulate_with_dynamic_control(enable_control=False)
    if flag_nc == "success":
        success_noctrl += 1
        arrival_times_noctrl.append(t_nc)

    if (idx + 1) % 50 == 0:
        print(f"Finished {idx + 1}/{N_runs}")

# 计算统计量
p_ctrl = success_ctrl / N_runs
p_nc = success_noctrl / N_runs
mean_ctrl = np.mean(arrival_times_ctrl) if arrival_times_ctrl else np.nan
mean_nc = np.mean(arrival_times_noctrl) if arrival_times_noctrl else np.nan
avg_pulses = total_pulses / success_ctrl if success_ctrl > 0 else 0

print("\n===== 最终统计结果 =====")
print(
    f"【带控制组】: 成功率 = {p_ctrl * 100:.1f}%, 平均到达时间 = {mean_ctrl:.2f} s, 平均触发脉冲次数 = {avg_pulses:.2f} 次")
print(f"【无控制组】: 成功率 = {p_nc * 100:.1f}%, 平均到达时间 = {mean_nc:.2f} s")

# 【修复报错】统计学检验 (KS Test) 防呆设计
if len(arrival_times_ctrl) > 0 and len(arrival_times_noctrl) > 0:
    stat, p_value = ks_2samp(arrival_times_ctrl, arrival_times_noctrl)
    ks_text = f"KS test: p = {p_value:.1e}, D = {stat:.2f}"
    print(f"\nKolmogorov-Smirnov Test: statistic={stat:.4f}, p-value={p_value:.4e}")
else:
    ks_text = "No control group survived (100% Trapped)"
    print("\n【注意】无控制组全军覆没，无法进行KS检验。")

# ===================== 绘图终极排版 =====================
fig, ax = plt.subplots(figsize=(10, 5.5))

if arrival_times_ctrl:
    ax.hist(arrival_times_ctrl, bins=20, alpha=0.85, color='tab:blue', edgecolor='black',
            label=f"Adaptive Control (Success: {p_ctrl * 100:.1f}%)")
if arrival_times_noctrl:
    ax.hist(arrival_times_noctrl, bins=20, alpha=0.65, color='tab:red', edgecolor='black',
            label=f"No Control (Success: {p_nc * 100:.1f}%)")

# 画均值虚线
if not np.isnan(mean_ctrl):
    ax.axvline(x=mean_ctrl, color='tab:blue', linestyle='dashed', linewidth=1.5,
               label=f"Mean Controlled Time ({mean_ctrl:.2f} s)")
if not np.isnan(mean_nc):
    ax.axvline(x=mean_nc, color='tab:red', linestyle='dashed', linewidth=1.5,
               label=f"Mean Uncontrolled Time ({mean_nc:.2f} s)")

# 画图例前，根据是否有无控制组数据，动态添加图例标签
if arrival_times_ctrl:
    ax.plot([], [], color='tab:blue', alpha=0.85, linewidth=10, label=f"Adaptive Control (Success: {p_ctrl*100:.1f}%)")
    ax.axvline(x=mean_ctrl, color='tab:blue', linestyle='dashed', linewidth=1.5, label=f"Mean Controlled Time ({mean_ctrl:.2f} s)")
    ax.plot([], [], ' ', label=f"Mean pulse count = {avg_pulses:.1f}")

ax.legend(loc='upper right', fontsize=10, framealpha=0.9)

# 动态显示统计结果
ax.text(6.0, 27, ks_text,
        fontsize=11, ha='center', color='#333333',
        bbox=dict(facecolor='white', alpha=0.8, edgecolor='lightgray', boxstyle='round,pad=0.3'))

ax.set_xlabel("Arrival Time (s)", fontsize=12)
ax.set_ylabel("Count (Particles)", fontsize=12)
ax.set_title("Monte Carlo Simulation under Time-Varying Viscosity (Pathological Edema)", fontsize=13)

ax.grid(alpha=0.15, linestyle='--')

# 获取所有的图例句柄和标签，并去重
handles, labels = ax.get_legend_handles_labels()
by_label = dict(zip(labels, handles)) # 字典去重
ax.legend(by_label.values(), by_label.keys(), loc='upper right', fontsize=10, framealpha=0.9)

plt.subplots_adjust(left=0.1, right=0.95, top=0.9, bottom=0.15)

# 保存为 PDF
plt.savefig("Fig2_Escape_Viscosity_Final.pdf", format='pdf', bbox_inches='tight')
plt.show()