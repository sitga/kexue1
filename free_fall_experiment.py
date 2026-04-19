import numpy as np
from scipy.stats import linregress
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'WenQuanYi Micro Hei']
plt.rcParams['axes.unicode_minus'] = False

print("=" * 60)
print("自由落体运动重力加速度拟合实验")
print("=" * 60)

g_theory = 9.8
print(f"\n理论重力加速度 g = {g_theory} m/s²")

print("\n" + "-" * 60)
print("1. 数据准备")
print("-" * 60)

t = np.arange(0.1, 1.1, 0.1)
print(f"时间数组 t (s): {t}")

h_true = 0.5 * g_theory * t ** 2
print(f"真实位移 h_true (m): {h_true}")

np.random.seed(42)
noise_level = 0.02 * np.max(h_true)
h_noisy = h_true + np.random.normal(0, noise_level, size=len(t))

print(f"\n噪声标准差: {noise_level:.4f} m (最大位移的2%)")

print("\n实验数据:")
print(f"{'时间 t (s)':<15} {'位移 h (m)':<15}")
print("-" * 30)
for i in range(len(t)):
    print(f"{t[i]:<15.2f} {h_noisy[i]:<15.4f}")

print("\n" + "-" * 60)
print("2. 线性回归分析 (线性化方法)")
print("-" * 60)

t_squared = t ** 2
result = linregress(t_squared, h_noisy)
slope = result.slope
intercept = result.intercept
r_squared = result.rvalue ** 2
p_value = result.pvalue

print(f"线性化关系: h = k·t² (其中 k = ½g)")
print(f"斜率 k = {slope:.6f} m/s²")
print(f"截距 intercept = {intercept:.6f} m")
print(f"相关系数 R² = {r_squared:.6f}")
print(f"p值 p_value = {p_value:.6e}")

g_linear = 2 * slope
print(f"\n线性回归得到的重力加速度 g_linear = {g_linear:.4f} m/s²")
print(f"与理论值 9.8 m/s² 的相对误差 = {abs(g_linear - g_theory) / g_theory * 100:.2f}%")

print("\n" + "-" * 60)
print("3. 非线性曲线拟合")
print("-" * 60)

def free_fall_model(t, g):
    return 0.5 * g * t ** 2

g_initial_guess = 10.0
popt, pcov = curve_fit(free_fall_model, t, h_noisy, p0=[g_initial_guess])
g_curve = popt[0]
perr = np.sqrt(np.diag(pcov))[0]

print(f"初始猜测值 g0 = {g_initial_guess} m/s²")
print(f"曲线拟合得到的重力加速度 g_curve = {g_curve:.4f} ± {perr:.4f} m/s²")
print(f"与理论值 9.8 m/s² 的相对误差 = {abs(g_curve - g_theory) / g_theory * 100:.2f}%")

h_fit = free_fall_model(t, g_curve)
ss_res = np.sum((h_noisy - h_fit) ** 2)
ss_tot = np.sum((h_noisy - np.mean(h_noisy)) ** 2)
r_squared_curve = 1 - (ss_res / ss_tot)
print(f"非线性拟合 R² = {r_squared_curve:.6f}")

print("\n" + "-" * 60)
print("4. 数据可视化")
print("-" * 60)

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

ax1 = axes[0]
ax1.scatter(t, h_noisy, color='blue', label='实验数据', s=60, zorder=5)
t_smooth = np.linspace(0, 1.1, 100)
h_theory_smooth = 0.5 * g_theory * t_smooth ** 2
h_linear_smooth = slope * t_smooth ** 2 + intercept
ax1.plot(t_smooth, h_theory_smooth, 'g--', linewidth=2, label=f'理论曲线 (g={g_theory} m/s²)')
ax1.plot(t_smooth, h_linear_smooth, 'r-', linewidth=2, label=f'线性拟合 (g={g_linear:.2f} m/s²)')
ax1.set_xlabel('时间 t (s)', fontsize=12)
ax1.set_ylabel('位移 h (m)', fontsize=12)
ax1.set_title('位移-时间曲线', fontsize=14)
ax1.legend(fontsize=10)
ax1.grid(True, alpha=0.3)
ax1.set_xlim(0, 1.1)
ax1.set_ylim(0, None)

ax2 = axes[1]
ax2.scatter(t_squared, h_noisy, color='blue', label='实验数据', s=60, zorder=5)
t2_smooth = np.linspace(0, 1.2, 100)
h_linear_fit = slope * t2_smooth + intercept
ax2.plot(t2_smooth, h_linear_fit, 'r-', linewidth=2, label=f'线性拟合 (R²={r_squared:.4f})')
ax2.set_xlabel('t² (s²)', fontsize=12)
ax2.set_ylabel('位移 h (m)', fontsize=12)
ax2.set_title('线性化分析 (h vs t²)', fontsize=14)
ax2.legend(fontsize=10)
ax2.grid(True, alpha=0.3)

ax3 = axes[2]
ax3.scatter(t, h_noisy, color='blue', label='实验数据', s=60, zorder=5)
h_curve_smooth = free_fall_model(t_smooth, g_curve)
ax3.plot(t_smooth, h_curve_smooth, 'purple', linewidth=2, label=f'非线性拟合 (g={g_curve:.2f} m/s²)')
ax3.set_xlabel('时间 t (s)', fontsize=12)
ax3.set_ylabel('位移 h (m)', fontsize=12)
ax3.set_title('非线性曲线拟合', fontsize=14)
ax3.legend(fontsize=10)
ax3.grid(True, alpha=0.3)
ax3.set_xlim(0, 1.1)
ax3.set_ylim(0, None)

plt.tight_layout()
plt.savefig('free_fall_fit.png', dpi=150, bbox_inches='tight')
print("图片已保存为 free_fall_fit.png")

print("\n" + "=" * 60)
print("修复前后对比")
print("=" * 60)
print(f"\n{'指标':<25} {'修复前':<20} {'修复后':<20}")
print("-" * 65)
print(f"{'时间单位':<25} {'毫秒 (错误)':<20} {'秒 (正确)':<20}")
print(f"{'位移公式':<25} {'h=2gt² (错误)':<20} {'h=½gt² (正确)':<20}")
print(f"{'噪声设置':<25} {'固定10m (不合理)':<20} {'最大位移2% (合理)':<20}")
print(f"{'线性回归R²':<25} {'负数 (无效)':<20} {f'{r_squared:.4f} (有效)':<20}")
print(f"{'线性拟合g值':<25} {'离谱 (数量级错误)':<20} {f'{g_linear:.4f} m/s²':<20}")
print(f"{'非线性拟合g值':<25} {'负数/离谱':<20} {f'{g_curve:.4f} m/s²':<20}")
print(f"{'坐标轴方向':<25} {'颠倒 (h为横轴)':<20} {'正确 (t为横轴)':<20}")

print("\n" + "=" * 60)
print("实验总结")
print("=" * 60)
print(f"\n理论重力加速度: {g_theory} m/s²")
print(f"线性回归得到: {g_linear:.4f} m/s² (相对误差: {abs(g_linear - g_theory) / g_theory * 100:.2f}%)")
print(f"曲线拟合得到: {g_curve:.4f} m/s² (相对误差: {abs(g_curve - g_theory) / g_theory * 100:.2f}%)")

print("\n关键结论:")
print("1. 两种方法得到的g值均接近理论值9.8 m/s²，验证了修复的正确性")
print("2. 线性化方法通过对t²-h进行线性回归，简单直观，计算效率高")
print("3. 非线性拟合直接拟合原始数据，更符合物理模型，可给出参数不确定度")
print("4. 两种方法各有优势，实际应用中可相互验证")
print("=" * 60)

plt.show()
