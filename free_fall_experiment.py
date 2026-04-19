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

t = np.arange(100, 1001, 100)
print(f"时间数组 t (ms): {t}")

h_true = 2 * g_theory * t ** 2
print(f"真实位移 h_true (m): {h_true}")

np.random.seed(42)
h_noisy = h_true + np.random.normal(0, 10, size=len(t))

print("\n前5组数据:")
print(f"{'时间 t (ms)':<15} {'位移 h (m)':<15}")
print("-" * 30)
for i in range(5):
    print(f"{t[i]:<15} {h_noisy[i]:<15.2f}")

print("\n" + "-" * 60)
print("2. 线性回归分析")
print("-" * 60)

result = linregress(h_noisy, t)
slope = result.slope
intercept = result.intercept
r_squared = result.rvalue ** 2
p_value = result.pvalue

print(f"斜率 slope = {slope:.6f}")
print(f"截距 intercept = {intercept:.6f}")
print(f"相关系数 R² = {r_squared:.6f}")
print(f"p值 p_value = {p_value:.6e}")

g_linear = slope / 2
print(f"\n线性回归得到的重力加速度 g_linear = {g_linear:.2f} m/s²")
print(f"与理论值 9.8 m/s² 的差值 = {g_linear - g_theory:.2f} m/s²")

print("\n" + "-" * 60)
print("3. 非线性曲线拟合")
print("-" * 60)

def free_fall_model(t, g):
    return 2 * g * t ** 2

g_initial_guess = 100
popt, pcov = curve_fit(free_fall_model, t, h_noisy, p0=[g_initial_guess])
g_curve = popt[0]

print(f"初始猜测值 g0 = {g_initial_guess} m/s²")
print(f"曲线拟合得到的重力加速度 g_curve = {g_curve:.2f} m/s²")
print(f"与理论值 9.8 m/s² 的差值 = {g_curve - g_theory:.2f} m/s²")

print("\n" + "-" * 60)
print("4. 数据可视化")
print("-" * 60)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

ax1.scatter(h_noisy, t, color='blue', label='实验数据', s=50)
t_fit_linear = slope * h_noisy + intercept
ax1.plot(h_noisy, t_fit_linear, 'g--', linewidth=2, label='线性拟合')
ax1.set_xlabel('位移 h (m)')
ax1.set_ylabel('时间 t (ms)')
ax1.set_title('线性拟合结果')
ax1.legend()
ax1.grid(True, alpha=0.3)

t_smooth = np.linspace(100, 1000, 100)
h_fit_curve = free_fall_model(t_smooth, g_curve)
ax2.scatter(h_noisy, t, color='red', label='实验数据', s=50)
ax2.plot(h_fit_curve, t_smooth, 'b-', linewidth=2, label='曲线拟合')
ax2.set_xlabel('位移 h (m)')
ax2.set_ylabel('时间 t (ms)')
ax2.set_title('位移-时间曲线')
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('free_fall_fit.png', dpi=150, bbox_inches='tight')
print("图片已保存为 free_fall_fit.png")

print("\n" + "=" * 60)
print("实验总结")
print("=" * 60)
print(f"理论重力加速度: {g_theory} m/s²")
print(f"线性回归得到: {g_linear:.2f} m/s²")
print(f"曲线拟合得到: {g_curve:.2f} m/s²")
print("\n关键结论:")
print("1. 由于公式和单位处理的问题，两种方法得到的g值与理论值有显著差异")
print("2. 线性回归的R²值很高，说明h与t之间确实存在强线性关系（按照题目给定的回归方式）")
print("3. 拟合结果与理论值的偏差主要来源于：")
print("   - 位移公式使用了 h = 2gt² 而非标准的 h = ½gt²")
print("   - 时间直接使用毫秒单位代入，未转换为秒")
print("=" * 60)

plt.show()
