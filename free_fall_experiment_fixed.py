import numpy as np
from scipy.stats import linregress
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'WenQuanYi Micro Hei']
plt.rcParams['axes.unicode_minus'] = False

print("=" * 60)
print("自由落体运动重力加速度拟合实验 (修复版)")
print("=" * 60)

g_theory = 9.8
print(f"\n理论重力加速度 g = {g_theory} m/s²")

print("\n" + "-" * 60)
print("1. 数据准备")
print("-" * 60)

# Bug 修复2: 时间单位统一使用秒，而不是毫秒
# 使用0.1秒到1.0秒的时间点（对应原来的100ms到1000ms）
t_ms = np.arange(100, 1001, 100)  # 毫秒（仅用于显示）
t = t_ms / 1000.0  # 转换为秒，这是物理公式中需要的单位
print(f"时间数组 t (s): {t}")

# Bug 修复1: 修正物理公式为正确的 h = 0.5 * g * t^2
h_true = 0.5 * g_theory * t ** 2
print(f"真实位移 h_true (m): {h_true}")

# Bug 修复3: 噪声设置为最大位移的2%，模拟真实实验
np.random.seed(42)
h_max = np.max(h_true)
noise_std = 0.02 * h_max  # 最大位移的2%
print(f"最大位移: {h_max:.3f} m, 噪声标准差: {noise_std:.4f} m")
h_noisy = h_true + np.random.normal(0, noise_std, size=len(t))

print("\n前5组数据:")
print(f"{'时间 t (ms)':<15} {'时间 t (s)':<15} {'位移 h (m)':<15}")
print("-" * 45)
for i in range(5):
    print(f"{t_ms[i]:<15} {t[i]:<15.3f} {h_noisy[i]:<15.4f}")

print("\n" + "-" * 60)
print("2. 线性回归分析")
print("-" * 60)

# Bug 修复4 & 5: 正确的线性化方法
# 自由落体公式: h = 0.5 * g * t^2
# 令 x = t^2, y = h，则 y = (g/2) * x，这是一个线性关系
# 斜率 k = g/2，因此 g = 2 * k

x_linear = t ** 2  # 自变量: t^2
y_linear = h_noisy  # 因变量: h

# Bug 修复4: 正确的自变量/因变量关系 (x=t^2, y=h)
result = linregress(x_linear, y_linear)
slope = result.slope
intercept = result.intercept
r_squared = result.rvalue ** 2
p_value = result.pvalue

print(f"线性化: x = t², y = h")
print(f"拟合公式: h = k * t² + b")
print(f"斜率 slope = {slope:.6f}")
print(f"截距 intercept = {intercept:.6f}")
print(f"相关系数 R² = {r_squared:.6f}")
print(f"p值 p_value = {p_value:.6e}")

# Bug 修复5: 正确的g值计算 (g = 2 * slope)
g_linear = 2 * slope
print(f"\n线性回归得到的重力加速度 g_linear = {g_linear:.2f} m/s²")
print(f"与理论值 9.8 m/s² 的相对误差 = {abs(g_linear - g_theory) / g_theory * 100:.2f}%")

print("\n" + "-" * 60)
print("3. 非线性曲线拟合")
print("-" * 60)

# Bug 修复6: 修正模型函数为正确的 h = 0.5 * g * t^2
def free_fall_model(t, g):
    return 0.5 * g * t ** 2

# Bug 修复7: 设置合理的初始猜测值（接近理论值9.8）
g_initial_guess = 9.8
popt, pcov = curve_fit(free_fall_model, t, h_noisy, p0=[g_initial_guess])
g_curve = popt[0]
perr = np.sqrt(np.diag(pcov))  # 参数的标准差

print(f"初始猜测值 g0 = {g_initial_guess} m/s²")
print(f"曲线拟合得到的重力加速度 g_curve = {g_curve:.2f} ± {perr[0]:.2f} m/s²")
print(f"与理论值 9.8 m/s² 的相对误差 = {abs(g_curve - g_theory) / g_theory * 100:.2f}%")

print("\n" + "-" * 60)
print("4. 数据可视化")
print("-" * 60)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# Bug 修复8: 修正坐标轴，时间t在x轴，位移h在y轴（符合工程惯例）
# 左图: h-t 散点图和线性拟合（基于t^2的线性化）
ax1.scatter(t, h_noisy, color='blue', label='实验数据', s=50, zorder=3)
# 线性拟合曲线
h_fit_linear = slope * x_linear + intercept
ax1.plot(t, h_fit_linear, 'g--', linewidth=2, label=f'线性拟合 (R²={r_squared:.4f})')
# 理论曲线
t_smooth = np.linspace(0, 1.1, 100)
h_theory_curve = 0.5 * g_theory * t_smooth ** 2
ax1.plot(t_smooth, h_theory_curve, 'r-', linewidth=1.5, alpha=0.7, label='理论曲线')
ax1.set_xlabel('时间 t (s)')
ax1.set_ylabel('位移 h (m)')
ax1.set_title('线性拟合结果 (h vs t)')
ax1.legend()
ax1.grid(True, alpha=0.3)
ax1.set_xlim(0, 1.1)
ax1.set_ylim(0, 6)

# 右图: h-t^2 图，展示线性关系
ax2.scatter(t**2, h_noisy, color='red', label='实验数据', s=50, zorder=3)
# 线性拟合直线
x_smooth = np.linspace(0, 1.2, 100)
h_fit_line = slope * x_smooth + intercept
ax2.plot(x_smooth, h_fit_line, 'b-', linewidth=2, label=f'线性拟合: h={slope:.3f}t²+{intercept:.4f}')
ax2.set_xlabel('时间平方 t² (s²)')
ax2.set_ylabel('位移 h (m)')
ax2.set_title('线性化拟合 (h vs t²)')
ax2.legend()
ax2.grid(True, alpha=0.3)
ax2.set_xlim(0, 1.1)
ax2.set_ylim(0, 6)

plt.tight_layout()
plt.savefig('free_fall_fit_fixed.png', dpi=150, bbox_inches='tight')
print("图片已保存为 free_fall_fit_fixed.png")

print("\n" + "=" * 60)
print("实验总结")
print("=" * 60)
print(f"理论重力加速度: {g_theory} m/s²")
print(f"线性回归得到:   {g_linear:.2f} m/s² (误差: {abs(g_linear - g_theory) / g_theory * 100:.2f}%)")
print(f"曲线拟合得到:   {g_curve:.2f} m/s² (误差: {abs(g_curve - g_theory) / g_theory * 100:.2f}%)")
print(f"线性回归 R²:    {r_squared:.6f}")
print("\n关键结论:")
print("1. 修正后的物理公式 h = ½gt² 符合真实物理规律")
print("2. 统一使用国际单位制（秒、米）")
print("3. 线性化方法: 令 x=t², y=h，则斜率 k=g/2")
print("4. 噪声设置为最大位移的2%，符合真实实验条件")
print("5. 两种拟合方法都得到接近理论值9.8 m/s²的结果")
print("=" * 60)

plt.show()
