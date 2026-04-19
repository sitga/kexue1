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

t_ms = np.arange(100, 1001, 100)
t = t_ms / 1000.0
print(f"时间数组 t (ms): {t_ms}")
print(f"转换为秒 t (s): {t}")

h_true = 0.5 * g_theory * t ** 2
print(f"真实位移 h_true (m): {np.round(h_true, 4)}")

np.random.seed(42)
noise_std = 0.02 * np.max(h_true)
h_noisy = h_true + np.random.normal(0, noise_std, size=len(t))

print(f"\n噪声标准差: {noise_std:.4f} m (最大位移的2%)")

print("\n前5组数据:")
print(f"{'时间 t (s)':<15} {'位移 h (m)':<15}")
print("-" * 30)
for i in range(5):
    print(f"{t[i]:<15.3f} {h_noisy[i]:<15.4f}")

print("\n" + "-" * 60)
print("2. 线性回归分析 (h = ½ g t², 以 t² 为自变量)")
print("-" * 60)

t_squared = t ** 2
result = linregress(t_squared, h_noisy)
slope = result.slope
intercept = result.intercept
r_squared = result.rvalue ** 2
p_value = result.pvalue

print(f"斜率 slope = {slope:.6f}")
print(f"截距 intercept = {intercept:.6f}")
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

g_initial_guess = 9.8
popt, pcov = curve_fit(free_fall_model, t, h_noisy, p0=[g_initial_guess])
g_curve = popt[0]

print(f"初始猜测值 g0 = {g_initial_guess} m/s²")
print(f"曲线拟合得到的重力加速度 g_curve = {g_curve:.4f} m/s²")
print(f"与理论值 9.8 m/s² 的相对误差 = {abs(g_curve - g_theory) / g_theory * 100:.2f}%")

print("\n" + "-" * 60)
print("4. 数据可视化")
print("-" * 60)

fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(14, 12))

ax1.scatter(t, h_noisy, color='blue', label='实验数据', s=50)
t_smooth = np.linspace(t.min(), t.max(), 100)
h_fit_curve = free_fall_model(t_smooth, g_curve)
ax1.plot(t_smooth, h_fit_curve, 'r-', linewidth=2, label='拟合曲线')
ax1.set_xlabel('时间 t (s)')
ax1.set_ylabel('位移 h (m)')
ax1.set_title('位移-时间关系 (非线性拟合)')
ax1.legend()
ax1.grid(True, alpha=0.3)

ax2.scatter(t_squared, h_noisy, color='green', label='实验数据', s=50)
t_squared_smooth = t_smooth ** 2
h_fit_linear = slope * t_squared_smooth + intercept
ax2.plot(t_squared_smooth, h_fit_linear, 'b--', linewidth=2, label='线性拟合')
ax2.set_xlabel('t² (s²)')
ax2.set_ylabel('位移 h (m)')
ax2.set_title('线性化拟合 (h vs t²)')
ax2.legend()
ax2.grid(True, alpha=0.3)

residuals_linear = h_noisy - (slope * t_squared + intercept)
ax3.scatter(t_squared, residuals_linear, color='purple', s=50)
ax3.axhline(y=0, color='r', linestyle='--')
ax3.set_xlabel('t² (s²)')
ax3.set_ylabel('残差 (m)')
ax3.set_title('线性拟合残差图')
ax3.grid(True, alpha=0.3)

residuals_curve = h_noisy - free_fall_model(t, g_curve)
ax4.scatter(t, residuals_curve, color='orange', s=50)
ax4.axhline(y=0, color='r', linestyle='--')
ax4.set_xlabel('时间 t (s)')
ax4.set_ylabel('残差 (m)')
ax4.set_title('非线性拟合残差图')
ax4.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('free_fall_fit.png', dpi=150, bbox_inches='tight')
print("图片已保存为 free_fall_fit.png")

print("\n" + "=" * 60)
print("实验结果对比")
print("=" * 60)
print(f"{'方法':<15} {'g值(m/s²)':<15} {'相对误差':<15} {'R²':<15}")
print("-" * 60)
print(f"{'理论值':<15} {g_theory:<15.4f} {'0%':<15} {'1.000000':<15}")
print(f"{'线性回归':<15} {g_linear:<15.4f} {abs(g_linear - g_theory) / g_theory * 100:<14.2f}% {r_squared:<15.6f}")
print(f"{'非线性拟合':<15} {g_curve:<15.4f} {abs(g_curve - g_theory) / g_theory * 100:<14.2f}% {'N/A':<15}")

print("\n" + "=" * 60)
print("Bug修复总结")
print("=" * 60)
print("修复的Bug列表:")
print("1. 时间单位转换: 将毫秒转换为秒 (t = t_ms / 1000)")
print("2. 物理公式修正: h = ½ g t² (原代码错误地使用了 h = 2 g t²)")
print("3. 噪声设置修正: 使用最大位移的2% (原代码使用固定标准差10，导致噪声淹没信号)")
print("4. 线性化修正: 使用 t² 作为自变量，建立正确的线性关系")
print("5. 回归顺序修正: linregress(t², h) 而非 linregress(h, t)")
print("6. g值计算修正: g = 2 * slope (原代码除以2，方向相反)")
print("7. 非线性拟合模型修正: 使用正确的自由落体公式")
print("8. 可视化修正: 坐标轴交换x轴为时间，y轴为位移，符合工程惯例")

print("\n方法对比:")
print("线性回归优点: 计算简单稳定，结果可靠，有R²评估拟合优度")
print("线性回归缺点: 需要预先知道函数形式，需要线性化变换")
print("非线性拟合优点: 直接拟合原始函数形式")
print("非线性拟合缺点: 需要合适的初始猜测值，可能不收敛")
print("=" * 60)

plt.show()
