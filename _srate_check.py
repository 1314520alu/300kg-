"""按 ArduPilot 官方方法确定 SMAX：读 PIDx.SRate 实测分布。

官方说法：SMAX 应设在"实际峰值 slew rate 之上或略高"，且不超过执行机构
最大 slew rate 的 25%。设太低会导致响应迟钝（增益最多被砍到 10%）。
"""
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
D = np.load(r"C:\Users\alu\Desktop\300kg飞机\_flight3.npz")
A, B = 3220.0, 4640.0

print("=" * 78)
print("【PIDx.SRate 实测分布】(第三次飞行，SMAX 当前=0 未启用)")
print("=" * 78)
print(f"{'轴':6s} {'中位':>8s} {'p90':>8s} {'p95':>8s} {'p99':>8s} {'max':>9s}")
print("-" * 78)
res = {}
for nm, key in [("Roll", "PIDR"), ("Pitch", "PIDP"), ("Yaw", "PIDY")]:
    t = D[f"{key}_t"]
    s = (t >= A) & (t <= B)
    sr = D[f"{key}_SRate"][s]
    sr = sr[np.isfinite(sr)]
    if sr.size == 0:
        print(f"  {nm}: 无 SRate 数据")
        continue
    res[nm] = sr
    print(f"{nm:6s} {np.median(sr):8.1f} {np.percentile(sr,90):8.1f} {np.percentile(sr,95):8.1f} "
          f"{np.percentile(sr,99):8.1f} {np.max(sr):9.1f}")

print()
print("=" * 78)
print("【如果按我原来建议的 SMAX=25 会怎样】")
print("=" * 78)
for nm, sr in res.items():
    for smax in (25, 50, 80, 120):
        frac = np.mean(sr > smax) * 100
        tag = ""
        if frac > 20:
            tag = "  <== 增益被频繁削减，飞机会明显发飘/迟钝"
        elif frac > 5:
            tag = "  <== 偏低"
        elif frac < 0.5:
            tag = "  (基本不触发，等于没开)"
        print(f"  {nm:6s} SMAX={smax:4d}: 超限占比 {frac:5.1f}%{tag}")
    print()

print("=" * 78)
print("【官方判据】")
print("=" * 78)
print("  ArduPilot 文档: SMAX 应设在实际峰值 slew rate '之上或略高'，")
print("                  理想情况下只在运行中偶尔触发，不应频繁触发。")
print("  开发者原话:     SMAX=50 飞手就能察觉影响；30 左右还能飞；10 太软(增益被砍 80%)。")
print("  增益最多被砍到标称值的 10%，触发情况记录在 PIDx.Dmod。")
print()
for nm, sr in res.items():
    rec = np.percentile(sr, 99)
    print(f"  {nm:6s} 实测 p99 = {rec:6.1f}  ->  安全起点 SMAX ≈ {max(50, np.ceil(rec/10)*10):.0f}")

print()
print("=" * 78)
print("【但是：当前噪声水平下不该开 SMAX】")
print("=" * 78)
for nm, key in [("Roll", "PIDR"), ("Pitch", "PIDP")]:
    t = D[f"{key}_t"]
    s = (t >= A) & (t <= B)
    P, Dd = D[f"{key}_P"][s], D[f"{key}_D"][s]
    print(f"  {nm}: D项std/P项std = {np.nanstd(Dd)/np.nanstd(P):.2f}  "
          f"(D 项 std={np.nanstd(Dd):.4f})")
print("  SRate 衡量的正是 P+D 输出的变化率，而现在 D 项 79%/56% 的能量是噪声。")
print("  也就是说当前的 SRate 主要由噪声撑起来，此时开 SMAX = 让噪声去随机削减")
print("  你的 P 和 D 增益（最多砍到 10%），540kg 的机器上这是真实风险。")
print("  正确顺序：先开陷波把噪声压下去 -> 重新看 SRate -> 再决定要不要开 SMAX。")
