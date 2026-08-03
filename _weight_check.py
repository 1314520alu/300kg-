"""悬停功率反推：核对这次试飞的实际起飞重量。"""
import sys
from collections import defaultdict

import numpy as np
from pymavlink import DFReader

sys.stdout.reconfigure(encoding="utf-8")
PATH = r"C:\Users\alu\Desktop\300kg飞机\00000091.BIN"

# 松杆悬停时段（无飞手输入）
QUIET = [(4314, 4393), (4229, 4250), (4127, 4145), (3919, 3950), (3293, 3333)]

r = DFReader.DFReader_binary(PATH)
cur, volt = defaultdict(list), defaultdict(list)
tt = defaultdict(list)
while True:
    m = r.recv_match(blocking=False, type=["ESC"])
    if m is None:
        break
    i = int(m.Instance)
    tt[i].append(m.TimeUS / 1e6)
    cur[i].append(getattr(m, "Curr", np.nan))
    volt[i].append(getattr(m, "Volt", np.nan))

tot_i, vs = [], []
for i in sorted(tt):
    t = np.asarray(tt[i]); c = np.asarray(cur[i], dtype=float); v = np.asarray(volt[i], dtype=float)
    sel = np.zeros_like(t, dtype=bool)
    for a, b in QUIET:
        sel |= (t >= a) & (t <= b)
    tot_i.append(np.nanmean(c[sel]))
    vs.append(np.nanmean(v[sel]))

I = float(np.nansum(tot_i))
V = float(np.nanmean(vs))
P = I * V
print("=" * 70)
print("【悬停功率反推起飞重量】(取 5 段松杆悬停)")
print("=" * 70)
print(f"  12 个 ESC 电流合计 = {I:.0f} A")
print(f"  ESC 母线电压       = {V:.1f} V")
print(f"  悬停电功率         = {P/1000:.1f} kW")
print()
for w in (300, 400, 540):
    print(f"  若起飞重量 {w} kg  ->  单位功率 {P/w:.0f} W/kg")
print()
print("  参考：这一量级的多旋翼悬停通常 100~180 W/kg")
print("  （极大桨盘、低盘载的重型机可低到 80 W/kg 左右）")
print()
print("=" * 70)
print("【由桨盘理论反推：33kW 能撑多重】")
print("=" * 70)
rho, FM, eta = 1.225, 0.72, 0.88
for Dm in (1.5, 1.8, 2.0, 2.5):
    A = 12 * np.pi * (Dm / 2) ** 2
    Pshaft = P * eta
    # Pshaft*FM = T^1.5 / sqrt(2*rho*A)
    T = (Pshaft * FM * np.sqrt(2 * rho * A)) ** (2 / 3)
    print(f"  桨直径 {Dm:.1f} m ×12 (总桨盘 {A:5.1f} m²)  ->  可悬停重量 ≈ {T/9.81:5.0f} kg")
print()
print("  (假设 桨效率 FM=0.72，电机+ESC 效率 88%)")
print()
print("=" * 70)
print("【另一个独立指标：MOT_THST_HOVER】")
print("=" * 70)
print("  MOT_THST_HOVER = 0.248  ->  悬停只用了约 25% 的可用推力，推重比 ≈ 4")
print("  若整机真为 540 kg，则最大推力需 ≈ 2.1 吨，对多旋翼是不合常理的设计余量。")
