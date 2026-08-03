"""Check MOT_THST_EXPO against the measured PWM -> RPM curve.

ArduPilot model: thrust = (1-expo)*x + expo*x^2, where x is the normalised
actuator position between MOT_SPIN_MIN and MOT_SPIN_MAX.
Physics: thrust ~ RPM^2.  So a correct expo makes (RPM/RPMmax)^2 match the model.
"""
import sys
from collections import defaultdict

import numpy as np
from pymavlink import DFReader

sys.stdout.reconfigure(encoding="utf-8")
PATH = r"C:\Users\alu\Desktop\300kg飞机\00000091.BIN"
PWM_MIN, PWM_MAX = 1100.0, 1940.0
SPIN_MIN, SPIN_MAX = 0.15, 0.85

r = DFReader.DFReader_binary(PATH)
rc_t, rc_c = [], defaultdict(list)
esc_t, esc_rpm = defaultdict(list), defaultdict(list)
while True:
    m = r.recv_match(blocking=False, type=["RCOU", "ESC"])
    if m is None:
        break
    if m.get_type() == "RCOU":
        rc_t.append(m.TimeUS / 1e6)
        for c in range(1, 9):
            rc_c[c].append(getattr(m, f"C{c}", np.nan))
    else:
        i = int(m.Instance)
        esc_t[i].append(m.TimeUS / 1e6)
        esc_rpm[i].append(m.RPM)

rc_t = np.asarray(rc_t)
tu = np.arange(3220, 4640, 0.1)

print("=" * 78)
print("【PWM -> 转速 实测曲线】(悬停附近 ±大机动区间)")
print("=" * 78)
all_x, all_rpm = [], []
for c in range(1, 9):
    i = c - 1
    if i not in esc_t:
        continue
    pwm = np.interp(tu, rc_t, np.asarray(rc_c[c], dtype=float))
    rpm = np.interp(tu, np.asarray(esc_t[i]), np.asarray(esc_rpm[i], dtype=float))
    ok = (pwm > 1200) & (rpm > 500)
    x = ((pwm[ok] - PWM_MIN) / (PWM_MAX - PWM_MIN) - SPIN_MIN) / (SPIN_MAX - SPIN_MIN)
    all_x.append(x); all_rpm.append(rpm[ok])
x = np.concatenate(all_x); rpm = np.concatenate(all_rpm)

# bin and fit
bins = np.linspace(x.min(), x.max(), 12)
idx = np.digitize(x, bins)
bx, br = [], []
for b in range(1, len(bins)):
    s = idx == b
    if s.sum() < 50:
        continue
    bx.append(np.mean(x[s])); br.append(np.mean(rpm[s]))
bx, br = np.array(bx), np.array(br)
for a, c in zip(bx, br):
    print(f"  x={a:5.3f}  (PWM≈{PWM_MIN + (SPIN_MIN + a*(SPIN_MAX-SPIN_MIN))*(PWM_MAX-PWM_MIN):6.0f})  "
          f"RPM={c:6.0f}")

# linear fit RPM = k*x + b, then extrapolate to x=1
k, b0 = np.polyfit(bx, br, 1)
rpm_max = k * 1.0 + b0
rpm_hover = np.interp(0.33, bx, br) if bx.min() < 0.33 < bx.max() else np.median(rpm)
print(f"\n  线性拟合 RPM = {k:.0f}*x + {b0:.0f}   =>  x=1(满油门) 外推 RPM ≈ {rpm_max:.0f}")
print(f"  悬停 RPM ≈ {np.median(rpm):.0f}  =>  推重比 T/W ≈ (RPMmax/RPMhover)^2 = "
      f"{(rpm_max/np.median(rpm))**2:.2f}")

# find expo that best linearises thrust
print("\n" + "=" * 78)
print("【MOT_THST_EXPO 拟合】")
print("=" * 78)
thrust_meas = (br / rpm_max) ** 2
best, best_err = None, 1e9
for expo in np.linspace(0.0, 1.0, 101):
    model = (1 - expo) * bx + expo * bx ** 2
    err = np.sqrt(np.mean((model - thrust_meas) ** 2))
    if err < best_err:
        best, best_err = expo, err
print(f"  实测推力(由 RPM^2 推算) 与 ArduPilot 模型最佳匹配 expo = {best:.2f}  (RMS 误差 {best_err:.4f})")
print(f"  当前设置 MOT_THST_EXPO = 0.30")
cur = 0.7 * bx + 0.3 * bx ** 2
print(f"  当前 expo=0.30 模型 RMS 误差 = {np.sqrt(np.mean((cur - thrust_meas)**2)):.4f}")
print("\n  对照表  x(执行器)   实测推力占比   expo=0.30 模型   最佳 expo 模型")
for a, tm in zip(bx, thrust_meas):
    print(f"          {a:5.3f}        {tm:6.3f}        {0.7*a+0.3*a*a:6.3f}         "
          f"{(1-best)*a+best*a*a:6.3f}")
