"""Motor actuator dynamics: transfer function PWM command -> measured RPM."""
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pymavlink import DFReader

sys.stdout.reconfigure(encoding="utf-8")
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

PATH = r"C:\Users\alu\Desktop\300kg飞机\00000091.BIN"
OUT = r"C:\Users\alu\Desktop\300kg飞机\charts_flight3\motor_tf.png"
FS = 10.0
A, B = 3220.0, 4640.0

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
tu = np.arange(A, B, 1 / FS)


def tf(u, y, nper=512):
    win = np.hanning(nper)
    Pyu = np.zeros(nper // 2 + 1, dtype=complex)
    Puu = np.zeros(nper // 2 + 1)
    Pyy = np.zeros(nper // 2 + 1)
    for i in range(0, len(u) - nper + 1, nper // 2):
        U = np.fft.rfft((u[i:i + nper] - u[i:i + nper].mean()) * win)
        Y = np.fft.rfft((y[i:i + nper] - y[i:i + nper].mean()) * win)
        Pyu += Y * np.conj(U); Puu += np.abs(U) ** 2; Pyy += np.abs(Y) ** 2
    H = Pyu / np.maximum(Puu, 1e-12)
    coh = np.abs(Pyu) ** 2 / np.maximum(Puu * Pyy, 1e-12)
    return np.fft.rfftfreq(nper, 1 / FS), H, coh


print("=" * 78)
print("【电机执行机构频率响应  PWM 指令 -> 实测转速 (RPM/us)】")
print("=" * 78)
fig, ax = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
taus = []
for c in range(1, 9):
    i = c - 1
    if i not in esc_t:
        continue
    u = np.interp(tu, rc_t, np.asarray(rc_c[c], dtype=float))
    y = np.interp(tu, np.asarray(esc_t[i]), np.asarray(esc_rpm[i], dtype=float))
    f, H, coh = tf(u, y)
    ok = (f > 0.05) & (f < 4.0) & (coh > 0.3)
    if ok.sum() < 5:
        continue
    mag = np.abs(H)
    lf = (f > 0.05) & (f < 0.25) & (coh > 0.3)
    K = np.median(mag[lf]) if lf.any() else np.nan
    # fit first-order lag on magnitude
    fit = (f > 0.1) & (f < 3.0) & (coh > 0.3)
    taus_try = np.linspace(0.02, 1.0, 500)
    errs = [np.mean((np.log(K / np.sqrt(1 + (2 * np.pi * f[fit] * t) ** 2)) - np.log(mag[fit])) ** 2)
            for t in taus_try]
    tau = taus_try[int(np.argmin(errs))]
    taus.append(tau)
    f3 = 1 / (2 * np.pi * tau)
    print(f"  M{c}: 低频增益 {K:.2f} RPM/us   一阶时间常数 τ={tau*1000:4.0f} ms   "
          f"带宽 {f3:.2f} Hz   0.5Hz 处衰减 {20*np.log10(1/np.sqrt(1+(2*np.pi*0.5*tau)**2)):+.1f} dB")
    ax[0].semilogx(f[ok], 20 * np.log10(mag[ok]), lw=1, label=f"M{c}")
    ax[1].semilogx(f[ok], np.degrees(np.unwrap(np.angle(H)))[ok], lw=1, label=f"M{c}")

print(f"\n  => 电机一阶时间常数中位 τ = {np.median(taus)*1000:.0f} ms，带宽 {1/(2*np.pi*np.median(taus)):.2f} Hz")
t = np.median(taus)
for fq in (0.3, 0.5, 0.8, 1.0):
    print(f"     {fq:.1f} Hz: 幅值 {20*np.log10(1/np.sqrt(1+(2*np.pi*fq*t)**2)):+5.1f} dB, "
          f"相位 {-np.degrees(np.arctan(2*np.pi*fq*t)):+.0f}°")

ax[0].set_ylabel("幅值 (dB, RPM/us)"); ax[0].grid(alpha=.3, which="both"); ax[0].legend(fontsize=8, ncol=4)
ax[0].set_title("电机 PWM 指令 -> 转速  频率响应")
ax[1].set_ylabel("相位 (deg)"); ax[1].set_xlabel("频率 (Hz)"); ax[1].grid(alpha=.3, which="both")
fig.tight_layout(); fig.savefig(OUT, dpi=110)
print(f"\n图表: {OUT}")
