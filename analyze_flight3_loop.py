"""Flight 3: separate angle-loop vs rate-loop frequency response, and per-epoch resonance."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

BASE = Path(r"C:\Users\alu\Desktop\300kg飞机")
OUT = BASE / "charts_flight3"
D = np.load(BASE / "_flight3.npz")
FS = 10.0


def tf(u, y, fs=FS, nper=512):
    step = nper // 2
    win = np.hanning(nper)
    Pyu = np.zeros(nper // 2 + 1, dtype=complex)
    Puu = np.zeros(nper // 2 + 1)
    Pyy = np.zeros(nper // 2 + 1)
    for i in range(0, len(u) - nper + 1, step):
        U = np.fft.rfft((u[i:i + nper] - u[i:i + nper].mean()) * win)
        Y = np.fft.rfft((y[i:i + nper] - y[i:i + nper].mean()) * win)
        Pyu += Y * np.conj(U); Puu += np.abs(U) ** 2; Pyy += np.abs(Y) ** 2
    H = Pyu / np.maximum(Puu, 1e-12)
    coh = np.abs(Pyu) ** 2 / np.maximum(Puu * Pyy, 1e-12)
    return np.fft.rfftfreq(nper, 1 / fs), H, coh


def grab(pre, key, a, b):
    t = D[f"{pre}_t"]
    s = (t >= a) & (t <= b)
    tu = np.arange(a, b, 1 / FS)
    return tu, np.interp(tu, t[s], D[key][s])


def report(name, pre, ku, ky, a, b, nper=512, verbose=True):
    _, u = grab(pre, ku, a, b)
    _, y = grab(pre, ky, a, b)
    if len(u) < nper:
        return None
    f, H, coh = tf(u, y, nper=nper)
    ok = (f > 0.06) & (f < 4.5) & (coh > 0.45)
    if ok.sum() < 3:
        return None
    fo, mo = f[ok], 20 * np.log10(np.abs(H[ok]))
    i = int(np.argmax(mo))
    bw = next((fo[j] for j in range(len(fo)) if mo[j] < -3), np.nan)
    if verbose:
        print(f"  {name}: 谐振 {mo[i]:+5.2f} dB @ {fo[i]:.2f} Hz   -3dB 带宽 {bw:.2f} Hz")
    return fo[i], mo[i], bw


A, B = 3220.0, 4640.0
print("=" * 82)
print("【环路分解】角度环 vs 角速度环 (全飞行)")
print("=" * 82)
print("\n角速度环闭环  实际角速度/期望角速度:")
report("Roll rate ", "RATE", "RATE_RDes", "RATE_R", A, B)
report("Pitch rate", "RATE", "RATE_PDes", "RATE_P", A, B)
report("Yaw rate  ", "RATE", "RATE_YDes", "RATE_Y", A, B)

print("\n角度环闭环  实际角度/期望角度:")
report("Roll  ", "ATT", "ATT_DesRoll", "ATT_Roll", A, B)
report("Pitch ", "ATT", "ATT_DesPitch", "ATT_Pitch", A, B)

print("\n串级检查  期望角速度/角度误差 (角度环 P 的实际作用):")
ta = D["ATT_t"]
s = (ta >= A) & (ta <= B)
tu = np.arange(A, B, 1 / FS)
err = np.interp(tu, ta[s], (D["ATT_DesRoll"] - D["ATT_Roll"])[s])
rdes = np.interp(tu, D["RATE_t"][(D["RATE_t"] >= A) & (D["RATE_t"] <= B)],
                 D["RATE_RDes"][(D["RATE_t"] >= A) & (D["RATE_t"] <= B)])
f, H, coh = tf(err, rdes)
ok = (f > 0.06) & (f < 2) & (coh > 0.5)
if ok.any():
    print(f"  低频增益 ≈ {np.abs(H[ok])[0]:.2f} (deg/s per deg)  <= 对应 ATC_ANG_RLL_P")

print()
print("=" * 82)
print("【谐振随 ATC_ANG_RLL_P 的变化】")
print("=" * 82)
EPOCHS = [
    (3220, 3937, "ANG_RLL_P = 3.2"),
    (3940, 4640, "ANG_RLL_P = 3.5"),
]
for a, b, lbl in EPOCHS:
    print(f"\n  --- {lbl}  [{a}-{b}s]")
    report("    Roll 角度环", "ATT", "ATT_DesRoll", "ATT_Roll", a, b, nper=256)
    report("    Roll 角速度环", "RATE", "RATE_RDes", "RATE_R", a, b, nper=256)

print()
print("=" * 82)
print("【等效阻尼比与理论过冲】")
print("=" * 82)
for nm, pre, ku, ky in [("Roll", "ATT", "ATT_DesRoll", "ATT_Roll"),
                        ("Pitch", "ATT", "ATT_DesPitch", "ATT_Pitch")]:
    r = report(nm, pre, ku, ky, A, B, verbose=False)
    if r is None:
        continue
    fr, mr, bw = r
    Mr = 10 ** (mr / 20)
    # Mr = 1/(2*z*sqrt(1-z^2))
    zs = np.linspace(0.05, 0.7, 2000)
    z = zs[np.argmin(np.abs(1 / (2 * zs * np.sqrt(1 - zs ** 2)) - Mr))]
    os_pct = np.exp(-np.pi * z / np.sqrt(1 - z ** 2)) * 100
    wn = 2 * np.pi * fr / np.sqrt(max(1 - 2 * z ** 2, 1e-6))
    print(f"  {nm}: 谐振 {mr:+.2f}dB @ {fr:.2f}Hz  =>  阻尼比 ζ≈{z:.2f}  "
          f"理论阶跃过冲 {os_pct:.0f}%   自然频率 {wn/2/np.pi:.2f} Hz")
    print(f"        目标 ζ=0.6~0.7 (过冲 5~10%)，需要把角度环增益降到约 "
          f"{3.5 * (z / 0.65):.1f} 或把角速度环 D 提高 {0.65 / z:.1f} 倍")

# ---- delay budget
print()
print("=" * 82)
print("【延迟预算 vs 可达带宽】")
print("=" * 82)
tau = 0.20
print(f"  实测执行机构延迟 τ ≈ {tau*1000:.0f} ms")
print(f"  纯延迟在 f 处引入相位滞后 = 360*f*τ 度")
for f_ in (0.3, 0.5, 0.8, 1.0, 1.2):
    print(f"    {f_:.1f} Hz -> {360*f_*tau:.0f}°")
print(f"  留 45° 相位裕度时，角度环交越频率上限 ≈ {45/360/tau:.2f} Hz "
      f"= {2*np.pi*45/360/tau:.1f} rad/s")
print(f"  => ATC_ANG_RLL_P 的物理上限约 {2*np.pi*45/360/tau:.1f}，"
      f"当前 3.5 已接近/超过 -> 谐振不可避免")

# ---- chart
fig, ax = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
for nm, pre, ku, ky in [("Roll 角度环", "ATT", "ATT_DesRoll", "ATT_Roll"),
                        ("Roll 角速度环", "RATE", "RATE_RDes", "RATE_R"),
                        ("Pitch 角度环", "ATT", "ATT_DesPitch", "ATT_Pitch"),
                        ("Pitch 角速度环", "RATE", "RATE_PDes", "RATE_P")]:
    _, u = grab(pre, ku, A, B)
    _, y = grab(pre, ky, A, B)
    f, H, coh = tf(u, y)
    ok = (f > 0.06) & (f < 4.5) & (coh > 0.4)
    ax[0].semilogx(f[ok], 20 * np.log10(np.abs(H[ok])), "-o", ms=3, label=nm)
    ax[1].semilogx(f[ok], np.degrees(np.unwrap(np.angle(H)))[ok], "-o", ms=3, label=nm)
ax[0].axhline(0, color="k", lw=.7); ax[0].axhline(3, color="r", ls="--", lw=.7)
ax[0].set_ylabel("幅值 (dB)"); ax[0].grid(alpha=.3, which="both"); ax[0].legend(fontsize=9)
ax[0].set_title("角度环 / 角速度环 闭环频率响应")
ax[1].axhline(-90, color="r", ls="--", lw=.7)
ax[1].set_ylabel("相位 (deg)"); ax[1].set_xlabel("频率 (Hz)")
ax[1].grid(alpha=.3, which="both"); ax[1].legend(fontsize=9)
fig.tight_layout(); fig.savefig(OUT / "loop_bode.png", dpi=110); plt.close(fig)
print(f"\n图表: {OUT / 'loop_bode.png'}")
