"""Flight 3: zoomed windows + motor/ESC balance + actuator lag."""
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
OUT.mkdir(exist_ok=True)
D = np.load(BASE / "_flight3.npz")

WINDOWS = [
    (3240, 3300, "起飞后 打杆机动"),
    (3705, 3735, "Loiter 松杆大幅摆动"),
    (4495, 4525, "Loiter 松杆大幅摆动2"),
    (4560, 4600, "后期 Loiter"),
]


def m(prefix, a, b):
    t = D[f"{prefix}_t"]
    return (t >= a) & (t <= b)


def plot_window(a, b, title, fname):
    fig, ax = plt.subplots(5, 1, figsize=(16, 13), sharex=True)
    k = m("ATT", a, b)
    ax[0].plot(D["ATT_t"][k], D["ATT_DesRoll"][k], "-o", ms=2, lw=1, label="期望 Roll")
    ax[0].plot(D["ATT_t"][k], D["ATT_Roll"][k], "-o", ms=2, lw=1, label="实际 Roll")
    ax[0].set_ylabel("Roll (deg)"); ax[0].legend(); ax[0].grid(alpha=.3)
    ax[1].plot(D["ATT_t"][k], D["ATT_DesPitch"][k], "-o", ms=2, lw=1, label="期望 Pitch")
    ax[1].plot(D["ATT_t"][k], D["ATT_Pitch"][k], "-o", ms=2, lw=1, label="实际 Pitch")
    ax[1].set_ylabel("Pitch (deg)"); ax[1].legend(); ax[1].grid(alpha=.3)
    k = m("RATE", a, b)
    ax[2].plot(D["RATE_t"][k], D["RATE_RDes"][k], "-o", ms=2, lw=1, label="期望角速度 R")
    ax[2].plot(D["RATE_t"][k], D["RATE_R"][k], "-o", ms=2, lw=1, label="实际角速度 R")
    ax[2].set_ylabel("Roll rate (deg/s)"); ax[2].legend(); ax[2].grid(alpha=.3)
    k = m("RCIN", a, b)
    ax[3].plot(D["RCIN_t"][k], D["RCIN_C1"][k], "-o", ms=2, lw=1, label="RC Roll")
    ax[3].plot(D["RCIN_t"][k], D["RCIN_C2"][k], "-o", ms=2, lw=1, label="RC Pitch")
    ax[3].plot(D["RCIN_t"][k], D["RCIN_C4"][k], "-", lw=0.8, label="RC Yaw")
    ax[3].set_ylabel("RC in (us)"); ax[3].legend(); ax[3].grid(alpha=.3)
    k = m("PIDR", a, b)
    ax[4].plot(D["PIDR_t"][k], D["PIDR_P"][k], lw=1, label="P")
    ax[4].plot(D["PIDR_t"][k], D["PIDR_I"][k], lw=1, label="I")
    ax[4].plot(D["PIDR_t"][k], D["PIDR_D"][k], lw=1, label="D")
    ax[4].set_ylabel("Roll rate PID 分量"); ax[4].set_xlabel("时间 (s)")
    ax[4].legend(); ax[4].grid(alpha=.3)
    fig.suptitle(f"{title}  [{a}-{b}s]", fontsize=14)
    fig.tight_layout(); fig.savefig(OUT / fname, dpi=100); plt.close(fig)


def stick_activity():
    """Quantify pilot stick activity: how much of the flight is aggressive input."""
    t, c1, c2 = D["RCIN_t"], D["RCIN_C1"], D["RCIN_C2"]
    m1, m2 = np.median(c1), np.median(c2)
    d1, d2 = np.abs(c1 - m1), np.abs(c2 - m2)
    print("=" * 80)
    print("【飞手输入统计】")
    print("=" * 80)
    for nm, d in [("Roll 杆", d1), ("Pitch 杆", d2)]:
        print(f"  {nm}: 中位偏移={np.median(d):5.0f}us  p95={np.percentile(d,95):5.0f}us  max={np.max(d):5.0f}us")
        print(f"      >100us(明显打杆) 占比 {np.mean(d>100)*100:5.1f}%   "
              f">300us(大杆) 占比 {np.mean(d>300)*100:5.1f}%   >380us(满杆) 占比 {np.mean(d>380)*100:5.1f}%")
    dt = np.median(np.diff(t))
    rate1 = np.abs(np.diff(c1)) / dt
    print(f"  Roll 杆速率: p95={np.percentile(rate1,95):.0f} us/s  max={np.max(rate1):.0f} us/s")
    # count full-deflection reversals
    sgn = np.sign(c1 - m1)
    big = d1 > 300
    rev = 0
    last = 0
    for i in range(len(c1)):
        if big[i] and sgn[i] != last:
            rev += 1
            last = sgn[i]
    print(f"  大杆换向次数: {rev} 次 / {t[-1]-t[0]:.0f}s  =>  平均每 {(t[-1]-t[0])/max(rev,1):.1f}s 一次")


def actuator_lag():
    """Cross-correlation lag between desired and actual roll rate."""
    print("\n" + "=" * 80)
    print("【控制响应延迟】(期望角速度 -> 实际角速度 互相关)")
    print("=" * 80)
    for nm, kd, ka in [("Roll", "RATE_RDes", "RATE_R"), ("Pitch", "RATE_PDes", "RATE_P"),
                       ("Yaw", "RATE_YDes", "RATE_Y")]:
        t = D["RATE_t"]
        sel = (t > 3210) & (t < 4650)
        ts, des, act = t[sel], D[kd][sel], D[ka][sel]
        fs = 1 / np.median(np.diff(ts))
        tu = np.arange(ts[0], ts[-1], 1 / fs)
        du = np.interp(tu, ts, des) - np.mean(des)
        au = np.interp(tu, ts, act) - np.mean(act)
        n = int(fs * 1.5)
        lags = np.arange(-n, n + 1)
        cc = np.array([np.corrcoef(du[max(0, -l):len(du) - max(0, l)],
                                   au[max(0, l):len(au) - max(0, -l)])[0, 1] for l in lags])
        best = lags[np.nanargmax(cc)]
        print(f"  {nm}: 最佳延迟 {best/fs*1000:+.0f} ms  相关系数 {np.nanmax(cc):.3f}  "
              f"(采样 {fs:.0f} Hz)")


def motor_balance():
    print("\n" + "=" * 80)
    print("【12 电机输出平衡 (DodecaHexa, FRAME_CLASS=12)】")
    print("=" * 80)
    fly = (D["RCOU_t"] > 3220) & (D["RCOU_t"] < 4640)
    vals = []
    for i in range(1, 9):
        c = D[f"RCOU_C{i}"][fly]
        vals.append((i, np.nanmean(c), np.nanstd(c)))
    avg = np.mean([v[1] for v in vals])
    for i, mn, sd in vals:
        print(f"  M{i:2d}: mean={mn:7.1f} ({mn-avg:+6.1f} 相对均值)  std={sd:5.1f}")
    print(f"  注: RCOU 只记录 8 通道, M9-M12 在 RCO2 中")


def main():
    stick_activity()
    actuator_lag()
    motor_balance()
    for i, (a, b, title) in enumerate(WINDOWS):
        plot_window(a, b, title, f"zoom_{i}_{a}.png")
    print(f"\n图表: {OUT}")


if __name__ == "__main__":
    main()
