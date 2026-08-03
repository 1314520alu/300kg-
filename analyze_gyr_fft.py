"""用 GYR 原始陀螺日志做震动频谱（适配 INS_RAW_LOG_OPT 开启的固件）。

用法:
    python analyze_gyr_fft.py "2026-08-03 第六次试飞.bin"
    python analyze_gyr_fft.py 日志.bin --t0 360 --t1 420
"""
import argparse
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pymavlink import DFReader

sys.stdout.reconfigure(encoding="utf-8")
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

BASE = Path(r"C:\Users\alu\Desktop\300kg飞机")
OUT = BASE / "charts_vibration"


def welch(t_us, x, nper=2048):
    """t_us in microseconds, x in rad/s -> PSD in (deg/s)^2/Hz"""
    if len(x) < nper:
        return None, None, None
    dt = np.median(np.diff(t_us)) * 1e-6
    fs = 1.0 / dt
    # 均匀重采样
    t0, t1 = t_us[0], t_us[-1]
    tu = np.arange(t0, t1, dt * 1e6)
    xu = np.interp(tu, t_us, x)
    xu = np.degrees(xu - np.mean(xu))
    win = np.hanning(nper)
    acc, n = None, 0
    for i in range(0, len(xu) - nper + 1, nper // 2):
        s = xu[i:i + nper]
        sp = np.abs(np.fft.rfft(s * win)) ** 2 / (np.sum(win ** 2) * fs)
        acc = sp if acc is None else acc + sp
        n += 1
    if acc is None:
        return None, None, fs
    return np.fft.rfftfreq(nper, 1 / fs), acc / n, fs


def load_gyr(path, t0, t1):
    """Load GYR in [t0,t1] seconds (TimeUS based)."""
    r = DFReader.DFReader_binary(str(path))
    data = defaultdict(lambda: {"t": [], "x": [], "y": [], "z": []})
    esc = defaultdict(list)
    parm = {}
    rcin = {"t": [], "c1": [], "c2": []}
    while True:
        m = r.recv_match(blocking=False)
        if m is None:
            break
        typ = m.get_type()
        if typ == "PARM" and m.Name not in parm:
            parm[m.Name] = m.Value
        elif typ == "GYR":
            ts = m.TimeUS / 1e6
            if ts < t0 or ts > t1:
                continue
            i = int(m.I)
            data[i]["t"].append(m.SampleUS)
            data[i]["x"].append(m.GyrX)
            data[i]["y"].append(m.GyrY)
            data[i]["z"].append(m.GyrZ)
        elif typ == "ESC":
            ts = m.TimeUS / 1e6
            if t0 <= ts <= t1:
                esc[int(m.Instance)].append(m.RPM)
        elif typ == "RCIN":
            ts = m.TimeUS / 1e6
            if t0 <= ts <= t1:
                rcin["t"].append(ts)
                rcin["c1"].append(m.C1)
                rcin["c2"].append(m.C2)
    out = {}
    for i, d in data.items():
        out[i] = {k: np.asarray(v, dtype=float) for k, v in d.items()}
    return out, esc, parm, rcin


def find_hover_window(path):
    """Find a long hands-off hover near start of flight after arm."""
    r = DFReader.DFReader_binary(str(path))
    rcin_t, c1, c2 = [], [], []
    rcou_t, rc1 = [], []
    while True:
        m = r.recv_match(type=["RCIN", "RCOU"], blocking=False)
        if m is None:
            break
        if m.get_type() == "RCIN":
            rcin_t.append(m.TimeUS / 1e6)
            c1.append(m.C1); c2.append(m.C2)
        else:
            rcou_t.append(m.TimeUS / 1e6)
            rc1.append(m.C1)
    rcin_t, c1, c2 = map(np.asarray, (rcin_t, c1, c2))
    rcou_t, rc1 = map(np.asarray, (rcou_t, rc1))
    fly = rc1 > 1200
    if fly.sum() < 50:
        return 360.0, 420.0
    a, b = rcou_t[fly][0] + 10, rcou_t[fly][-1] - 10
    s = (rcin_t >= a) & (rcin_t <= b)
    med1, med2 = np.median(c1[s]), np.median(c2[s])
    quiet = s & (np.abs(c1 - med1) < 30) & (np.abs(c2 - med2) < 30)
    # longest run
    best = (a, min(a + 60, b))
    start = None
    t = rcin_t
    for i in range(len(t)):
        if quiet[i] and start is None:
            start = t[i]
        elif (not quiet[i]) and start is not None:
            if t[i] - start > best[1] - best[0]:
                best = (start + 1, t[i])
            start = None
    if start is not None and t[-1] - start > best[1] - best[0]:
        best = (start + 1, t[-1])
    # clamp length 40-90s
    if best[1] - best[0] > 90:
        best = (best[0], best[0] + 90)
    return best


def band_energy(fr, psd, f0, bw=2.0):
    m = (fr >= f0 - bw) & (fr <= f0 + bw)
    if not m.any():
        return 0.0
    integ = getattr(np, "trapezoid", None) or np.trapz
    return float(integ(psd[m], fr[m]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log", nargs="?", default=None)
    ap.add_argument("--t0", type=float, default=None)
    ap.add_argument("--t1", type=float, default=None)
    args = ap.parse_args()

    if args.log is None:
        path = next(BASE.glob("*第六*.bin"))
    else:
        path = Path(args.log)
    OUT.mkdir(exist_ok=True)

    if args.t0 is None:
        t0, t1 = find_hover_window(path)
    else:
        t0, t1 = args.t0, args.t1

    print("=" * 72)
    print(f"GYR 频谱分析  {path.name}")
    print(f"窗口 {t0:.1f} ~ {t1:.1f} s  ({t1-t0:.0f}s)")
    print("=" * 72)

    print("加载 GYR...")
    gyr, esc, parm, rcin = load_gyr(path, t0, t1)
    print(f"  INS_RAW_LOG_OPT={parm.get('INS_RAW_LOG_OPT')}  "
          f"INS_HNTCH_ENABLE={parm.get('INS_HNTCH_ENABLE')}  "
          f"INS_GYRO_FILTER={parm.get('INS_GYRO_FILTER')}")
    for i in sorted(gyr):
        print(f"  GYR I={i}: n={len(gyr[i]['t'])}")

    # 转速基频
    all_rpm = []
    for i, rpms in esc.items():
        if rpms:
            all_rpm.extend(rpms)
    if all_rpm:
        mean_rpm = float(np.mean([r for r in all_rpm if r > 100]))
        f1, f2 = mean_rpm / 60.0, mean_rpm / 30.0
    else:
        mean_rpm, f1, f2 = np.nan, 18.8, 37.6
    print(f"  悬停转速≈{mean_rpm:.0f} RPM  →  f1={f1:.2f} Hz  f2={f2:.2f} Hz")

    # 判定 pre/post：能量更高者为滤波前
    labels = {}
    energies = {}
    for i in sorted(gyr):
        fr, psd, fs = welch(gyr[i]["t"], gyr[i]["x"])
        if fr is None:
            continue
        integ = getattr(np, "trapezoid", None) or np.trapz
        energies[i] = float(integ(psd[fr > 5], fr[fr > 5])) if (fr > 5).any() else 0
        print(f"  I={i}: fs≈{fs:.0f} Hz  GyrX>5Hz 能量={energies[i]:.4g}")
    if len(energies) >= 2:
        pre_i = max(energies, key=energies.get)
        post_i = min(energies, key=energies.get)
        labels[pre_i] = "滤波前 (pre)"
        labels[post_i] = "滤波后 (post)"
    else:
        for i in gyr:
            labels[i] = f"I={i}"

    # 频谱图：三轴 × 各实例
    fig, axes = plt.subplots(3, 1, figsize=(12, 11), sharex=True)
    axis_keys = [("x", "GyrX / Roll"), ("y", "GyrY / Pitch"), ("z", "GyrZ / Yaw")]
    colors = {0: "#1f77b4", 3: "#d62728", 1: "#ff7f0e", 2: "#2ca02c"}
    peaks = {}

    for ax, (key, title) in zip(axes, axis_keys):
        for i in sorted(gyr):
            fr, psd, fs = welch(gyr[i]["t"], gyr[i][key])
            if fr is None:
                continue
            lim = min(200.0, fr[-1])
            ok = (fr > 0.5) & (fr <= lim)
            ax.semilogy(fr[ok], psd[ok], lw=1.2, color=colors.get(i, "gray"),
                        label=f"{labels.get(i, f'I={i}')}  fs≈{fs:.0f}Hz")
            band = (fr > 8) & (fr <= lim)
            if band.any():
                ip = np.argmax(psd[band])
                fpk = float(fr[band][ip])
                peaks[(i, key)] = fpk
                if i == list(sorted(gyr.keys()))[0]:
                    ax.axvline(fpk, color="gray", ls="--", lw=0.8, alpha=0.6)
        ax.axvline(f1, color="purple", ls=":", lw=1.4, label=f"f1={f1:.1f}Hz")
        ax.axvline(f2, color="brown", ls=":", lw=1.4, label=f"f2={f2:.1f}Hz")
        ax.set_ylabel("PSD (deg/s)²/Hz")
        ax.set_title(f"{title}  [{t0:.0f}-{t1:.0f}s]")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)
        ax.set_xlim(0, 100)

        # 打印 f1/f2 带能量
        for i in sorted(gyr):
            fr, psd, fs = welch(gyr[i]["t"], gyr[i][key])
            if fr is None:
                continue
            e1, e2 = band_energy(fr, psd, f1), band_energy(fr, psd, f2)
            integ = getattr(np, "trapezoid", None) or np.trapz
            eall = float(integ(psd[fr > 5], fr[fr > 5])) if (fr > 5).any() else 1
            print(f"  {title} {labels.get(i,i)}: 主峰≈{peaks.get((i,key),np.nan):.1f}Hz  "
                  f"f1带{e1/eall*100:.1f}%  f2带{e2/eall*100:.1f}%")

    axes[-1].set_xlabel("频率 (Hz)")
    fig.suptitle(f"GYR 震动频谱 · {path.name}\n"
                 f"(INS_RAW_LOG_OPT={parm.get('INS_RAW_LOG_OPT')}, "
                 f"HNTCH={'开' if parm.get('INS_HNTCH_ENABLE') else '关'})",
                 fontsize=13)
    fig.tight_layout()
    p1 = OUT / "gyr_spectrum.png"
    fig.savefig(p1, dpi=120)
    plt.close(fig)
    print(f"\n已保存: {p1}")

    # 单独一张：滤波前 vs 后 对比（只画 GyrX，0-80Hz）
    if len(gyr) >= 2:
        fig, ax = plt.subplots(figsize=(12, 5))
        for i in sorted(gyr):
            fr, psd, fs = welch(gyr[i]["t"], gyr[i]["x"])
            ok = (fr > 0.5) & (fr <= 80)
            ax.semilogy(fr[ok], psd[ok], lw=1.5, label=labels.get(i, f"I={i}"))
        ax.axvline(f1, color="purple", ls=":", lw=1.3, label=f"f1={f1:.1f}")
        ax.axvline(f2, color="brown", ls=":", lw=1.3, label=f"f2={f2:.1f}")
        ax.set_xlabel("频率 (Hz)"); ax.set_ylabel("PSD (deg/s)²/Hz")
        ax.set_title(f"GyrX 滤波前/后对比  [{t0:.0f}-{t1:.0f}s]")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend()
        fig.tight_layout()
        p2 = OUT / "gyr_pre_post.png"
        fig.savefig(p2, dpi=120)
        plt.close(fig)
        print(f"已保存: {p2}")

    print("\n说明: I=0 与 I=3 对应 INS_RAW_LOG_OPT=9 的主陀螺滤波前/后；")
    print("      能量更高的一路标为滤波前。陷波生效时，滤波后在 f1/f2 处应明显更低。")


if __name__ == "__main__":
    main()
