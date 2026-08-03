"""分别绘制：陀螺能量频谱、电机转速与桨叶基频。"""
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
OUT = BASE / "charts_flight3"
OUT.mkdir(exist_ok=True)
BIN = BASE / "00000091.BIN"

# 松杆悬停时段（噪声评估）
QUIET = (4314.0, 4393.0)
# 全飞行段
FLY = (3220.0, 4640.0)


def welch_psd(t, x, nper=None):
    """返回频率(Hz) 与 单边功率谱密度近似值。"""
    m = np.isfinite(x)
    t, x = t[m], x[m]
    if t.size < 64:
        return None, None, None
    fs = 1.0 / np.median(np.diff(t))
    tu = np.arange(t[0], t[-1], 1 / fs)
    xu = np.interp(tu, t, x)
    xu = xu - np.mean(xu)
    if nper is None:
        nper = min(512, len(xu))
    if len(xu) < nper:
        return None, None, fs
    win = np.hanning(nper)
    step = nper // 2
    acc, n = None, 0
    for i in range(0, len(xu) - nper + 1, step):
        s = xu[i:i + nper]
        # 功率谱 (Welch)
        sp = np.abs(np.fft.rfft(s * win)) ** 2 / (np.sum(win ** 2) * fs)
        acc = sp if acc is None else acc + sp
        n += 1
    fr = np.fft.rfftfreq(nper, 1 / fs)
    return fr, acc / n, fs


def load_imu_esc():
    r = DFReader.DFReader_binary(str(BIN))
    imu = defaultdict(lambda: {"t": [], "gx": [], "gy": [], "gz": []})
    esc = defaultdict(lambda: {"t": [], "rpm": []})
    while True:
        m = r.recv_match(blocking=False, type=["IMU", "ESC"])
        if m is None:
            break
        if m.get_type() == "IMU":
            i = int(m.I)
            imu[i]["t"].append(m.TimeUS / 1e6)
            imu[i]["gx"].append(np.degrees(m.GyrX))
            imu[i]["gy"].append(np.degrees(m.GyrY))
            imu[i]["gz"].append(np.degrees(m.GyrZ))
        else:
            i = int(m.Instance)
            esc[i]["t"].append(m.TimeUS / 1e6)
            esc[i]["rpm"].append(m.RPM)
    for i in imu:
        for k in imu[i]:
            imu[i][k] = np.asarray(imu[i][k], dtype=float)
    for i in esc:
        for k in esc[i]:
            esc[i][k] = np.asarray(esc[i][k], dtype=float)
    return imu, esc


def plot_spectrum(imu):
    a, b = QUIET
    fig, axes = plt.subplots(3, 1, figsize=(12, 11), sharex=True)
    titles = [("gx", "Roll 陀螺 GyrX"), ("gy", "Pitch 陀螺 GyrY"), ("gz", "Yaw 陀螺 GyrZ")]
    colors = {0: "#1f77b4", 1: "#ff7f0e", 2: "#2ca02c"}

    peaks = {}
    for ax, (key, title) in zip(axes, titles):
        for i in sorted(imu):
            t = imu[i]["t"]
            s = (t >= a) & (t <= b)
            if s.sum() < 200:
                continue
            fr, psd, fs = welch_psd(t[s], imu[i][key][s], nper=256)
            if fr is None:
                continue
            # 能量谱：用 PSD，纵轴对数
            ax.semilogy(fr, psd, lw=1.3, color=colors.get(i, "gray"),
                        label=f"IMU{i}  fs≈{fs:.0f}Hz")
            # 标主峰（>1 Hz，避开直流）
            band = fr > 1.0
            if band.any():
                ip = np.argmax(psd[band])
                fpk = fr[band][ip]
                peaks[(i, key)] = fpk
                if i == 0:
                    ax.axvline(fpk, color="red", ls="--", lw=1, alpha=0.8)
                    ax.text(fpk, psd[band][ip], f"  {fpk:.2f} Hz", color="red",
                            va="bottom", fontsize=9)

        # 标注 Nyquist
        ax.axvline(12.5, color="gray", ls=":", lw=1, alpha=0.7)
        ax.set_ylabel("功率谱密度\n(deg/s)²/Hz")
        ax.set_title(f"{title}  能量频谱  [松杆悬停 {a:.0f}-{b:.0f}s]")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)
        ax.set_xlim(0, 13)

    axes[-1].set_xlabel("频率 (Hz)")
    axes[-1].text(0.02, 0.05,
                  "注：日志 IMU≈25Hz，Nyquist=12.5Hz。\n"
                  "若真实桨噪 >12.5Hz，图中高峰是混叠假峰，需对照转速基频图。",
                  transform=axes[-1].transAxes, fontsize=9,
                  bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.8))
    fig.suptitle("第三次飞行 · 陀螺能量频谱（松杆悬停）", fontsize=14, y=0.995)
    fig.tight_layout()
    path = OUT / "energy_spectrum.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"已保存: {path}")
    for k, v in peaks.items():
        print(f"  主峰 IMU{k[0]} {k[1]}: {v:.2f} Hz")
    return peaks


def plot_rpm(esc):
    a, b = FLY
    # ---- 图1：转速时间历程 ----
    fig, ax = plt.subplots(figsize=(14, 6))
    for i in sorted(esc):
        t = esc[i]["t"]
        s = (t >= a) & (t <= b) & (esc[i]["rpm"] > 100)
        if s.sum() < 50:
            continue
        ax.plot(t[s], esc[i]["rpm"][s], lw=0.5, alpha=0.7, label=f"ESC{i}")
    ax.axvspan(QUIET[0], QUIET[1], color="green", alpha=0.15, label="松杆悬停段")
    ax.set_xlabel("时间 (s)")
    ax.set_ylabel("转速 (RPM)")
    ax.set_title("第三次飞行 · 12 电机转速时间历程")
    ax.grid(True, alpha=0.3)
    ax.legend(ncol=6, fontsize=8, loc="upper right")
    fig.tight_layout()
    path1 = OUT / "rpm_timeline.png"
    fig.savefig(path1, dpi=120)
    plt.close(fig)
    print(f"已保存: {path1}")

    # ---- 图2：悬停段转速分布 + 基频 ----
    qa, qb = QUIET
    rpms = []
    fig, axes = plt.subplots(2, 1, figsize=(12, 9))
    ax0, ax1 = axes

    means = []
    for i in sorted(esc):
        t = esc[i]["t"]
        s = (t >= qa) & (t <= qb) & (esc[i]["rpm"] > 100)
        if s.sum() < 20:
            continue
        r = esc[i]["rpm"][s]
        means.append(np.mean(r))
        rpms.append(r)
        ax0.plot(t[s], r, lw=0.8, label=f"ESC{i}  mean={np.mean(r):.0f}")

    ax0.set_ylabel("转速 (RPM)")
    ax0.set_title(f"松杆悬停段转速 [{qa:.0f}-{qb:.0f}s]")
    ax0.grid(True, alpha=0.3)
    ax0.legend(ncol=4, fontsize=8)

    means = np.asarray(means)
    mean_all = float(np.mean(means))
    f1 = mean_all / 60.0
    f2 = 2 * f1
    f_min = float(np.min(means)) / 60.0
    f_max = float(np.max(means)) / 60.0

    # 柱状：各 ESC 平均转速
    xs = np.arange(len(means))
    bars = ax1.bar(xs, means, color="#4C78A8", alpha=0.85)
    ax1.axhline(mean_all, color="red", ls="--", lw=1.5,
                label=f"平均 {mean_all:.0f} RPM  →  基频 f1={f1:.2f} Hz")
    ax1.set_xticks(xs)
    ax1.set_xticklabels([f"ESC{i}" for i in range(len(means))])
    ax1.set_ylabel("平均转速 (RPM)")
    ax1.set_title("悬停平均转速与桨叶基频")
    ax1.grid(True, axis="y", alpha=0.3)
    ax1.legend(loc="upper right")

    # 右侧文字说明基频
    text = (
        f"平均转速  {mean_all:.0f} RPM\n"
        f"转速范围  {np.min(means):.0f} ~ {np.max(means):.0f} RPM\n"
        f"\n"
        f"桨叶基频 f1 = RPM/60\n"
        f"  f1 = {f1:.2f} Hz  ({f_min:.2f}~{f_max:.2f})\n"
        f"2 阶谐波 f2 = 2×f1\n"
        f"  f2 = {f2:.2f} Hz  ({2*f_min:.2f}~{2*f_max:.2f})\n"
        f"\n"
        f"当前 INS_GYRO_FILTER = 20 Hz\n"
        f"→ 截止正好压在 f1≈{f1:.1f} Hz 附近"
    )
    ax1.text(1.02, 0.5, text, transform=ax1.transAxes, fontsize=10,
             va="center",
             bbox=dict(boxstyle="round", facecolor="#FFF3CD", edgecolor="#E0A800"))

    fig.tight_layout()
    # 给右侧文字留空
    fig.subplots_adjust(right=0.72)
    path2 = OUT / "rpm_fundamental.png"
    fig.savefig(path2, dpi=120)
    plt.close(fig)
    print(f"已保存: {path2}")
    print(f"  平均转速 {mean_all:.0f} RPM  →  f1={f1:.2f} Hz  f2={f2:.2f} Hz")
    return mean_all, f1, f2


def plot_pid_d_spectrum():
    """额外：PID D 项能量频谱（直接看 D 被干扰的证据）。"""
    D = np.load(BASE / "_flight3.npz")
    a, b = QUIET
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    for ax, (nm, pre) in zip(axes, [("Roll", "PIDR"), ("Pitch", "PIDP")]):
        t = D[f"{pre}_t"]
        s = (t >= a) & (t <= b)
        for term, color, lbl in [("P", "#1f77b4", "P 项"), ("D", "#d62728", "D 项")]:
            fr, psd, fs = welch_psd(t[s], D[f"{pre}_{term}"][s], nper=128)
            if fr is None:
                continue
            ax.semilogy(fr, psd, lw=1.5, color=color, label=f"{lbl}  fs≈{fs:.0f}Hz")
        ax.axvline(0.5, color="gray", ls="--", lw=1, alpha=0.7, label="姿态谐振~0.5Hz")
        ax.axvline(1.5, color="orange", ls=":", lw=1.2, label=">1.5Hz 判为噪声区")
        ax.set_ylabel("功率谱密度")
        ax.set_title(f"{nm} 角速度环 PID 能量频谱  [松杆 {a:.0f}-{b:.0f}s]")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(loc="upper right", fontsize=9)
        ax.set_xlim(0, 5)
    axes[-1].set_xlabel("频率 (Hz)")
    fig.suptitle("第三次飞行 · PID P/D 能量频谱（松杆悬停）", fontsize=14)
    fig.tight_layout()
    path = OUT / "pid_energy_spectrum.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"已保存: {path}")


def main():
    print("读取日志...")
    imu, esc = load_imu_esc()
    print(f"IMU 实例: {sorted(imu.keys())}  ESC 实例: {sorted(esc.keys())}")
    print("\n=== 能量频谱 ===")
    plot_spectrum(imu)
    print("\n=== PID D 能量频谱 ===")
    plot_pid_d_spectrum()
    print("\n=== 转速与基频 ===")
    plot_rpm(esc)
    print("\n全部图表目录:", OUT)


if __name__ == "__main__":
    main()
