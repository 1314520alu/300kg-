"""Discriminate real low-frequency structural mode vs aliased prop noise.

Trick: the same physical frequency aliases differently at different sample rates.
RATE is logged ~10 Hz, IMU ~25 Hz. A peak that appears at the SAME frequency in
both is real (below both Nyquists). A peak that moves is aliased.
"""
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
A, B = 3220.0, 4640.0

# hands-off quiet windows (from the earlier analysis) - no pilot input
QUIET = [(4314, 4393), (4229, 4250), (4127, 4145), (3919, 3950), (3293, 3333)]


def welch(t, x, nper=None):
    fs = 1.0 / np.median(np.diff(t))
    tu = np.arange(t[0], t[-1], 1 / fs)
    xu = np.interp(tu, t, x)
    if nper is None:
        nper = min(512, len(xu))
    if len(xu) < nper:
        return None, None, fs
    win = np.hanning(nper)
    acc, n = None, 0
    for i in range(0, len(xu) - nper + 1, nper // 2):
        s = xu[i:i + nper]
        sp = np.abs(np.fft.rfft((s - s.mean()) * win)) ** 2
        acc = sp if acc is None else acc + sp
        n += 1
    return np.fft.rfftfreq(nper, 1 / fs), np.sqrt(acc / n), fs


def main():
    r = DFReader.DFReader_binary(str(BASE / "00000091.BIN"))
    gt, gx, gy, gz = defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(list)
    ax_, ay_, az_ = defaultdict(list), defaultdict(list), defaultdict(list)
    while True:
        m = r.recv_match(blocking=False, type=["IMU"])
        if m is None:
            break
        i = int(m.I)
        gt[i].append(m.TimeUS / 1e6)
        gx[i].append(m.GyrX); gy[i].append(m.GyrY); gz[i].append(m.GyrZ)
        ax_[i].append(m.AccX); ay_[i].append(m.AccY); az_[i].append(m.AccZ)

    D = np.load(BASE / "_flight3.npz")

    print("=" * 84)
    print("【频谱比对：IMU(25Hz) vs RATE(10Hz)】静止松杆时段")
    print("=" * 84)
    print("  若同一峰值频率在两种采样率下一致 -> 真实模态")
    print("  若不一致 -> 高频混叠 (桨叶/电机噪声)\n")

    fig, axs = plt.subplots(2, 2, figsize=(15, 9))
    for a, b in QUIET:
        # IMU gyro (rad/s -> deg/s)
        i = 0
        t = np.asarray(gt[i]); s = (t >= a) & (t <= b)
        if s.sum() < 200:
            continue
        f_i, sp_i, fs_i = welch(t[s], np.degrees(np.asarray(gx[i])[s]), nper=256)
        # RATE roll
        tr = D["RATE_t"]; sr = (tr >= a) & (tr <= b)
        f_r, sp_r, fs_r = welch(tr[sr], D["RATE_R"][sr], nper=128)
        if f_i is None or f_r is None:
            continue
        pk_i = f_i[1:][np.argmax(sp_i[1:])]
        pk_r = f_r[1:][np.argmax(sp_r[1:])]
        print(f"  {a}-{b}s: IMU0 GyrX 主峰 {pk_i:5.2f} Hz (fs={fs_i:.0f})   "
              f"RATE R 主峰 {pk_r:5.2f} Hz (fs={fs_r:.0f})")
        axs[0, 0].semilogy(f_i, sp_i, lw=1, label=f"{a}-{b}s")
        axs[0, 1].semilogy(f_r, sp_r, lw=1, label=f"{a}-{b}s")

    # accel spectrum for comparison
    for a, b in QUIET[:3]:
        i = 0
        t = np.asarray(gt[i]); s = (t >= a) & (t <= b)
        if s.sum() < 200:
            continue
        f_a, sp_a, _ = welch(t[s], np.asarray(ax_[i])[s], nper=256)
        if f_a is not None:
            axs[1, 0].semilogy(f_a, sp_a, lw=1, label=f"AccX {a}-{b}s")
        f_g, sp_g, _ = welch(t[s], np.degrees(np.asarray(gy[i])[s]), nper=256)
        if f_g is not None:
            axs[1, 1].semilogy(f_g, sp_g, lw=1, label=f"GyrY {a}-{b}s")

    for k, ttl in zip(axs.ravel(), ["IMU0 GyrX 频谱 (fs≈25Hz)", "RATE R 频谱 (fs≈10Hz)",
                                    "IMU0 AccX 频谱", "IMU0 GyrY 频谱"]):
        k.set_title(ttl); k.set_xlabel("Hz"); k.grid(alpha=.3); k.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(OUT / "spectrum_compare.png", dpi=105); plt.close(fig)

    # ---- Multi-IMU coherence: real motion is common to all IMUs
    print("\n" + "=" * 84)
    print("【三个 IMU 一致性】(真实机体运动三个 IMU 应一致；局部振动/噪声不一致)")
    print("=" * 84)
    a, b = QUIET[0]
    sig = {}
    for i in sorted(gt):
        t = np.asarray(gt[i]); s = (t >= a) & (t <= b)
        if s.sum() < 100:
            continue
        tu = np.arange(a, b, 0.04)
        sig[i] = np.interp(tu, t[s], np.degrees(np.asarray(gx[i])[s]))
        f, sp, _ = welch(t[s], np.degrees(np.asarray(gx[i])[s]), nper=256)
        band = (f > 2) & (f < 12)
        print(f"  IMU{i}: GyrX std={np.std(sig[i]):5.2f} deg/s   "
              f"2-12Hz 能量占比={np.sum(sp[band]**2)/np.sum(sp[1:]**2)*100:4.0f}%   "
              f"主峰 {f[1:][np.argmax(sp[1:])]:.2f} Hz")
    ks = sorted(sig)
    for i in range(len(ks)):
        for j in range(i + 1, len(ks)):
            print(f"  IMU{ks[i]} vs IMU{ks[j]} 相关系数 = {np.corrcoef(sig[ks[i]], sig[ks[j]])[0,1]:.3f}")

    # ---- Does the 3-5 Hz energy scale with RPM (prop) or stay fixed (structure)?
    print("\n" + "=" * 84)
    print("【峰值频率是否随转速变化】(随转速->桨叶源；固定->结构模态/控制环)")
    print("=" * 84)
    i = 0
    t = np.asarray(gt[i]); g = np.degrees(np.asarray(gx[i]))
    esc_t, esc_rpm = [], []
    r2 = DFReader.DFReader_binary(str(BASE / "00000091.BIN"))
    while True:
        m = r2.recv_match(blocking=False, type=["ESC"])
        if m is None:
            break
        if int(m.Instance) == 0:
            esc_t.append(m.TimeUS / 1e6); esc_rpm.append(m.RPM)
    esc_t, esc_rpm = np.asarray(esc_t), np.asarray(esc_rpm)
    for a, b in QUIET:
        s = (t >= a) & (t <= b)
        if s.sum() < 200:
            continue
        f, sp, _ = welch(t[s], g[s], nper=256)
        band = f > 1.0
        pk = f[band][np.argmax(sp[band])]
        rpm = np.mean(esc_rpm[(esc_t >= a) & (esc_t <= b)])
        print(f"  {a}-{b}s: 平均转速 {rpm:6.0f} RPM (基频 {rpm/60:5.2f} Hz)   "
              f">1Hz 主峰 {pk:5.2f} Hz")

    print(f"\n图表: {OUT / 'spectrum_compare.png'}")


if __name__ == "__main__":
    main()
