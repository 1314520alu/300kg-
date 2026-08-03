"""8月3日：分图绘制陀螺频谱、PID P/D 频谱、转速与基频；复核阻尼指标。"""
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
OUT = BASE / "charts_aug3"
D = np.load(OUT / "aug3.npz")
# 主松杆悬停段（最长）
QUIET = (150.8, 189.0)
FLY = (60.0, 224.5)


def welch_psd(t, x, nper=None):
    m = np.isfinite(x)
    t, x = t[m], x[m]
    if t.size < 64:
        return None, None, None
    fs = 1.0 / np.median(np.diff(t))
    tu = np.arange(t[0], t[-1], 1 / fs)
    xu = np.interp(tu, t, x)
    xu -= np.mean(xu)
    if nper is None:
        nper = min(1024, len(xu))
    if len(xu) < nper:
        nper = 2 ** int(np.log2(len(xu)))
    if nper < 32:
        return None, None, fs
    win = np.hanning(nper)
    acc, n = None, 0
    for i in range(0, len(xu) - nper + 1, nper // 2):
        s = xu[i:i + nper]
        sp = np.abs(np.fft.rfft(s * win)) ** 2 / (np.sum(win ** 2) * fs)
        acc = sp if acc is None else acc + sp
        n += 1
    return np.fft.rfftfreq(nper, 1 / fs), acc / max(n, 1), fs


def plot_gyro_spectrum():
    a, b = QUIET
    fig, axes = plt.subplots(3, 1, figsize=(12, 11), sharex=True)
    keys = [("IMU_gx", "Roll 陀螺 GyrX"), ("IMU_gy", "Pitch 陀螺 GyrY"), ("IMU_gz", "Yaw 陀螺 GyrZ")]
    colors = {0: "#1f77b4", 1: "#ff7f0e", 2: "#2ca02c"}
    for ax, (key, title) in zip(axes, keys):
        for inst in (0, 1, 2):
            s = (D["IMU_t"] >= a) & (D["IMU_t"] <= b) & (D["IMU_i"] == inst)
            if s.sum() < 200:
                continue
            # 日志若已是高频，截到合理 nper
            fr, psd, fs = welch_psd(D["IMU_t"][s], D[key][s], nper=2048 if s.sum() > 4000 else 512)
            if fr is None:
                continue
            # 只画到 50 Hz（或 Nyquist）
            lim = min(50, fr[-1])
            ok = fr <= lim
            ax.semilogy(fr[ok], psd[ok], lw=1.2, color=colors[inst], label=f"IMU{inst} fs≈{fs:.0f}Hz")
            band = (fr > 1) & (fr <= lim)
            if band.any():
                ip = np.argmax(psd[band])
                fpk = fr[band][ip]
                if inst == 0:
                    ax.axvline(fpk, color="red", ls="--", lw=1, alpha=0.8)
                    ax.text(fpk, psd[band][ip], f"  {fpk:.2f} Hz", color="red", fontsize=9)
        ax.axvline(19, color="purple", ls=":", lw=1.2, alpha=0.8, label="桨基频~19Hz")
        ax.axvline(38, color="brown", ls=":", lw=1.2, alpha=0.8, label="2阶~38Hz")
        ax.set_ylabel("PSD (deg/s)²/Hz")
        ax.set_title(f"{title}  能量频谱  [松杆 {a:.0f}-{b:.0f}s]")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)
    axes[-1].set_xlabel("频率 (Hz)")
    fig.suptitle("8月3日第5次试飞 · 陀螺能量频谱（松杆悬停）", fontsize=14)
    fig.tight_layout()
    path = OUT / "energy_spectrum.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"已保存: {path}")


def plot_pid_spectrum():
    a, b = QUIET
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    for ax, (nm, pre) in zip(axes, [("Roll", "PIDR"), ("Pitch", "PIDP")]):
        s = (D[f"{pre}_t"] >= a) & (D[f"{pre}_t"] <= b)
        for term, color, lbl in [("P", "#1f77b4", "P 项"), ("D", "#d62728", "D 项")]:
            fr, psd, fs = welch_psd(D[f"{pre}_t"][s], D[f"{pre}_{term}"][s], nper=256)
            if fr is None:
                continue
            ok = fr <= 5
            ax.semilogy(fr[ok], psd[ok], lw=1.5, color=color, label=f"{lbl} fs≈{fs:.0f}Hz")
        ax.axvline(0.5, color="gray", ls="--", lw=1, label="姿态谐振~0.5Hz")
        ax.axvline(1.5, color="orange", ls=":", lw=1.2, label=">1.5Hz 噪声区")
        # 统计
        P = D[f"{pre}_P"][s]; Dd = D[f"{pre}_D"][s]
        ratio = np.std(Dd) / max(np.std(P), 1e-9)
        ax.set_title(f"{nm} PID 能量频谱  D/P={ratio:.2f}  [松杆 {a:.0f}-{b:.0f}s]")
        ax.set_ylabel("PSD")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(loc="upper right", fontsize=9)
    axes[-1].set_xlabel("频率 (Hz)")
    fig.suptitle("8月3日第5次试飞 · PID P/D 能量频谱（松杆）", fontsize=14)
    fig.tight_layout()
    path = OUT / "pid_energy_spectrum.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"已保存: {path}")


def plot_rpm():
    a, b = FLY
    # timeline
    fig, ax = plt.subplots(figsize=(14, 6))
    for i in range(12):
        s = (D["ESC_t"] >= a) & (D["ESC_t"] <= b) & (D["ESC_i"] == i) & (D["ESC_rpm"] > 100)
        if s.sum() < 20:
            continue
        ax.plot(D["ESC_t"][s], D["ESC_rpm"][s], lw=0.5, alpha=0.7, label=f"ESC{i}")
    ax.axvspan(QUIET[0], QUIET[1], color="green", alpha=0.15, label="松杆悬停")
    ax.set_xlabel("时间 (s)"); ax.set_ylabel("转速 (RPM)")
    ax.set_title("8月3日第5次试飞 · 12 电机转速时间历程")
    ax.grid(True, alpha=0.3)
    ax.legend(ncol=6, fontsize=8, loc="upper right")
    fig.tight_layout()
    path1 = OUT / "rpm_timeline.png"
    fig.savefig(path1, dpi=120); plt.close(fig)
    print(f"已保存: {path1}")

    qa, qb = QUIET
    means = []
    fig, axes = plt.subplots(2, 1, figsize=(12, 9))
    for i in range(12):
        s = (D["ESC_t"] >= qa) & (D["ESC_t"] <= qb) & (D["ESC_i"] == i) & (D["ESC_rpm"] > 100)
        if s.sum() < 10:
            continue
        r = D["ESC_rpm"][s]
        means.append(np.mean(r))
        axes[0].plot(D["ESC_t"][s], r, lw=0.8, label=f"ESC{i} mean={np.mean(r):.0f}")
    axes[0].set_ylabel("转速 (RPM)")
    axes[0].set_title(f"松杆悬停段转速 [{qa:.0f}-{qb:.0f}s]")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(ncol=4, fontsize=8)

    means = np.asarray(means)
    mean_all = float(np.mean(means))
    f1, f2 = mean_all / 60.0, mean_all / 30.0
    xs = np.arange(len(means))
    axes[1].bar(xs, means, color="#4C78A8", alpha=0.85)
    axes[1].axhline(mean_all, color="red", ls="--", lw=1.5,
                     label=f"平均 {mean_all:.0f} RPM → f1={f1:.2f} Hz")
    axes[1].set_xticks(xs)
    axes[1].set_xticklabels([f"ESC{i}" for i in range(len(means))])
    axes[1].set_ylabel("平均转速 (RPM)")
    axes[1].set_title("悬停平均转速与桨叶基频")
    axes[1].grid(True, axis="y", alpha=0.3)
    axes[1].legend(loc="upper right")
    text = (
        f"平均转速  {mean_all:.0f} RPM\n"
        f"范围  {np.min(means):.0f} ~ {np.max(means):.0f}\n\n"
        f"基频 f1 = RPM/60 = {f1:.2f} Hz\n"
        f"2阶 f2 = {f2:.2f} Hz\n\n"
        f"本次 INS_GYRO_FILTER = 12 Hz\n"
        f"(第三次 = 20 Hz，压在 f1 上)\n"
        f"12 Hz 对 f1≈{f1:.0f}Hz 有额外衰减"
    )
    axes[1].text(1.02, 0.5, text, transform=axes[1].transAxes, fontsize=10, va="center",
                 bbox=dict(boxstyle="round", facecolor="#FFF3CD", edgecolor="#E0A800"))
    fig.subplots_adjust(right=0.72)
    path2 = OUT / "rpm_fundamental.png"
    fig.savefig(path2, dpi=120); plt.close(fig)
    print(f"已保存: {path2}")
    print(f"  平均转速 {mean_all:.0f} RPM → f1={f1:.2f} Hz  f2={f2:.2f} Hz")
    return mean_all, f1, f2


def tf(u, y, fs, nper=256):
    if len(u) < nper:
        nper = 2 ** int(np.log2(max(len(u), 4)))
    if nper < 64:
        return None, None, None
    win = np.hanning(nper)
    Pyu = np.zeros(nper // 2 + 1, dtype=complex)
    Puu = np.zeros(nper // 2 + 1)
    Pyy = np.zeros(nper // 2 + 1)
    n = 0
    for i in range(0, len(u) - nper + 1, nper // 2):
        U = np.fft.rfft((u[i:i + nper] - u[i:i + nper].mean()) * win)
        Y = np.fft.rfft((y[i:i + nper] - y[i:i + nper].mean()) * win)
        Pyu += Y * np.conj(U); Puu += np.abs(U) ** 2; Pyy += np.abs(Y) ** 2
        n += 1
    if n < 2:
        return None, None, None
    H = Pyu / np.maximum(Puu, 1e-12)
    coh = np.abs(Pyu) ** 2 / np.maximum(Puu * Pyy, 1e-12)
    return np.fft.rfftfreq(nper, 1 / fs), H, coh


def stage_b_review():
    print("\n" + "=" * 78)
    print("【阶段 B 复核】（短飞激励有限，以跟踪误差+松杆为主）")
    print("=" * 78)
    a, b = FLY
    s = (D["ATT_t"] >= a) & (D["ATT_t"] <= b)
    er = D["ATT_DesRoll"][s] - D["ATT_Roll"][s]
    ep = D["ATT_DesPitch"][s] - D["ATT_Pitch"][s]
    print(f"  全飞行姿态跟踪: Roll err p95={np.percentile(np.abs(er),95):.2f}° std={np.std(er):.2f}°")
    print(f"                   Pitch err p95={np.percentile(np.abs(ep),95):.2f}° std={np.std(ep):.2f}°")

    # 松杆姿态晃动
    qa, qb = QUIET
    s = (D["ATT_t"] >= qa) & (D["ATT_t"] <= qb)
    print(f"  松杆悬停姿态: Roll std={np.std(D['ATT_Roll'][s]):.2f}°  "
          f"Pitch std={np.std(D['ATT_Pitch'][s]):.2f}°  "
          f"|Roll| p95={np.percentile(np.abs(D['ATT_Roll'][s]),95):.2f}°")
    s = (D["RATE_t"] >= qa) & (D["RATE_t"] <= qb)
    print(f"  松杆角速度:   R std={np.std(D['RATE_R'][s]):.2f}  P std={np.std(D['RATE_P'][s]):.2f} deg/s")

    # 有相干的闭环频响（只报告 coh>0.5 的峰）
    s = (D["ATT_t"] >= a) & (D["ATT_t"] <= b)
    fs = 1 / np.median(np.diff(D["ATT_t"][s]))
    tu = np.arange(a, b, 1 / fs)
    print(f"\n  闭环频响 (ATT 采样≈{fs:.0f}Hz，仅 coh>0.5):")
    for nm, kd, ka in [("Roll", "ATT_DesRoll", "ATT_Roll"), ("Pitch", "ATT_DesPitch", "ATT_Pitch")]:
        u = np.interp(tu, D["ATT_t"][s], D[kd][s])
        y = np.interp(tu, D["ATT_t"][s], D[ka][s])
        # 激励能量
        stick_std = np.std(u)
        fr, H, coh = tf(u, y, fs, nper=min(512, len(u) // 4 * 2) or 128)
        if fr is None:
            print(f"    {nm}: 数据不足")
            continue
        ok = (fr > 0.1) & (fr < 2.0) & (coh > 0.5)
        if ok.sum() < 3:
            print(f"    {nm}: 有效相干点不足 (激励 std={stick_std:.2f}°)，频响不可靠")
            continue
        mag = 20 * np.log10(np.abs(H[ok]))
        i = int(np.argmax(mag))
        print(f"    {nm}: 谐振 {mag[i]:+.2f} dB @ {fr[ok][i]:.2f} Hz  "
              f"(激励 std={stick_std:.2f}°, 有效点 {ok.sum()})")

    # 满杆回中：更稳健的过冲定义 = 回中后实际角相对 0 的反向峰值
    t_rc, c1 = D["RCIN_t"], D["RCIN_C1"]
    med = np.median(c1)
    ta, act, des = D["ATT_t"], D["ATT_Roll"], D["ATT_DesRoll"]
    ev = []
    last = -1e9
    for i in range(3, len(t_rc)):
        if not (a <= t_rc[i] <= b):
            continue
        if abs(c1[i - 3] - med) > 300 and abs(c1[i] - med) < 60 and t_rc[i] - last > 3:
            last = t_rc[i]
            w = (ta >= t_rc[i]) & (ta <= t_rc[i] + 4)
            if w.sum() < 10:
                continue
            aa, dd, tt = act[w], des[w], ta[w]
            sign = np.sign(c1[i - 3] - med)
            # 反向过冲：越过 0 到反方向的最大角
            opp = aa[sign * aa < 0]
            over = float(np.max(np.abs(opp))) if opp.size else 0.0
            max_err = float(np.max(np.abs(aa - dd)))
            settle = np.nan
            for j in range(len(tt)):
                if np.all(np.abs(aa[j:]) < 3) and np.all(np.abs(dd[j:]) < 3):
                    settle = tt[j] - t_rc[i]
                    break
            ev.append((over, max_err, settle))
    if ev:
        arr = np.array(ev, dtype=float)
        print(f"\n  满杆回中 n={len(ev)}:")
        print(f"    反向过冲中位={np.nanmedian(arr[:,0]):.2f}°  p95={np.nanpercentile(arr[:,0],95):.2f}°")
        print(f"    |实际-期望|中位={np.nanmedian(arr[:,1]):.2f}°  p95={np.nanpercentile(arr[:,1],95):.2f}°")
        print(f"    收敛±3°中位={np.nanmedian(arr[:,2]):.2f}s  p95={np.nanpercentile(arr[:,2],95):.2f}s")
    else:
        print("\n  满杆回中事件不足，无法评估过冲")

    # overview chart
    fig, ax = plt.subplots(5, 1, figsize=(14, 12), sharex=True)
    s = (D["ATT_t"] >= a) & (D["ATT_t"] <= b)
    ax[0].plot(D["ATT_t"][s], D["ATT_DesRoll"][s], lw=0.8, label="期望 Roll")
    ax[0].plot(D["ATT_t"][s], D["ATT_Roll"][s], lw=0.8, label="实际 Roll")
    ax[0].set_ylabel("Roll"); ax[0].legend(); ax[0].grid(alpha=.3)
    ax[1].plot(D["ATT_t"][s], D["ATT_DesPitch"][s], lw=0.8, label="期望 Pitch")
    ax[1].plot(D["ATT_t"][s], D["ATT_Pitch"][s], lw=0.8, label="实际 Pitch")
    ax[1].set_ylabel("Pitch"); ax[1].legend(); ax[1].grid(alpha=.3)
    s = (D["PIDR_t"] >= a) & (D["PIDR_t"] <= b)
    ax[2].plot(D["PIDR_t"][s], D["PIDR_P"][s], lw=0.7, label="P")
    ax[2].plot(D["PIDR_t"][s], D["PIDR_D"][s], lw=0.7, label="D")
    ax[2].set_ylabel("PIDR"); ax[2].legend(); ax[2].grid(alpha=.3)
    s = (D["RCIN_t"] >= a) & (D["RCIN_t"] <= b)
    ax[3].plot(D["RCIN_t"][s], D["RCIN_C1"][s], lw=0.7, label="RC Roll")
    ax[3].plot(D["RCIN_t"][s], D["RCIN_C2"][s], lw=0.7, label="RC Pitch")
    ax[3].set_ylabel("RC"); ax[3].legend(); ax[3].grid(alpha=.3)
    s = (D["RCOU_t"] >= a) & (D["RCOU_t"] <= b)
    for i in range(1, 9):
        ax[4].plot(D["RCOU_t"][s], D[f"RCOU_C{i}"][s], lw=0.4, label=f"M{i}")
    ax[4].set_ylabel("电机"); ax[4].set_xlabel("时间 (s)"); ax[4].grid(alpha=.3)
    ax[4].legend(ncol=8, fontsize=7)
    for x0, x1 in [QUIET]:
        for k in range(4):
            ax[k].axvspan(x0, x1, color="green", alpha=0.08)
    fig.suptitle("8月3日第5次试飞总览（绿=最长松杆段）", fontsize=14)
    fig.tight_layout()
    path = OUT / "overview.png"
    fig.savefig(path, dpi=100); plt.close(fig)
    print(f"已保存: {path}")


def noise_compare_summary():
    print("\n" + "=" * 78)
    print("【噪声对比摘要 第三次 -> 本次】")
    print("=" * 78)
    a, b = FLY
    for nm, pre, base_dp in [("Roll", "PIDR", 2.26), ("Pitch", "PIDP", 3.73)]:
        s = (D[f"{pre}_t"] >= a) & (D[f"{pre}_t"] <= b)
        P, Dd = D[f"{pre}_P"][s], D[f"{pre}_D"][s]
        dp = np.std(Dd) / max(np.std(P), 1e-9)
        print(f"  {nm} D/P: {base_dp:.2f} -> {dp:.2f}  ({(dp/base_dp-1)*100:+.0f}%)")
    s = (D["RCOU_t"] >= a) & (D["RCOU_t"] <= b)
    stds = [np.std(D[f"RCOU_C{i}"][s]) for i in range(1, 9)]
    print(f"  电机抖动: 51.0 -> {np.mean(stds):.2f} us  ({(np.mean(stds)/51-1)*100:+.0f}%)")
    # 松杆专用
    qa, qb = QUIET
    s = (D["PIDR_t"] >= qa) & (D["PIDR_t"] <= qb)
    print(f"  松杆段 Roll D/P={np.std(D['PIDR_D'][s])/max(np.std(D['PIDR_P'][s]),1e-9):.2f}  "
          f"Pitch D/P={np.std(D['PIDP_D'][(D['PIDP_t']>=qa)&(D['PIDP_t']<=qb)])/max(np.std(D['PIDP_P'][(D['PIDP_t']>=qa)&(D['PIDP_t']<=qb)]),1e-9):.2f}")
    s = (D["RCOU_t"] >= qa) & (D["RCOU_t"] <= qb)
    print(f"  松杆段电机抖动 std={np.mean([np.std(D[f'RCOU_C{i}'][s]) for i in range(1,9)]):.1f} us")


if __name__ == "__main__":
    plot_gyro_spectrum()
    plot_pid_spectrum()
    plot_rpm()
    noise_compare_summary()
    stage_b_review()
