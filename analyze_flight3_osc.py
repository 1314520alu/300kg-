"""Flight 3: separate pilot input from self-sustained oscillation; frequency & phase analysis."""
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

T_START, T_END = 3204.0, 4660.0  # armed flight window


def resample(t, x, fs=10.0, t0=T_START, t1=T_END):
    tu = np.arange(t0, t1, 1 / fs)
    return tu, np.interp(tu, t, x)


def find_hands_off(min_len=6.0):
    """Windows where roll+pitch sticks are centered (no pilot input)."""
    t = D["RCIN_t"]
    c1, c2 = D["RCIN_C1"], D["RCIN_C2"]
    m1, m2 = np.median(c1), np.median(c2)
    dev = np.maximum(np.abs(c1 - m1), np.abs(c2 - m2))
    centered = dev < 25
    # also require it stayed centered for a while (rolling)
    spans, start = [], None
    for i in range(len(t)):
        if centered[i] and start is None:
            start = t[i]
        elif not centered[i] and start is not None:
            if t[i] - start >= min_len:
                spans.append((start + 1.0, t[i]))  # skip 1s settling
            start = None
    if start is not None and t[-1] - start >= min_len:
        spans.append((start + 1.0, t[-1]))
    return spans, (m1, m2)


def psd(t, x, fmax=4.5):
    m = np.isfinite(x)
    t, x = t[m], x[m]
    if t.size < 128:
        return None, None
    fs = 1.0 / np.median(np.diff(t))
    tu = np.arange(t[0], t[-1], 1 / fs)
    xu = np.interp(tu, t, x)
    xu -= np.mean(xu)
    nper = min(1024, len(xu))
    # Welch
    step = nper // 2
    segs = [xu[i:i + nper] for i in range(0, len(xu) - nper + 1, step)]
    if not segs:
        segs = [xu]
        nper = len(xu)
    win = np.hanning(nper)
    acc = None
    for s in segs:
        if len(s) < nper:
            continue
        sp = np.abs(np.fft.rfft(s * win)) ** 2
        acc = sp if acc is None else acc + sp
    acc /= len(segs)
    fr = np.fft.rfftfreq(nper, 1 / fs)
    band = fr <= fmax
    return fr[band], np.sqrt(acc[band])


def main():
    spans, med = find_hands_off()
    total = sum(b - a for a, b in spans)
    print("=" * 84)
    print(f"【松杆(无飞手输入)时段】共 {len(spans)} 段 / {total:.0f}s  (RCIN 中位: roll={med[0]:.0f} pitch={med[1]:.0f})")
    print("=" * 84)
    print(f"{'时段':>16s} {'时长':>5s} {'Roll std':>9s} {'RollRate std':>12s} {'主频':>7s} "
          f"{'Roll幅值':>8s} {'PitchRate std':>13s} {'Pitch主频':>9s}")
    rows = []
    for a, b in spans:
        if b - a < 8:
            continue
        ma = (D["ATT_t"] >= a) & (D["ATT_t"] <= b)
        mr = (D["RATE_t"] >= a) & (D["RATE_t"] <= b)
        if ma.sum() < 60:
            continue
        roll = D["ATT_Roll"][ma]
        rr, pr = D["RATE_R"][mr], D["RATE_P"][mr]
        fr, sp = psd(D["RATE_t"][mr], rr)
        f_dom = fr[np.argmax(sp)] if fr is not None else np.nan
        frp, spp = psd(D["RATE_t"][mr], pr)
        fp_dom = frp[np.argmax(spp)] if frp is not None else np.nan
        amp = (np.percentile(roll, 95) - np.percentile(roll, 5)) / 2
        rows.append((a, b, np.std(roll), np.std(rr), f_dom, amp, np.std(pr), fp_dom))
        print(f"{a:7.0f}-{b:7.0f} {b-a:5.0f} {np.std(roll):9.2f} {np.std(rr):12.2f} "
              f"{f_dom:7.2f} {amp:8.2f} {np.std(pr):13.2f} {fp_dom:9.2f}")

    if rows:
        arr = np.array([[r[2], r[3], r[4], r[5], r[6]] for r in rows])
        print(f"\n  松杆整体: Roll std 中位={np.median(arr[:,0]):.2f}°  RollRate std 中位={np.median(arr[:,1]):.2f}°/s")
        print(f"            Roll 主频 中位={np.median(arr[:,2]):.2f} Hz   幅值中位={np.median(arr[:,3]):.2f}°")
        print(f"            PitchRate std 中位={np.median(arr[:,4]):.2f}°/s")
        print("\n  >>> 结论: 松杆状态下横滚仍有持续振荡 => 自激振荡(非飞手PIO)"
              if np.median(arr[:, 1]) > 5 else "\n  >>> 松杆状态较平稳")

    # -------- Roll vs Pitch asymmetry
    print("\n" + "=" * 84)
    print("【横滚 / 俯仰 不对称性】(整个飞行)")
    print("=" * 84)
    mfl = (D["RATE_t"] > T_START) & (D["RATE_t"] < T_END)
    print(f"  RollRate  std={np.std(D['RATE_R'][mfl]):6.2f}  p95|.|={np.percentile(np.abs(D['RATE_R'][mfl]),95):6.2f} deg/s")
    print(f"  PitchRate std={np.std(D['RATE_P'][mfl]):6.2f}  p95|.|={np.percentile(np.abs(D['RATE_P'][mfl]),95):6.2f} deg/s")
    print(f"  YawRate   std={np.std(D['RATE_Y'][mfl]):6.2f}  p95|.|={np.percentile(np.abs(D['RATE_Y'][mfl]),95):6.2f} deg/s")
    print(f"  => 横滚振荡是俯仰的 {np.std(D['RATE_R'][mfl])/np.std(D['RATE_P'][mfl]):.1f} 倍")

    # -------- PID term contribution during hands-off
    print("\n" + "=" * 84)
    print("【Roll Rate PID 各项贡献 (松杆时段)】")
    print("=" * 84)
    mask = np.zeros_like(D["PIDR_t"], dtype=bool)
    for a, b in spans:
        mask |= (D["PIDR_t"] >= a) & (D["PIDR_t"] <= b)
    for nm, key in [("P项", "PIDR_P"), ("I项", "PIDR_I"), ("D项", "PIDR_D"), ("FF", "PIDR_FF")]:
        v = D[key][mask]
        print(f"  {nm}: mean={np.nanmean(v):+.4f} std={np.nanstd(v):.4f} p95|.|={np.nanpercentile(np.abs(v),95):.4f}")
    tot = D["PIDR_P"][mask] + D["PIDR_I"][mask] + D["PIDR_D"][mask] + D["PIDR_FF"][mask]
    print(f"  合计输出: std={np.nanstd(tot):.4f} p95|.|={np.nanpercentile(np.abs(tot),95):.4f}")
    print(f"  I 项漂移范围: {np.nanmin(D['PIDR_I'][mask]):+.4f} ~ {np.nanmax(D['PIDR_I'][mask]):+.4f}")
    print(f"  Roll 平均倾角(配平): {np.nanmean(D['ATT_Roll'][(D['ATT_t']>T_START)&(D['ATT_t']<T_END)]):+.2f}°")
    print(f"  Pitch 平均倾角(配平): {np.nanmean(D['ATT_Pitch'][(D['ATT_t']>T_START)&(D['ATT_t']<T_END)]):+.2f}°")

    # -------- Charts
    fig, ax = plt.subplots(6, 1, figsize=(20, 20), sharex=True)
    ma = (D["ATT_t"] > T_START) & (D["ATT_t"] < T_END)
    ax[0].plot(D["ATT_t"][ma], D["ATT_DesRoll"][ma], lw=0.8, label="期望 Roll")
    ax[0].plot(D["ATT_t"][ma], D["ATT_Roll"][ma], lw=0.8, label="实际 Roll")
    ax[0].set_ylabel("Roll (deg)"); ax[0].legend(loc="upper right"); ax[0].grid(alpha=.3)
    ax[1].plot(D["ATT_t"][ma], D["ATT_DesPitch"][ma], lw=0.8, label="期望 Pitch")
    ax[1].plot(D["ATT_t"][ma], D["ATT_Pitch"][ma], lw=0.8, label="实际 Pitch")
    ax[1].set_ylabel("Pitch (deg)"); ax[1].legend(loc="upper right"); ax[1].grid(alpha=.3)
    mr = (D["RATE_t"] > T_START) & (D["RATE_t"] < T_END)
    ax[2].plot(D["RATE_t"][mr], D["RATE_RDes"][mr], lw=0.6, label="期望角速度")
    ax[2].plot(D["RATE_t"][mr], D["RATE_R"][mr], lw=0.6, label="实际角速度")
    ax[2].set_ylabel("Roll rate (deg/s)"); ax[2].legend(loc="upper right"); ax[2].grid(alpha=.3)
    mri = (D["RCIN_t"] > T_START) & (D["RCIN_t"] < T_END)
    ax[3].plot(D["RCIN_t"][mri], D["RCIN_C1"][mri], lw=0.7, label="RC Roll")
    ax[3].plot(D["RCIN_t"][mri], D["RCIN_C2"][mri], lw=0.7, label="RC Pitch")
    ax[3].set_ylabel("RC in (us)"); ax[3].legend(loc="upper right"); ax[3].grid(alpha=.3)
    for a, b in spans:
        for k in range(4):
            ax[k].axvspan(a, b, color="green", alpha=0.07)
    mo = (D["RCOU_t"] > T_START) & (D["RCOU_t"] < T_END)
    for i in range(1, 9):
        ax[4].plot(D["RCOU_t"][mo], D[f"RCOU_C{i}"][mo], lw=0.4, label=f"M{i}")
    ax[4].set_ylabel("电机输出 (us)"); ax[4].legend(loc="upper right", ncol=8, fontsize=7); ax[4].grid(alpha=.3)
    mc = (D["CTUN_t"] > T_START) & (D["CTUN_t"] < T_END)
    ax[5].plot(D["CTUN_t"][mc], D["CTUN_Alt"][mc], lw=0.8, label="高度")
    ax[5].set_ylabel("Alt (m)"); ax[5].set_xlabel("时间 (s)"); ax[5].legend(loc="upper right"); ax[5].grid(alpha=.3)
    fig.suptitle("第三次飞行总览 (绿色=松杆时段)", fontsize=15)
    fig.tight_layout()
    fig.savefig(OUT / "overview.png", dpi=95)
    plt.close(fig)

    # PSD chart on longest hands-off window
    if spans:
        a, b = max(spans, key=lambda s: s[1] - s[0])
        mr2 = (D["RATE_t"] >= a) & (D["RATE_t"] <= b)
        fig, ax = plt.subplots(1, 2, figsize=(15, 5))
        for key, lbl in [("RATE_R", "Roll rate"), ("RATE_P", "Pitch rate"), ("RATE_Y", "Yaw rate")]:
            fr, sp = psd(D["RATE_t"][mr2], D[key][mr2])
            if fr is not None:
                ax[0].semilogy(fr, sp, lw=1.2, label=lbl)
        ax[0].set_xlabel("频率 (Hz)"); ax[0].set_ylabel("功率谱"); ax[0].grid(alpha=.3)
        ax[0].set_title(f"松杆时段 {a:.0f}-{b:.0f}s 角速度频谱"); ax[0].legend()
        ma2 = (D["ATT_t"] >= a) & (D["ATT_t"] <= b)
        ax[1].plot(D["ATT_t"][ma2], D["ATT_Roll"][ma2], lw=1, label="Roll")
        ax[1].plot(D["ATT_t"][ma2], D["ATT_DesRoll"][ma2], lw=1, label="DesRoll")
        ax[1].plot(D["ATT_t"][ma2], D["ATT_Pitch"][ma2], lw=1, label="Pitch")
        ax[1].set_xlabel("时间 (s)"); ax[1].set_ylabel("deg"); ax[1].grid(alpha=.3); ax[1].legend()
        ax[1].set_title("最长松杆时段姿态")
        fig.tight_layout(); fig.savefig(OUT / "hands_off_psd.png", dpi=100); plt.close(fig)

    print(f"\n图表: {OUT}")


if __name__ == "__main__":
    main()
