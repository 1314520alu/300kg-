"""震动频谱分析：IMU 批采样 (ISBH/ISBD) + ESC 转速基频。

用法:
    python analyze_vibration_fft.py "2026-08-03 15-43-03第5次试飞.bin"
    python analyze_vibration_fft.py 新日志.BIN --quiet-start 150 --quiet-end 190

需要 INS_LOG_BAT_MASK >= 1，否则无法做可靠 FFT。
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

HNTCH_KEYS = [
    "INS_HNTCH_ENABLE", "INS_HNTCH_MODE", "INS_HNTCH_REF", "INS_HNTCH_FREQ",
    "INS_HNTCH_BW", "INS_HNTCH_ATT", "INS_HNTCH_HMNCS", "INS_HNTCH_OPTS",
    "INS_LOG_BAT_MASK", "INS_LOG_BAT_OPT", "INS_GYRO_FILTER",
]


def welch_psd_from_batches(chunks, fs, nper=None):
    """chunks: list of 1D arrays (gyro samples)."""
    if not chunks:
        return None, None
    nper = nper or min(1024, max(len(c) for c in chunks))
    if nper < 64:
        return None, None
    win = np.hanning(nper)
    acc, n = None, 0
    for c in chunks:
        if len(c) < nper:
            continue
        for i in range(0, len(c) - nper + 1, nper // 2):
            s = c[i:i + nper]
            sp = np.abs(np.fft.rfft((s - s.mean()) * win)) ** 2 / (np.sum(win ** 2) * fs)
            acc = sp if acc is None else acc + sp
            n += 1
    if acc is None or n == 0:
        return None, None
    return np.fft.rfftfreq(nper, 1 / fs), acc / n


def load_log(path):
    p = Path(path)
    rdr = (DFReader.DFReader_text(str(p)) if p.suffix.lower() == ".log"
           else DFReader.DFReader_binary(str(p)))
    isbh = {}  # seq -> header
    batches = defaultdict(list)  # (typ, inst, axis) -> list of arrays; we store x,y,z
    esc = defaultdict(lambda: {"t": [], "rpm": []})
    rcou_t, rcou_c1 = [], []
    rcin_t, rcin_c1, rcin_c2 = [], [], []
    parm = {}
    pm_load = []
    while True:
        m = rdr.recv_match(blocking=False)
        if m is None:
            break
        t = m.get_type()
        if t == "PARM":
            parm[m.Name] = m.Value
        elif t == "ISBH":
            isbh[int(m.N)] = dict(
                typ=int(m.type), inst=int(m.instance), mul=float(m.mul),
                smp=int(m.smp_cnt), us=float(m.SampleUS), rate=float(m.smp_rate),
            )
        elif t == "ISBD":
            h = isbh.get(int(m.N))
            if h is None:
                continue
            mul = h["mul"]
            batches[(h["typ"], h["inst"])].append(dict(
                t=h["us"] / 1e6, rate=h["rate"],
                x=np.asarray(m.x, dtype=float) * mul,
                y=np.asarray(m.y, dtype=float) * mul,
                z=np.asarray(m.z, dtype=float) * mul,
            ))
        elif t == "ESC":
            i = int(m.Instance)
            esc[i]["t"].append(m.TimeUS / 1e6)
            esc[i]["rpm"].append(m.RPM)
        elif t == "RCOU":
            rcou_t.append(m.TimeUS / 1e6)
            rcou_c1.append(getattr(m, "C1", np.nan))
        elif t == "RCIN":
            rcin_t.append(m.TimeUS / 1e6)
            rcin_c1.append(m.C1)
            rcin_c2.append(m.C2)
        elif t == "PM":
            pm_load.append((m.TimeUS / 1e6, getattr(m, "Load", np.nan)))
    return dict(
        batches=batches, esc=esc, parm=parm, pm_load=pm_load,
        rcou_t=np.asarray(rcou_t), rcou_c1=np.asarray(rcou_c1, dtype=float),
        rcin_t=np.asarray(rcin_t), rcin_c1=np.asarray(rcin_c1, dtype=float),
        rcin_c2=np.asarray(rcin_c2, dtype=float),
    )


def flight_window(data):
    t, c1 = data["rcou_t"], data["rcou_c1"]
    if t.size < 10:
        return None
    fly = c1 > 1200
    if fly.sum() < 50:
        return None
    return float(t[fly][0] + 5), float(t[fly][-1] - 5)


def hands_off_spans(data, a, b, min_len=8.0):
    t, c1, c2 = data["rcin_t"], data["rcin_c1"], data["rcin_c2"]
    s = (t >= a) & (t <= b)
    if s.sum() < 20:
        return []
    t, c1, c2 = t[s], c1[s], c2[s]
    m1, m2 = np.median(c1), np.median(c2)
    centered = np.maximum(np.abs(c1 - m1), np.abs(c2 - m2)) < 30
    spans, start = [], None
    for i in range(len(t)):
        if centered[i] and start is None:
            start = t[i]
        elif (not centered[i]) and start is not None:
            if t[i] - start >= min_len:
                spans.append((start + 0.5, t[i]))
            start = None
    if start is not None and t[-1] - start >= min_len:
        spans.append((start + 0.5, t[-1]))
    return spans


def pick_window(spans, a, b, qs, qe):
    if qs is not None and qe is not None:
        return float(qs), float(qe)
    if spans:
        return max(spans, key=lambda s: s[1] - s[0])
    # fallback: middle third of flight
    mid = (a + b) / 2
    return max(a, mid - 30), min(b, mid + 30)


def collect_axis_chunks(batches, typ, inst, axis, t0, t1):
    out, fs = [], None
    for b in batches.get((typ, inst), []):
        if t0 <= b["t"] <= t1:
            out.append(b[axis])
            fs = b["rate"]
    return out, fs


def band_energy(fr, psd, f0, half_bw=1.5):
    m = (fr >= f0 - half_bw) & (fr <= f0 + half_bw)
    if not m.any():
        return 0.0
    integ = getattr(np, "trapezoid", None) or np.trapz
    return float(integ(psd[m], fr[m]))


def plot_gyro_fft(batches, t0, t1, f1, f2, out_path):
    # typ 0 = gyro
    axes_names = [("x", "GyrX / Roll"), ("y", "GyrY / Pitch"), ("z", "GyrZ / Yaw")]
    fig, axs = plt.subplots(3, 1, figsize=(12, 11), sharex=True)
    peaks = {}
    for ax, (axis, title) in zip(axs, axes_names):
        for inst in (0, 1, 2):
            chunks, fs = collect_axis_chunks(batches, 0, inst, axis, t0, t1)
            if not chunks or fs is None:
                continue
            # gyro batch often in rad/s
            chunks_deg = [np.degrees(c) for c in chunks]
            fr, psd = welch_psd_from_batches(chunks_deg, fs)
            if fr is None:
                continue
            lim = min(80.0, fr[-1])
            ok = fr <= lim
            ax.semilogy(fr[ok], psd[ok], lw=1.2, label=f"IMU{inst} fs={fs:.0f}Hz")
            band = (fr > 5) & (fr <= lim)
            if band.any() and inst == 0:
                ip = np.argmax(psd[band])
                fpk = float(fr[band][ip])
                peaks[axis] = fpk
                ax.axvline(fpk, color="red", ls="--", lw=1, alpha=0.8)
                ax.text(fpk, psd[band][ip], f"  {fpk:.1f} Hz", color="red", fontsize=9)
        ax.axvline(f1, color="purple", ls=":", lw=1.3, label=f"f1={f1:.1f}Hz")
        ax.axvline(f2, color="brown", ls=":", lw=1.3, label=f"f2={f2:.1f}Hz")
        ax.set_ylabel("PSD (deg/s)²/Hz")
        ax.set_title(f"{title}  批采样能量频谱  [{t0:.0f}-{t1:.0f}s]")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)
        # energy near f1/f2 for IMU0
        chunks, fs = collect_axis_chunks(batches, 0, 0, axis, t0, t1)
        if chunks and fs:
            fr, psd = welch_psd_from_batches([np.degrees(c) for c in chunks], fs)
            if fr is not None:
                e1, e2 = band_energy(fr, psd, f1), band_energy(fr, psd, f2)
                integ = getattr(np, "trapezoid", None) or np.trapz
                e_all = float(integ(psd[fr > 5], fr[fr > 5])) if (fr > 5).any() else 1.0
                print(f"  IMU0 {axis}: 主峰≈{peaks.get(axis, float('nan')):.2f} Hz  "
                      f"f1带能量占比={e1/max(e_all,1e-12)*100:.1f}%  "
                      f"f2带能量占比={e2/max(e_all,1e-12)*100:.1f}%")
    axs[-1].set_xlabel("频率 (Hz)")
    fig.suptitle("震动频谱 · IMU 批采样（陀螺）", fontsize=14)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"已保存: {out_path}")
    return peaks


def plot_rpm(esc, t0, t1, fly_a, fly_b, out_dir):
    fig, ax = plt.subplots(figsize=(14, 6))
    means = []
    for i in sorted(esc):
        t = np.asarray(esc[i]["t"])
        r = np.asarray(esc[i]["rpm"], dtype=float)
        s = (t >= fly_a) & (t <= fly_b) & (r > 100)
        if s.sum() < 10:
            continue
        ax.plot(t[s], r[s], lw=0.5, alpha=0.7, label=f"ESC{i}")
        sq = (t >= t0) & (t <= t1) & (r > 100)
        if sq.sum() > 5:
            means.append(np.mean(r[sq]))
    ax.axvspan(t0, t1, color="green", alpha=0.15, label="频谱窗口")
    ax.set_xlabel("时间 (s)"); ax.set_ylabel("转速 (RPM)")
    ax.set_title("电机转速时间历程")
    ax.grid(True, alpha=0.3)
    ax.legend(ncol=6, fontsize=8, loc="upper right")
    fig.tight_layout()
    p1 = out_dir / "rpm_timeline.png"
    fig.savefig(p1, dpi=120); plt.close(fig)
    print(f"已保存: {p1}")

    if not means:
        return np.nan, np.nan, np.nan
    means = np.asarray(means)
    mean_all = float(np.mean(means))
    f1, f2 = mean_all / 60.0, mean_all / 30.0

    fig, axes = plt.subplots(2, 1, figsize=(12, 9))
    for i in sorted(esc):
        t = np.asarray(esc[i]["t"]); r = np.asarray(esc[i]["rpm"], dtype=float)
        s = (t >= t0) & (t <= t1) & (r > 100)
        if s.sum() < 5:
            continue
        axes[0].plot(t[s], r[s], lw=0.8, label=f"ESC{i} mean={np.mean(r[s]):.0f}")
    axes[0].set_ylabel("转速 (RPM)")
    axes[0].set_title(f"频谱窗口转速 [{t0:.0f}-{t1:.0f}s]")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(ncol=4, fontsize=8)

    xs = np.arange(len(means))
    axes[1].bar(xs, means, color="#4C78A8", alpha=0.85)
    axes[1].axhline(mean_all, color="red", ls="--", lw=1.5,
                     label=f"平均 {mean_all:.0f} RPM → f1={f1:.2f} Hz")
    axes[1].set_xticks(xs)
    axes[1].set_xticklabels([f"E{i}" for i in range(len(means))])
    axes[1].set_ylabel("平均转速 (RPM)")
    axes[1].set_title("悬停平均转速与桨叶基频")
    axes[1].grid(True, axis="y", alpha=0.3)
    axes[1].legend(loc="upper right")
    text = (
        f"平均转速  {mean_all:.0f} RPM\n"
        f"范围  {np.min(means):.0f} ~ {np.max(means):.0f}\n\n"
        f"基频 f1 = RPM/60 = {f1:.2f} Hz\n"
        f"2阶 f2 = {f2:.2f} Hz\n\n"
        f"陷波应跟踪 f1，并覆盖 f2\n"
        f"(HMNCS=3 → 1阶+2阶)"
    )
    axes[1].text(1.02, 0.5, text, transform=axes[1].transAxes, fontsize=10, va="center",
                 bbox=dict(boxstyle="round", facecolor="#FFF3CD", edgecolor="#E0A800"))
    fig.subplots_adjust(right=0.72)
    p2 = out_dir / "rpm_fundamental.png"
    fig.savefig(p2, dpi=120); plt.close(fig)
    print(f"已保存: {p2}")
    print(f"  平均转速 {mean_all:.0f} RPM → f1={f1:.2f} Hz  f2={f2:.2f} Hz")
    return mean_all, f1, f2


def main():
    ap = argparse.ArgumentParser(description="震动频谱 / 动态陷波验收")
    ap.add_argument("log")
    ap.add_argument("--quiet-start", type=float, default=None)
    ap.add_argument("--quiet-end", type=float, default=None)
    args = ap.parse_args()

    OUT.mkdir(exist_ok=True)
    print("=" * 78)
    print(f"震动频谱分析  {Path(args.log).name}")
    print("=" * 78)

    data = load_log(args.log)
    print("\n【相关参数】")
    for k in HNTCH_KEYS:
        if k in data["parm"]:
            print(f"  {k:22s} = {data['parm'][k]}")

    if not data["batches"]:
        print("\n[错误] 日志中没有 ISBH/ISBD 批采样数据。")
        print("  请先装载 调参方案/A1b_批采样仅日志.param 或 A1_日志与陷波.param")
        print("  （INS_LOG_BAT_MASK=1），重启后重飞至少松杆悬停 60–90 秒。")
        sys.exit(2)

    n_gyro = sum(len(v) for (typ, _), v in data["batches"].items() if typ == 0)
    print(f"\n批采样: 陀螺批次 {n_gyro} 条  (实例/类型键={list(data['batches'].keys())})")

    win = flight_window(data)
    if win is None:
        print("[错误] 未找到飞行段 (RCOU)")
        sys.exit(2)
    a, b = win
    print(f"飞行窗口: {a:.1f} ~ {b:.1f} s")

    spans = hands_off_spans(data, a, b)
    print(f"松杆时段: {len(spans)} 段 / {sum(y-x for x,y in spans):.0f}s")
    for x, y in spans[:8]:
        print(f"  {x:.1f}-{y:.1f}s")

    t0, t1 = pick_window(spans, a, b, args.quiet_start, args.quiet_end)
    print(f"频谱窗口: {t0:.1f} ~ {t1:.1f} s  ({t1-t0:.0f}s)")

    mean_rpm, f1, f2 = plot_rpm(data["esc"], t0, t1, a, b, OUT)
    if not np.isfinite(f1):
        f1, f2 = 18.7, 37.4
        print("  [注意] 无有效 ESC 转速，使用默认 f1=18.7 / f2=37.4")

    print("\n【陀螺批采样频谱】")
    peaks = plot_gyro_fft(data["batches"], t0, t1, f1, f2, OUT / "batch_gyro_spectrum.png")

    if data["pm_load"]:
        tL = np.asarray([x[0] for x in data["pm_load"]])
        L = np.asarray([x[1] for x in data["pm_load"]], dtype=float)
        s = (tL >= a) & (tL <= b)
        if s.any() and np.isfinite(L[s]).any():
            print(f"\nCPU Load max = {np.nanmax(L[s])/10:.1f} %  (门限 < 70%)")

    print("\n" + "=" * 78)
    print("【验收摘要】")
    print("=" * 78)
    bat = data["parm"].get("INS_LOG_BAT_MASK", 0)
    hten = data["parm"].get("INS_HNTCH_ENABLE", 0)
    print(f"  批采样: {'有' if data['batches'] else '无'}  (INS_LOG_BAT_MASK={bat})")
    print(f"  动态陷波: {'开' if hten else '关'}  MODE={data['parm'].get('INS_HNTCH_MODE')}")
    print(f"  转速基频 f1={f1:.2f} Hz  f2={f2:.2f} Hz")
    for ax, fpk in peaks.items():
        align = "对齐" if abs(fpk - f1) < 2 or abs(fpk - f2) < 3 else "未对齐(检查混叠/窗口)"
        print(f"  频谱主峰 {ax}: {fpk:.2f} Hz  → {align}")
    print(f"  图表目录: {OUT}")
    print("\n说明: INS_LOG_BAT_OPT=0 记录滤波前数据，机械峰仍应可见；")
    print("      要验证陷波削峰，另飞一次设 INS_LOG_BAT_OPT=2（滤波后）对比 19/38 Hz 能量。")
    print("=" * 78)


if __name__ == "__main__":
    main()
