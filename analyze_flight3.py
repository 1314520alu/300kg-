"""Flight 3 (00000091.BIN) overview: what is still wrong."""
import sys
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
BASE = Path(r"C:\Users\alu\Desktop\300kg飞机")
D = np.load(BASE / "_flight3.npz")

MODE_NAME = {0: "Stabilize", 1: "Acro", 2: "AltHold", 3: "Auto", 4: "Guided", 5: "Loiter",
             6: "RTL", 7: "Circle", 9: "Land", 17: "Brake", 18: "Throw"}

# Tuning epochs from PARM changes (start time, label)
EPOCHS = [
    (3204, 3322, "起飞 初始参数"),
    (3322, 3503, "RLL_I 0.16→0.20"),
    (3503, 3736, "INPUT_TC 0.30→0.35"),
    (3736, 3816, "LOIT_BRK_JRK 5→10 / DELAY 0.5→1.0"),
    (3816, 3937, "RLL_I →0.25"),
    (3937, 4003, "ANG_P R3.5 P3.2"),
    (4003, 4048, "RLL_I →0.30"),
    (4048, 4077, "RLL_I →0.16"),
    (4077, 4140, "RLL_I →0.10"),
    (4140, 4235, "RLL_D →0.020"),
    (4235, 4325, "RLL_P →0.19 / PIT_P →0.17 PIT_D →0.016"),
    (4325, 4365, "回退 RLL_D 0.019 / PIT 复原 / RLL_I 0.12"),
    (4365, 4495, "ACC_R_MAX →140 / YAW_D 0.002"),
    (4495, 4643, "RLL_I →0.15 / YAW 调整"),
    (4643, 4824, "THST_HOVER 0.2476 / THR_MIX 提高"),
]


def seg(prefix, t0, t1):
    t = D[f"{prefix}_t"]
    return (t >= t0) & (t <= t1)


def stats(x):
    x = x[np.isfinite(x)]
    if x.size == 0:
        return dict(mean=np.nan, std=np.nan, p95=np.nan, max=np.nan)
    return dict(mean=float(np.mean(x)), std=float(np.std(x)),
                p95=float(np.percentile(np.abs(x), 95)), max=float(np.max(np.abs(x))))


def dominant_freq(t, x, fmin=0.1, fmax=4.0):
    """Dominant oscillation frequency via FFT on uniformly resampled signal."""
    m = np.isfinite(x)
    t, x = t[m], x[m]
    if t.size < 64:
        return np.nan, np.nan
    fs = 1.0 / np.median(np.diff(t))
    tu = np.arange(t[0], t[-1], 1.0 / fs)
    xu = np.interp(tu, t, x)
    xu = xu - np.mean(xu)
    win = np.hanning(len(xu))
    sp = np.abs(np.fft.rfft(xu * win))
    fr = np.fft.rfftfreq(len(xu), 1.0 / fs)
    band = (fr >= fmin) & (fr <= min(fmax, fs / 2 * 0.9))
    if not band.any():
        return np.nan, np.nan
    i = np.argmax(sp[band])
    return float(fr[band][i]), float(sp[band][i] / len(xu) * 2)


def main():
    t_att = D["ATT_t"]
    t0_all, t1_all = t_att[0], t_att[-1]
    print("=" * 84)
    print(f"第三次飞行 00000091.BIN   日志时长 {t1_all - t0_all:.0f}s")
    print("=" * 84)

    # ---- Mode timeline
    mt, mv = D["MODE_t"], D["MODE_v"]
    print("\n【飞行模式时间线】")
    for i in range(len(mt)):
        end = mt[i + 1] if i + 1 < len(mt) else t1_all
        if end - mt[i] < 1:
            continue
        print(f"  {mt[i]:7.0f} - {end:7.0f}s ({end - mt[i]:5.0f}s)  {MODE_NAME.get(int(mv[i]), mv[i])}")

    # ---- Global health
    print("\n【整体健康度】")
    vx, vy, vz = D["VIBE_VibeX"], D["VIBE_VibeY"], D["VIBE_VibeZ"]
    print(f"  振动 VibeX p95={np.nanpercentile(vx,95):.1f}  VibeY p95={np.nanpercentile(vy,95):.1f}  "
          f"VibeZ p95={np.nanpercentile(vz,95):.1f} m/s/s   (>30 报警)")
    print(f"  Clip 累计: {np.nanmax(D['VIBE_Clip0']):.0f}/{np.nanmax(D['VIBE_Clip1']):.0f}/{np.nanmax(D['VIBE_Clip2']):.0f}")
    print(f"  电池: {np.nanmax(D['BAT_Volt']):.1f}V -> {np.nanmin(D['BAT_Volt']):.1f}V   "
          f"最大电流 {np.nanmax(D['BAT_Curr']):.0f}A  消耗 {np.nanmax(D['BAT_CurrTot']):.0f}mAh")
    print(f"  悬停油门 ThH: {np.nanmedian(D['CTUN_ThH']):.3f}   ThO 中位 {np.nanmedian(D['CTUN_ThO']):.3f}")
    print(f"  GPS: 最少星数 {np.nanmin(D['GPS_NSats']):.0f}  HDOP max {np.nanmax(D['GPS_HDop']):.2f}  "
          f"status min {np.nanmin(D['GPS_Status']):.0f}")
    print(f"  EKF: SV p95={np.nanpercentile(D['XKF4_SV'],95):.2f} SP p95={np.nanpercentile(D['XKF4_SP'],95):.2f} "
          f"SH p95={np.nanpercentile(D['XKF4_SH'],95):.2f} SM p95={np.nanpercentile(D['XKF4_SM'],95):.2f} (>1 差)")

    # ---- Motor outputs
    print("\n【电机输出 RCOU】(整段飞行)")
    ch = [D[f"RCOU_C{i}"] for i in range(1, 9)]
    airborne = D["CTUN_ThO"] > 0.15
    for i, c in enumerate(ch, 1):
        if not np.isfinite(c).any() or np.nanmax(c) < 900:
            continue
        ca = c[airborne[: len(c)]] if len(airborne) == len(c) else c
        print(f"  C{i}: mean={np.nanmean(ca):7.1f} std={np.nanstd(ca):6.1f} "
              f"min={np.nanmin(ca):6.0f} max={np.nanmax(ca):6.0f} "
              f"饱和>1900占比={np.mean(ca > 1900) * 100:.2f}%  触底<1150占比={np.mean(ca < 1150) * 100:.2f}%")
    m1234 = np.vstack([ch[i] for i in range(4)])
    imb = np.nanmean(m1234, axis=1)
    print(f"  四电机均值: {['%.0f' % v for v in imb]}   最大不平衡 {np.nanmax(imb) - np.nanmin(imb):.0f} us")

    # ---- Per-epoch tracking quality
    print("\n" + "=" * 84)
    print("【分段评估】按在线调参分段（只统计该段内数据）")
    print("=" * 84)
    hdr = f"{'时间段':>13s} {'调参':30s} {'RollErr':>8s} {'PitchErr':>9s} {'YawErr':>7s} {'R振幅':>7s} {'主频Hz':>7s} {'Dmod':>6s}"
    print(hdr)
    print("-" * len(hdr))
    rows = []
    for t0, t1, label in EPOCHS:
        ma = seg("ATT", t0, t1)
        if ma.sum() < 30:
            continue
        er = D["ATT_DesRoll"][ma] - D["ATT_Roll"][ma]
        ep = D["ATT_DesPitch"][ma] - D["ATT_Pitch"][ma]
        ey = D["ATT_ErrYaw"][ma]
        mr = seg("RATE", t0, t1)
        rr = D["RATE_R"][mr]
        f_r, amp_r = dominant_freq(D["RATE_t"][mr], rr)
        mp = seg("PIDR", t0, t1)
        dmod = np.nanmean(D["PIDR_Dmod"][mp]) if mp.sum() else np.nan
        rows.append((t0, t1, label, stats(er)["p95"], stats(ep)["p95"], stats(ey)["p95"],
                     float(np.nanstd(rr)), f_r, dmod))
        print(f"{t0:6.0f}-{t1:6.0f} {label:30s} {stats(er)['p95']:8.2f} {stats(ep)['p95']:9.2f} "
              f"{stats(ey)['p95']:7.2f} {np.nanstd(rr):7.2f} {f_r:7.2f} {dmod:6.2f}")

    print("\n  说明: RollErr/PitchErr = |期望-实际| p95 (deg)，越小越好；"
          "R振幅=横滚角速度 std (deg/s)；主频=横滚角速度主振荡频率")

    # ---- Loiter quality
    print("\n" + "=" * 84)
    print("【Loiter 定点质量】")
    print("=" * 84)
    loiter_spans = []
    for i in range(len(mt)):
        end = mt[i + 1] if i + 1 < len(mt) else t1_all
        if int(mv[i]) == 5 and end - mt[i] > 8:
            loiter_spans.append((mt[i], end))
    for t0, t1 in loiter_spans:
        mn = seg("PSCN", t0, t1)
        if mn.sum() < 20:
            continue
        pn_err = D["PSCN_TPN"][mn] - D["PSCN_PN"][mn]
        pe_err = D["PSCE_TPE"][mn] - D["PSCE_PE"][mn]
        vn, ve = D["PSCN_VN"][mn], D["PSCE_VE"][mn]
        spd = np.hypot(vn, ve)
        ma = seg("ATT", t0, t1)
        roll, pitch = D["ATT_Roll"][ma], D["ATT_Pitch"][ma]
        f_pos, _ = dominant_freq(D["PSCN_t"][mn], pn_err, 0.03, 1.0)
        md = seg("CTUN", t0, t1)
        alt_err = D["CTUN_DAlt"][md] - D["CTUN_Alt"][md]
        print(f"  {t0:7.0f}-{t1:7.0f}s ({t1-t0:4.0f}s)  "
              f"位置误差 p95={np.percentile(np.hypot(pn_err, pe_err), 95):5.2f}m max={np.max(np.hypot(pn_err, pe_err)):5.2f}m  "
              f"地速 mean={np.mean(spd):4.2f} max={np.max(spd):4.2f} m/s")
        print(f"{'':18s}  姿态 roll std={np.std(roll):4.2f}° pitch std={np.std(pitch):4.2f}°  "
              f"位置摆动主频={f_pos:.3f}Hz (周期{1/f_pos if f_pos>0 else 0:.1f}s)  "
              f"高度误差 p95={np.percentile(np.abs(alt_err),95):.2f}m")

    # ---- AltHold quality
    print("\n" + "=" * 84)
    print("【高度保持】")
    print("=" * 84)
    for i in range(len(mt)):
        end = mt[i + 1] if i + 1 < len(mt) else t1_all
        if int(mv[i]) != 2 or end - mt[i] < 20:
            continue
        md = seg("CTUN", mt[i], end)
        ae = D["CTUN_DAlt"][md] - D["CTUN_Alt"][md]
        cr = D["CTUN_CRt"][md]
        print(f"  {mt[i]:7.0f}-{end:7.0f}s  高度误差 p95={np.percentile(np.abs(ae),95):5.2f}m "
              f"std={np.std(ae):4.2f}m   爬升率 std={np.std(cr):5.1f} cm/s")


if __name__ == "__main__":
    main()
