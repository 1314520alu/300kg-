"""Analyze altitude hold: params, height data, motor jitter."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pymavlink import DFReader

sys.stdout.reconfigure(encoding="utf-8")

LOG = r"C:\Users\alu\Desktop\300kg飞机\2026-07-31 09-23-15(第一次飞行 调整角加速度).log"
LOG_OLD = r"C:\Users\alu\Desktop\300kg飞机\2026-07-30 19-42-01(第一次上电试飞).log"
OUT = Path(r"C:\Users\alu\Desktop\300kg飞机\charts_alt_hold")
OUT.mkdir(exist_ok=True)

ALT_PARAM_KEYS = [
    "PSC_D_POS_P", "PSC_D_VEL_P", "PSC_D_VEL_I", "PSC_D_VEL_D", "PSC_D_VEL_FF",
    "PSC_D_ACC_P", "PSC_D_ACC_I", "PSC_D_ACC_D", "PSC_D_ACC_FF", "PSC_D_ACC_IMAX",
    "PSC_D_VEL_FLTE", "PSC_D_VEL_FLTD", "PSC_D_ACC_FLTE",
    "PILOT_SPD_UP", "PILOT_SPD_DN", "PILOT_ACC_Z", "PILOT_THR_FILT",
    "MOT_THST_HOVER", "MOT_THST_EXPO", "MOT_SPIN_MIN", "MOT_PWM_MIN", "MOT_PWM_MAX",
    "THR_DZ", "ATC_THR_MIX_MIN", "ATC_THR_MIX_MAX", "ATC_ANGLE_MAX",
    "BARO_ALT_OFFSET", "EK3_SRC1_POSZ", "EK3_SRC1_VELZ",
    "INS_ACCEL_FILTER", "INS_HNTCH_ENABLE",
]


def parse(path):
    mlog = DFReader.DFReader_text(path)
    t0 = None
    ctun, att, rcou, baro, gps, arm, mode, parm = [], [], [], [], [], [], [], {}
    while True:
        m = mlog.recv_match(blocking=False)
        if m is None:
            break
        if not hasattr(m, "TimeUS"):
            continue
        if t0 is None:
            t0 = m.TimeUS
        ts = (m.TimeUS - t0) / 1e6
        t = m.get_type()
        if t == "CTUN":
            ctun.append(dict(
                t=ts, des_alt=getattr(m, "DAlt", np.nan), alt=m.Alt,
                th_o=m.ThO, th_in=m.ThI, th_out=m.ThO,
                dvel=getattr(m, "DVel", np.nan), vel=getattr(m, "Vel", np.nan),
            ))
        elif t == "ATT":
            att.append(dict(t=ts, roll=m.Roll, pitch=m.Pitch))
        elif t == "RCOU":
            rcou.append(dict(t=ts, motors=[getattr(m, f"C{i}") for i in range(1, 13)]))
        elif t == "BARO" and getattr(m, "I", 0) == 0:
            baro.append(dict(t=ts, alt=getattr(m, "Alt", np.nan)))
        elif t == "GPS" and m.I == 0:
            gps.append(dict(t=ts, alt=m.Alt, vz=m.VZ))
        elif t == "ARM":
            arm.append(dict(t=ts, s=m.ArmState))
        elif t == "MODE":
            mode.append(dict(t=ts, m=m.Mode if isinstance(m.Mode, str) else str(m.Mode)))
        elif t == "PARM":
            parm[m.Name] = m.Value
    return dict(ctun=ctun, att=att, rcou=rcou, baro=baro, gps=gps, arm=arm, mode=mode, parm=parm)


def armed_segs(arm, t_end):
    segs, on, s = [], False, None
    for e in arm:
        if e["s"] == 1 and not on:
            on, s = True, e["t"]
        elif e["s"] == 0 and on:
            on = False
            segs.append((s, e["t"]))
    if on and s:
        segs.append((s, t_end))
    return segs


def mode_at(t, modes):
    m = "?"
    for e in modes:
        if e["t"] <= t:
            m = e["m"]
    return m


def hover_windows(ctun, att, modes, segs, min_dur=30):
    """Find stable AltHold segments: low roll/pitch, sufficient duration."""
    windows = []
    for s, e in segs:
        c = [x for x in ctun if s <= x["t"] <= e]
        a = [x for x in att if s <= x["t"] <= e]
        if len(c) < 100:
            continue
        ct = np.array([x["t"] for x in c])
        # sliding 30s windows
        step = 15
        for w0 in np.arange(s, e - min_dur, step):
            w1 = w0 + min_dur
            cw = [x for x in c if w0 <= x["t"] <= w1]
            aw = [x for x in a if w0 <= x["t"] <= w1]
            if len(cw) < 50:
                continue
            rolls = np.array([x["roll"] for x in aw])
            pitches = np.array([x["pitch"] for x in aw])
            alts = np.array([x["alt"] for x in cw])
            if np.std(rolls) > 4 or np.std(pitches) > 4:
                continue
            if np.std(alts) < 0.01:
                continue
            mode = mode_at(w0, modes)
            if "AltHold" not in mode and "Loiter" not in mode and mode not in ("2", "5"):
                continue
            windows.append(dict(t0=w0, t1=w1, mode=mode, ctun=cw, att=aw))
    # pick best (lowest alt std) per segment
    windows.sort(key=lambda w: np.std([x["alt"] for x in w["ctun"]]))
    return windows[:6]


def motor_jitter(rcou, t0, t1):
    rc = [x for x in rcou if t0 <= x["t"] <= t1]
    if len(rc) < 20:
        return None
    arr = np.array([x["motors"] for x in rc])
    mean_pwm = np.mean(arr, axis=0)
    spread = np.max(arr, axis=0) - np.min(arr, axis=0)
    # per-sample spread across 12 motors
    per_t_spread = np.max(arr, axis=1) - np.min(arr, axis=1)
    # high-freq jitter: diff of mean throttle
    mean_t = np.mean(arr, axis=1)
    t = np.array([x["t"] for x in rc])
    d_pwm = np.diff(mean_t)
    dt = np.diff(t)
    jitter_rate = d_pwm / np.maximum(dt, 0.001)
    return dict(
        mean_pwm=mean_pwm,
        motor_spread_max=np.max(spread),
        motor_spread_mean=np.mean(spread),
        per_t_spread_mean=np.mean(per_t_spread),
        per_t_spread_p95=np.percentile(per_t_spread, 95),
        d_pwm_std=np.std(d_pwm),
        d_pwm_p95=np.percentile(np.abs(d_pwm), 95),
        jitter_rate_p95=np.percentile(np.abs(jitter_rate), 95),
    )


def alt_metrics(ctun_slice):
    t = np.array([x["t"] for x in ctun_slice])
    alt = np.array([x["alt"] for x in ctun_slice])
    des = np.array([x["des_alt"] for x in ctun_slice])
    th = np.array([x["th_o"] for x in ctun_slice])
    vel = np.array([x["vel"] for x in ctun_slice])
    err = des - alt
    valid_vel = vel[np.isfinite(vel)]
    # oscillation: zero crossings of alt error
    ec = err - np.mean(err)
    zc = np.sum(np.diff(np.sign(ec)) != 0)
    dur = t[-1] - t[0]
    osc_hz = zc / (2 * dur) if dur > 0 else 0
    return dict(
        alt_mean=float(np.mean(alt)),
        alt_std=float(np.std(alt)),
        alt_p95=float(np.percentile(np.abs(alt - np.mean(alt)), 95)),
        alt_range=float(np.max(alt) - np.min(alt)),
        err_std=float(np.std(err)),
        err_p95=float(np.percentile(np.abs(err), 95)),
        th_std=float(np.std(th)),
        th_p95=float(np.percentile(np.abs(th - np.mean(th)), 95)),
        vel_std=float(np.std(valid_vel)) if len(valid_vel) else np.nan,
        osc_hz=float(osc_hz),
        dur=float(dur),
    )


def plot_alt_motor(ctun, rcou, t0, t1, label, out):
    c = [x for x in ctun if t0 <= x["t"] <= t1]
    r = [x for x in rcou if t0 <= x["t"] <= t1]
    if len(c) < 10:
        return
    fig, axes = plt.subplots(3, 1, figsize=(14, 8), sharex=True)
    ts = np.array([x["t"] for x in c]) - t0
    axes[0].plot(ts, [x["alt"] for x in c], label="Act Alt", lw=0.8)
    des = [x["des_alt"] for x in c]
    if np.any(np.isfinite(des)):
        axes[0].plot(ts, des, "--", label="Des Alt", lw=0.8, alpha=0.7)
    axes[0].set_ylabel("Alt (m)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    axes[0].set_title(label)

    axes[1].plot(ts, [x["th_o"] for x in c], "C2", lw=0.8)
    axes[1].set_ylabel("Throttle out")
    axes[1].grid(True, alpha=0.3)

    if r:
        tr = np.array([x["t"] for x in r]) - t0
        arr = np.array([x["motors"] for x in r])
        axes[2].plot(tr, np.mean(arr, axis=1), "C0", label="mean PWM", lw=0.8)
        axes[2].fill_between(tr, np.min(arr, axis=1), np.max(arr, axis=1), alpha=0.2, label="min-max spread")
        axes[2].set_ylabel("PWM (us)")
        axes[2].legend()
    axes[2].set_xlabel("Time (s)")
    axes[2].grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main():
    data = parse(LOG)
    parm = data["parm"]
    ctun, rcou, arm, modes = data["ctun"], data["rcou"], data["arm"], data["mode"]
    t_end = ctun[-1]["t"] if ctun else 0
    segs = armed_segs(arm, t_end)

    print("=" * 72)
    print("定高 / 垂直控制参数 (7/31 日志末值)")
    print("=" * 72)
    for k in ALT_PARAM_KEYS:
        if k in parm:
            print(f"  {k:24s} = {parm[k]}")

    print("\n" + "=" * 72)
    print("全程 CTUN 高度统计 (解锁飞行)")
    print("=" * 72)
    for i, (s, e) in enumerate(segs):
        c = [x for x in ctun if s <= x["t"] <= e]
        if len(c) < 20:
            continue
        m = alt_metrics(c)
        print(f"\n  飞行段{i+1} {s:.0f}-{e:.0f}s:")
        print(f"    高度 mean={m['alt_mean']:.2f}m std={m['alt_std']:.3f}m p95|dev|={m['alt_p95']:.3f}m range={m['alt_range']:.2f}m")
        print(f"    高度误差 std={m['err_std']:.3f}m p95|err|={m['err_p95']:.3f}m")
        print(f"    油门输出 std={m['th_std']:.4f} p95|dev|={m['th_p95']:.4f}")
        print(f"    垂直速度 std={m['vel_std']:.3f} m/s")
        print(f"    误差振荡频率 ~{m['osc_hz']:.2f} Hz")

    print("\n" + "=" * 72)
    print("稳定悬停窗口分析 (姿态平稳 AltHold/Loiter >=30s)")
    print("=" * 72)
    wins = hover_windows(ctun, data["att"], modes, segs)
    if not wins:
        print("  未找到足够长的平稳悬停段，改用全程解锁段分析")
        wins = []
        for s, e in segs:
            if e - s > 60:
                c = [x for x in ctun if s <= x["t"] <= e]
                wins.append(dict(t0=s, t1=min(s+60, e), mode="mixed", ctun=c, att=[]))

    for i, w in enumerate(wins[:4]):
        m = alt_metrics(w["ctun"])
        mj = motor_jitter(rcou, w["t0"], w["t1"])
        print(f"\n  窗口{i+1} {w['t0']:.0f}-{w['t1']:.0f}s mode={w['mode']}:")
        print(f"    高度 std={m['alt_std']:.3f}m  p95偏差={m['alt_p95']:.3f}m  误差p95={m['err_p95']:.3f}m")
        print(f"    油门 std={m['th_std']:.4f}  振荡~{m['osc_hz']:.2f}Hz")
        if mj:
            print(f"    电机 mean PWM ~{np.mean(mj['mean_pwm']):.0f}us")
            print(f"    电机同拍 spread mean={mj['per_t_spread_mean']:.1f}us p95={mj['per_t_spread_p95']:.1f}us")
            print(f"    平均油门抖动 |dPWM|/dt p95={mj['jitter_rate_p95']:.0f} us/s  dPWM p95={mj['d_pwm_p95']:.1f}us")
        plot_alt_motor(ctun, rcou, w["t0"], w["t1"], f"AltHold {w['t0']:.0f}s", OUT / f"alt_motor_{i+1}.png")

    # Baro vs CTUN vs GPS alt comparison in best window
    if wins:
        w = wins[0]
        t0, t1 = w["t0"], w["t1"]
        c_alts = np.array([x["alt"] for x in w["ctun"]])
        b = [x for x in data["baro"] if t0 <= x["t"] <= t1]
        g = [x for x in data["gps"] if t0 <= x["t"] <= t1]
        print(f"\n  最佳悬停窗 {t0:.0f}-{t1:.0f}s 多源高度:")
        print(f"    CTUN.Alt std={np.std(c_alts):.3f}m")
        if b:
            ba = np.array([x["alt"] for x in b])
            print(f"    BARO.Alt std={np.std(ba):.3f}m range={np.max(ba)-np.min(ba):.3f}m")
        if g:
            ga = np.array([x["alt"] for x in g])
            print(f"    GPS.Alt  std={np.std(ga):.3f}m range={np.max(ga)-np.min(ga):.3f}m")

    # Reasonableness assessment
    print("\n" + "=" * 72)
    print("合理性评估")
    print("=" * 72)
    if wins:
        m = alt_metrics(wins[0]["ctun"])
        mj = motor_jitter(rcou, wins[0]["t0"], wins[0]["t1"])
        issues = []
        if m["alt_std"] > 0.5:
            issues.append(f"高度std {m['alt_std']:.2f}m 偏大 (>0.5m)")
        elif m["alt_std"] > 0.2:
            issues.append(f"高度std {m['alt_std']:.2f}m 略抖 (>0.2m)")
        else:
            issues.append(f"高度std {m['alt_std']:.2f}m 良好 (<0.2m)")
        if m["osc_hz"] > 0.5:
            issues.append(f"振荡频率 {m['osc_hz']:.2f}Hz 偏高 (可能定高颤抖)")
        elif m["osc_hz"] > 0.25:
            issues.append(f"振荡频率 {m['osc_hz']:.2f}Hz 轻微")
        else:
            issues.append(f"振荡频率 {m['osc_hz']:.2f}Hz 正常")
        if mj and mj["d_pwm_p95"] > 30:
            issues.append(f"油门抖动 dPWM p95={mj['d_pwm_p95']:.0f}us 偏大")
        elif mj:
            issues.append(f"油门抖动 dPWM p95={mj['d_pwm_p95']:.0f}us")
        if mj and mj["per_t_spread_p95"] > 80:
            issues.append(f"电机差速 p95={mj['per_t_spread_p95']:.0f}us (姿态修正引起，大倾角时正常)")
        for x in issues:
            print(f"  - {x}")

    print(f"\n图表: {OUT}")


if __name__ == "__main__":
    main()
