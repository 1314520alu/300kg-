"""Analyze angular-acceleration tuning flight vs previous log."""
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pymavlink import DFReader

LOG_NEW = r"C:\Users\alu\Desktop\300kg飞机\2026-07-31 09-23-15(第一次飞行 调整角加速度).log"
LOG_OLD = r"C:\Users\alu\Desktop\300kg飞机\2026-07-30 19-42-01(第一次上电试飞).log"
OUT_DIR = Path(r"C:\Users\alu\Desktop\300kg飞机\charts_acc_tuning")
OUT_DIR.mkdir(exist_ok=True)

ACC_KEYS = [
    "ATC_ACC_R_MAX", "ATC_ACC_P_MAX", "ATC_ACC_Y_MAX",
    "ATC_INPUT_TC", "ATC_ANG_RLL_P", "ATC_ANG_PIT_P",
    "ATC_RATE_R_MAX", "ATC_RATE_P_MAX",
    "ATC_RAT_RLL_P", "ATC_RAT_RLL_I", "ATC_RAT_RLL_D",
    "ATC_RAT_PIT_P", "ATC_RAT_PIT_I", "ATC_RAT_PIT_D",
    "ATC_THR_MIX_MIN", "ATC_THR_MIX_MAX", "ATC_ANGLE_MAX",
    "MOT_THST_HOVER",
]


def parse_log(path):
    mlog = DFReader.DFReader_text(path)
    t0_us = None
    att, rate, rcin, parm_events, arm_events, mode_events, gps = [], [], [], [], [], [], []

    while True:
        m = mlog.recv_match(blocking=False)
        if m is None:
            break
        if not hasattr(m, "TimeUS"):
            continue
        if t0_us is None:
            t0_us = m.TimeUS
        ts = (m.TimeUS - t0_us) / 1e6
        t = m.get_type()
        if t == "ATT":
            att.append({
                "t": ts, "des_roll": m.DesRoll, "roll": m.Roll,
                "des_pitch": m.DesPitch, "pitch": m.Pitch,
                "err_r": m.DesRoll - m.Roll, "err_p": m.DesPitch - m.Pitch,
            })
        elif t == "RATE":
            rate.append({
                "t": ts, "r": m.R, "p": m.P,
                "des_r": m.RDes,
                "des_p": m.PDes,
            })
        elif t == "RCIN":
            rcin.append({"t": ts, "ch1": m.C1, "ch2": m.C2})
        elif t == "PARM":
            parm_events.append({"t": ts, "name": m.Name, "val": m.Value})
        elif t == "ARM":
            arm_events.append({"t": ts, "armed": m.ArmState})
        elif t == "MODE":
            mode_events.append({"t": ts, "mode": m.Mode if isinstance(m.Mode, str) else str(m.Mode)})
        elif t == "GPS" and m.I == 0:
            gps.append({"t": ts, "spd": m.Spd, "alt": m.Alt})

    final_parm = {}
    for e in parm_events:
        final_parm[e["name"]] = e["val"]
    return {
        "att": att, "rate": rate, "rcin": rcin, "parm_events": parm_events,
        "arm_events": arm_events, "mode_events": mode_events, "gps": gps,
        "final_parm": final_parm,
    }


def build_changes(parm_events, keys=None):
    last = {}
    changes = []
    for e in parm_events:
        name = e["name"]
        if keys and name not in keys and not name.startswith("ATC_"):
            continue
        val, t = e["val"], e["t"]
        if name not in last:
            last[name] = val
            continue
        if val != last[name]:
            changes.append({"t": t, "name": name, "old": last[name], "new": val})
            last[name] = val
    return changes


def is_armed(t, arm_events):
    armed = False
    for e in arm_events:
        if e["t"] > t:
            break
        armed = e["armed"] == 1
    return armed


def armed_segments(arm_events, t_end):
    segs, armed, start = [], False, None
    for e in arm_events:
        if e["armed"] == 1 and not armed:
            armed, start = True, e["t"]
        elif e["armed"] == 0 and armed:
            armed = False
            segs.append((start, e["t"]))
    if armed and start is not None:
        segs.append((start, t_end))
    return segs


def metrics(att, t0, t1):
    s = [a for a in att if t0 <= a["t"] <= t1]
    if len(s) < 20:
        return None
    er = np.array([x["err_r"] for x in s])
    ep = np.array([x["err_p"] for x in s])
    dr = np.array([x["des_roll"] for x in s])
    rr = np.array([x["roll"] for x in s])
    return {
        "n": len(s),
        "roll_err_p95": float(np.percentile(np.abs(er), 95)),
        "roll_err_std": float(np.std(er)),
        "pitch_err_p95": float(np.percentile(np.abs(ep), 95)),
        "roll_std": float(np.std(rr)),
        "max_roll": float(np.max(np.abs(rr))),
        "big_des_frac": float(np.mean(np.abs(dr) > 10)),
    }


def stick_center(rcin):
    rc = np.array([[x["t"], x["ch1"], x["ch2"]] for x in rcin])
    med = np.median(rc[(rc[:, 0] > 30) & (rc[:, 0] < 300), 1])
    return rc, rc[:, 1] - med, rc[:, 2] - np.median(rc[(rc[:, 0] > 30) & (rc[:, 0] < 300), 2])


def overshoot_events(att, rcin):
    a = np.array([[x["t"], x["des_roll"], x["roll"]] for x in att])
    rc, ch1c, _ = stick_center(rcin)
    overs = []
    settle = []
    for i in range(10, len(a) - 40):
        t, des, roll = a[i]
        idx = np.searchsorted(rc[:, 0], t)
        if idx >= len(ch1c) or abs(ch1c[idx]) < 200:
            continue
        if abs(des) < 8:
            continue
        # rising edge into maneuver
        if abs(des - a[i - 3, 1]) < 2:
            continue
        w = a[i:i + 20]
        delta = w[:, 2] - w[:, 1]
        overs.append(float(np.max(np.abs(delta))))
        # settle after stick center
        for j in range(i + 5, min(i + 80, len(a))):
            tj = a[j, 0]
            idxj = np.searchsorted(rc[:, 0], tj)
            if idxj >= len(ch1c):
                break
            if abs(ch1c[idxj]) < 50 and abs(a[j, 1]) < 4:
                for k in range(j, min(j + 100, len(a))):
                    if abs(a[k, 2]) < 3:
                        settle.append(a[k, 0] - a[j, 0])
                        break
                break
    return overs, settle


def rate_lag_stats(rate, t0, t1):
    s = [x for x in rate if t0 <= x["t"] <= t1]
    if len(s) < 20:
        return None
    dr = np.array([x["des_r"] for x in s])
    r = np.array([x["r"] for x in s])
    lag = dr - r
    valid = np.isfinite(lag)
    if np.sum(valid) < 10:
        return None
    lag = lag[valid]
    t = np.array([x["t"] for x in s])[valid]
    dlag = np.diff(lag) / np.diff(t)
  # angular accel proxy from rate error change
    return {
        "lag_p95": float(np.percentile(np.abs(lag), 95)),
        "lag_std": float(np.std(lag)),
        "max_des_r": float(np.nanmax(np.abs(dr))),
        "max_r": float(np.nanmax(np.abs(r))),
    }


def plot_roll_timeline(data, label, out):
    att = data["att"]
    t = np.array([a["t"] for a in att])
    des = np.array([a["des_roll"] for a in att])
    roll = np.array([a["roll"] for a in att])
    segs = armed_segments(data["arm_events"], t[-1])

    fig, axes = plt.subplots(2, 1, figsize=(14, 7), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    ax0, ax1 = axes
    ax0.plot(t, des, "C1--", alpha=0.7, linewidth=0.8, label="期望 Roll")
    ax0.plot(t, roll, "C0", linewidth=0.8, label="实际 Roll")
    for s, e in segs:
        ax0.axvspan(s, e, color="green", alpha=0.06)
    changes = build_changes(data["parm_events"])
    acc_changes = [c for c in changes if "ACC" in c["name"] or c["name"] in ("ATC_INPUT_TC", "ATC_ANG_RLL_P")]
    for c in acc_changes:
        ax0.axvline(c["t"], color="red", alpha=0.5, linestyle=":")
        ax0.text(c["t"], ax0.get_ylim()[1] * 0.95, f"{c['name']}\n{c['old']}→{c['new']}", fontsize=7, rotation=90, va="top")
    ax0.set_ylabel("Roll (°)")
    ax0.set_title(f"{label} — Roll 期望 vs 实际")
    ax0.legend(loc="upper right")
    ax0.grid(True, alpha=0.3)

    err = des - roll
    ax1.plot(t, err, "C3", linewidth=0.7)
    ax1.axhline(0, color="k", lw=0.5)
    ax1.set_ylabel("误差 (°)")
    ax1.set_xlabel("时间 (s)")
    ax1.set_title("Roll 跟踪误差")
    ax1.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_rate_compare(data, windows, label, out):
    rate = data["rate"]
    if not rate:
        return
    fig, axes = plt.subplots(len(windows), 1, figsize=(12, 3 * len(windows)), sharex=False)
    if len(windows) == 1:
        axes = [axes]
    for ax, (name, t0, t1) in zip(axes, windows):
        s = [x for x in rate if t0 <= x["t"] <= t1]
        ts = np.array([x["t"] for x in s])
        ax.plot(ts, [x["des_r"] for x in s], "C1--", label="期望角速", linewidth=1)
        ax.plot(ts, [x["r"] for x in s], "C0", label="实际角速", linewidth=1)
        ax.set_title(f"{label} — {name} ({t0:.0f}-{t1:.0f}s)")
        ax.set_ylabel("°/s")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right")
    axes[-1].set_xlabel("时间 (s)")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_compare_bars(old_m, new_m, out):
    keys = ["roll_err_p95", "roll_err_std", "pitch_err_p95", "max_roll"]
    labels = ["Roll误差p95", "Roll误差std", "Pitch误差p95", "最大|Roll|"]
    x = np.arange(len(keys))
    w = 0.35
    fig, ax = plt.subplots(figsize=(10, 5))
    old_v = [old_m[k] for k in keys]
    new_v = [new_m[k] for k in keys]
    ax.bar(x - w/2, old_v, w, label="7/30 试飞 (ACC_R=80)", color="C0")
    ax.bar(x + w/2, new_v, w, label="7/31 角加速度调参后", color="C2")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("度 (°)")
    ax.set_title("解锁飞行全程 — 姿态指标对比")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    for i, (o, n) in enumerate(zip(old_v, new_v)):
        pct = (o - n) / o * 100 if o else 0
        ax.text(i, max(o, n) + 0.3, f"{pct:+.0f}%", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main():
    print("Parsing logs...")
    new = parse_log(LOG_NEW)
    old = parse_log(LOG_OLD)

    new_t_end = new["att"][-1]["t"]
    old_t_end = old["att"][-1]["t"]
    new_segs = armed_segments(new["arm_events"], new_t_end)
    old_segs = armed_segments(old["arm_events"], old_t_end)

    print("\n" + "=" * 70)
    print("7/31 飞行 — 参数变更时间线")
    print("=" * 70)
    changes = build_changes(new["parm_events"])
    acc_changes = [c for c in changes if "ACC" in c["name"] or c["name"].startswith("ATC_ANG") or c["name"] == "ATC_INPUT_TC"]
    for c in acc_changes:
        armed = "飞行中" if is_armed(c["t"], new["arm_events"]) else "地面"
        print(f"  t={c['t']:.1f}s [{armed}] {c['name']}: {c['old']} → {c['new']}")

    print("\n" + "=" * 70)
    print("关键参数对比 (日志末值)")
    print("=" * 70)
    for k in ACC_KEYS:
        ov = old["final_parm"].get(k, "-")
        nv = new["final_parm"].get(k, "-")
        mark = "  ← 变更" if ov != nv and ov != "-" else ""
        print(f"  {k:22s}  旧={ov}  新={nv}{mark}")

    # Phase comparison within new log
    print("\n" + "=" * 70)
    print("7/31 调参前后对比 (飞行中)")
    print("=" * 70)
    in_flight_acc = [c for c in acc_changes if is_armed(c["t"], new["arm_events"])]
    phase_results = []
    if in_flight_acc:
        t_change = in_flight_acc[0]["t"]
        before = metrics(new["att"], t_change - 30, t_change - 2)
        after = metrics(new["att"], t_change + 5, min(t_change + 35, new_t_end))
        if before and after:
            phase_results.append({"before": before, "after": after, "t": t_change})
            for k in ["roll_err_p95", "roll_err_std", "max_roll"]:
                b, a = before[k], after[k]
                arrow = "改善" if a < b else "变差"
                print(f"  {k}: {b:.2f} → {a:.2f} ({arrow})")
    else:
        print("  未检测到飞行中 ACC 变更，使用解锁全程对比")

    # Full flight comparison
    def seg_metrics(data, segs):
        ms = [metrics(data["att"], s, e) for s, e in segs]
        ms = [m for m in ms if m]
        if not ms:
            return None
        out = {}
        for k in ms[0]:
            out[k] = float(np.mean([m[k] for m in ms]))
        return out

    new_fm = seg_metrics(new, new_segs)
    old_fm = seg_metrics(old, old_segs)

    print("\n" + "=" * 70)
    print("两次试飞解锁时段对比")
    print("=" * 70)
    if new_fm and old_fm:
        for k in ["roll_err_p95", "roll_err_std", "pitch_err_p95", "max_roll", "roll_std"]:
            print(f"  {k:16s}  7/30={old_fm[k]:.2f}  7/31={new_fm[k]:.2f}  Δ={new_fm[k]-old_fm[k]:+.2f}")

    # Overshoot / settle
    print("\n" + "=" * 70)
    print("机动响应: 过冲 & 松杆回正")
    print("=" * 70)
    for label, data in [("7/30", old), ("7/31", new)]:
        if not data["rcin"]:
            continue
        ovs, stl = overshoot_events(data["att"], data["rcin"])
        if ovs:
            print(f"  {label} 过冲: mean={np.mean(ovs):.2f}° p95={np.percentile(ovs,95):.2f}° n={len(ovs)}")
        if stl:
            print(f"  {label} 松杆回正: median={np.median(stl):.2f}s p95={np.percentile(stl,95):.2f}s n={len(stl)}")

    # Rate lag in big maneuver windows - find biggest roll in each log
    def big_window(data):
        att = data["att"]
        rolls = [(a["t"], abs(a["roll"])) for a in att]
        t_peak = max(rolls, key=lambda x: x[1])[0]
        return t_peak - 5, t_peak + 8

    print("\n" + "=" * 70)
    print("大机动段角速度环")
    print("=" * 70)
    for label, data in [("7/30", old), ("7/31", new)]:
        t0, t1 = big_window(data)
        rs = rate_lag_stats(data["rate"], t0, t1)
        if rs:
            print(f"  {label} t={t0:.0f}-{t1:.0f}s: des_max={rs['max_des_r']:.1f}°/s act_max={rs['max_r']:.1f}°/s lag_p95={rs['lag_p95']:.1f}°/s")

    acc_new = float(new["final_parm"].get("ATC_ACC_R_MAX", 0))
    acc_old = float(old["final_parm"].get("ATC_ACC_R_MAX", 80))
    ang_p = float(new["final_parm"].get("ATC_ANG_RLL_P", 3))
    print("\n" + "=" * 70)
    print("ATC_ACC_R_MAX 物理含义")
    print("=" * 70)
    print(f"  7/30: {acc_old} deg/s2  ->  60 deg/s accel min {60/acc_old:.2f}s")
    print(f"  7/31: {acc_new} deg/s2  ->  60 deg/s accel min {60/acc_new:.2f}s" if acc_new else "  7/31: N/A")
    if acc_new:
        print(f"  理论加速时间缩短: {(60/acc_old - 60/acc_new):.2f}s ({(1-acc_old/acc_new)*100:.0f}%)" if acc_new > acc_old else "")

    # Plots
    plot_roll_timeline(new, "7/31 角加速度调参", OUT_DIR / "roll_timeline_new.png")
    plot_roll_timeline(old, "7/30 试飞", OUT_DIR / "roll_timeline_old.png")
    if new_fm and old_fm:
        plot_compare_bars(old_fm, new_fm, OUT_DIR / "metrics_compare.png")

    # Rate plots for new log phases
    if new_segs:
        s0, e0 = new_segs[0]
        mid = (s0 + e0) / 2
        windows = [("前半段", s0, mid), ("后半段", mid, e0)]
        if in_flight_acc:
            tc = in_flight_acc[0]["t"]
            windows = [("调参前", max(s0, tc - 25), tc - 2), ("调参后", tc + 5, min(e0, tc + 30))]
        plot_rate_compare(new, windows, "7/31", OUT_DIR / "rate_compare_new.png")

    summary = {
        "acc_old": acc_old, "acc_new": acc_new,
        "old_fm": old_fm, "new_fm": new_fm,
        "changes": acc_changes,
        "charts": [str(p) for p in OUT_DIR.glob("*.png")],
    }
    with open(OUT_DIR / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\n图表已保存至: {OUT_DIR}")
    for p in sorted(OUT_DIR.glob("*.png")):
        print(f"  {p.name}")


if __name__ == "__main__":
    main()
