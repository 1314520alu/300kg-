"""Compare flight before vs after ACC tuning on 7/31 log."""
import json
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
OUT = Path(r"C:\Users\alu\Desktop\300kg飞机\charts_acc_tuning")
OUT.mkdir(exist_ok=True)

# Flight 3: before ACC ground tuning; Flight 4: after ACC_R/P_MAX raised
SEG_BEFORE = (848.7, 1429.4)
SEG_AFTER = (1614.8, 1912.5)
ACC_CHANGE_T = 1526.7


def load(path):
    mlog = DFReader.DFReader_text(path)
    t0 = None
    att, rate, rcin, parm = [], [], [], {}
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
        if t == "ATT":
            att.append(dict(t=ts, des_r=m.DesRoll, roll=m.Roll, des_p=m.DesPitch, pitch=m.Pitch))
        elif t == "RATE":
            rate.append(dict(t=ts, r=m.R, p=m.P, dr=m.RDes, dp=m.PDes))
        elif t == "RCIN":
            rcin.append(dict(t=ts, c1=m.C1, c2=m.C2))
        elif t == "PARM":
            parm[m.Name] = m.Value
    return att, rate, rcin, parm


def seg(att, t0, t1):
    return [a for a in att if t0 <= a["t"] <= t1]


def seg_rate(rate, t0, t1):
    return [r for r in rate if t0 <= r["t"] <= t1]


def metrics(att):
    er = np.array([a["des_r"] - a["roll"] for a in att])
    ep = np.array([a["des_p"] - a["pitch"] for a in att])
    rr = np.array([a["roll"] for a in att])
    dr = np.array([a["des_r"] for a in att])
    return {
        "roll_err_p95": float(np.percentile(np.abs(er), 95)),
        "roll_err_std": float(np.std(er)),
        "pitch_err_p95": float(np.percentile(np.abs(ep), 95)),
        "max_roll": float(np.max(np.abs(rr))),
        "max_des_roll": float(np.max(np.abs(dr))),
        "roll_std": float(np.std(rr)),
    }


def stick_events(att, rcin, t0, t1):
    a = seg(att, t0, t1)
    rc = np.array([[x["t"], x["c1"]] for x in rcin if t0 <= x["t"] <= t1])
    if len(rc) < 10:
        return [], []
    med = np.median(rc[:, 1])
    ch1c = rc[:, 1] - med
    overs, settle = [], []
    arr = np.array([[x["t"], x["des_r"], x["roll"]] for x in a])
    for i in range(8, len(arr) - 30):
        t, des, roll = arr[i]
        idx = np.searchsorted(rc[:, 0], t)
        if idx >= len(ch1c) or abs(ch1c[idx]) < 180:
            continue
        if abs(des) < 6:
            continue
        if abs(des - arr[i - 2, 1]) < 1.5:
            continue
        w = arr[i:i + 15, 2] - arr[i:i + 15, 1]
        overs.append(float(np.max(np.abs(w))))
        for j in range(i + 3, min(i + 60, len(arr))):
            idxj = np.searchsorted(rc[:, 0], arr[j, 0])
            if idxj >= len(ch1c):
                break
            if abs(ch1c[idxj]) < 45 and abs(arr[j, 1]) < 4:
                for k in range(j, min(j + 80, len(arr))):
                    if abs(arr[k, 2]) < 3:
                        settle.append(arr[k, 0] - arr[j, 0])
                        break
                break
    return overs, settle


def rate_metrics(rate, t0, t1):
    s = seg_rate(rate, t0, t1)
    if len(s) < 20:
        return None
    dr = np.array([x["dr"] for x in s])
    r = np.array([x["r"] for x in s])
    t = np.array([x["t"] for x in s])
    valid = np.isfinite(dr)
    dr, r, t = dr[valid], r[valid], t[valid]
    lag = dr - r
    # measured angular acceleration from actual rate
    drdt = np.diff(r) / np.diff(t)
    ddesdt = np.diff(dr) / np.diff(t)
    return {
        "lag_p95": float(np.percentile(np.abs(lag), 95)),
        "lag_mean": float(np.mean(np.abs(lag))),
        "max_des_r": float(np.max(np.abs(dr))),
        "max_r": float(np.max(np.abs(r))),
        "max_drdt": float(np.percentile(np.abs(drdt), 99)),
        "max_ddesdt": float(np.percentile(np.abs(ddesdt), 99)),
        "rise_time_30": rise_time(t, r, 30),
        "rise_time_60": rise_time(t, r, 60),
    }


def rise_time(t, r, target):
    """Time from |r|<5 to first |r|>=target."""
    events = []
    for i in range(5, len(t) - 5):
        if abs(r[i - 1]) < 5 and abs(r[i]) >= target:
            # find when we crossed 5
            for j in range(i - 1, max(i - 50, 0), -1):
                if abs(r[j]) < 5:
                    events.append(t[i] - t[j])
                    break
    return float(np.median(events)) if events else float("nan")


def plot_overlay(att, rate, seg_a, seg_b, out):
    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=False)

    for ax, key_des, key_act, ylab, title in [
        (axes[0], "des_r", "roll", "Roll (deg)", "Roll angle tracking"),
        (axes[1], "dr", "r", "Roll rate (deg/s)", "Roll rate (RATE message)"),
    ]:
        if key_des == "dr":
            for label, (t0, t1), color in [("Before ACC", seg_a, "C0"), ("After ACC", seg_b, "C2")]:
                s = seg_rate(rate, t0, t1)
                ts = np.array([x["t"] for x in s]) - t0
                ax.plot(ts, [x["dr"] for x in s], color=color, ls="--", alpha=0.6, lw=0.8)
                ax.plot(ts, [x["r"] for x in s], color=color, lw=0.8, label=label)
        else:
            for label, (t0, t1), color in [("Before ACC", seg_a, "C0"), ("After ACC", seg_b, "C2")]:
                s = seg(att, t0, t1)
                ts = np.array([x["t"] for x in s]) - t0
                ax.plot(ts, [x[key_des] for x in s], color=color, ls="--", alpha=0.6, lw=0.8)
                ax.plot(ts, [x[key_act] for x in s], color=color, lw=0.8, label=label)
        ax.set_ylabel(ylab)
        ax.set_title(title)
        ax.legend(loc="upper right")
        ax.grid(True, alpha=0.3)

    # Error distribution
    for label, (t0, t1), color in [("Before ACC", seg_a, "C0"), ("After ACC", seg_b, "C2")]:
        s = seg(att, t0, t1)
        err = np.array([x["des_r"] - x["roll"] for x in s])
        axes[2].hist(err, bins=40, alpha=0.5, color=color, label=label, density=True)
    axes[2].set_xlabel("Roll error (deg)")
    axes[2].set_ylabel("Density")
    axes[2].set_title("Roll tracking error distribution")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_maneuver_zoom(att, rate, rcin, t_center, window, label, out):
    t0, t1 = t_center - 3, t_center + 8
    s_att = seg(att, t0, t1)
    s_rate = seg_rate(rate, t0, t1)
    if len(s_att) < 10:
        return
    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    ts = np.array([x["t"] for x in s_att]) - t0
    ax0.plot(ts, [x["des_r"] for x in s_att], "C1--", label="Des roll")
    ax0.plot(ts, [x["roll"] for x in s_att], "C0", label="Act roll")
    ax0.set_ylabel("deg")
    ax0.set_title(f"{label} maneuver @ t={t_center:.0f}s")
    ax0.legend()
    ax0.grid(True, alpha=0.3)
    if s_rate:
        tsr = np.array([x["t"] for x in s_rate]) - t0
        ax1.plot(tsr, [x["dr"] for x in s_rate], "C1--", label="Des rate")
        ax1.plot(tsr, [x["r"] for x in s_rate], "C0", label="Act rate")
        ax1.set_ylabel("deg/s")
        ax1.set_xlabel("time (s)")
        ax1.legend()
        ax1.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def find_big_maneuver(att, t0, t1):
    s = seg(att, t0, t1)
    idx = int(np.argmax([abs(x["roll"]) for x in s]))
    return s[idx]["t"]


def main():
    att, rate, rcin, parm = load(LOG)
    att_old, rate_old, rcin_old, parm_old = load(LOG_OLD)

    mb = metrics(seg(att, *SEG_BEFORE))
    ma = metrics(seg(att, *SEG_AFTER))
    rb = rate_metrics(rate, *SEG_BEFORE)
    ra = rate_metrics(rate, *SEG_AFTER)

    ovs_b, stl_b = stick_events(att, rcin, *SEG_BEFORE)
    ovs_a, stl_a = stick_events(att, rcin, *SEG_AFTER)

    print("=" * 72)
    print("7/31 角加速度调参前后对比")
    print(f"  调参前飞行: {SEG_BEFORE[0]:.0f}-{SEG_BEFORE[1]:.0f}s  (ACC_R={80}, ACC_P={80})")
    print(f"  地面调参:   t={ACC_CHANGE_T:.0f}s  ACC_R 80->100, ACC_P 80->120")
    print(f"  调参后飞行: {SEG_AFTER[0]:.0f}-{SEG_AFTER[1]:.0f}s  (ACC_R={parm.get('ATC_ACC_R_MAX')}, ACC_P={parm.get('ATC_ACC_P_MAX')})")
    print("=" * 72)

    print("\n姿态跟踪:")
    for k in ["roll_err_p95", "roll_err_std", "max_roll", "max_des_roll"]:
        b, a = mb[k], ma[k]
        pct = (b - a) / b * 100 if b else 0
        better = "改善" if (k != "max_des_roll" and a < b) or (k == "max_des_roll" and a >= b) else "变化"
        print(f"  {k:18s}  {b:6.2f} -> {a:6.2f}  ({pct:+.0f}%, {better})")

    print("\n角速度环 (RATE):")
    if rb and ra:
        for k in ["lag_p95", "lag_mean", "max_des_r", "max_r", "max_drdt", "rise_time_30", "rise_time_60"]:
            print(f"  {k:18s}  {rb[k]:8.2f} -> {ra[k]:8.2f}")

    print("\n机动过冲 & 松杆回正:")
    if ovs_b:
        print(f"  过冲  before: mean={np.mean(ovs_b):.2f} p95={np.percentile(ovs_b,95):.2f} n={len(ovs_b)}")
    if ovs_a:
        print(f"  过冲  after:  mean={np.mean(ovs_a):.2f} p95={np.percentile(ovs_a,95):.2f} n={len(ovs_a)}")
    if stl_b:
        print(f"  回正  before: median={np.median(stl_b):.2f}s p95={np.percentile(stl_b,95):.2f}s")
    if stl_a:
        print(f"  回正  after:  median={np.median(stl_a):.2f}s p95={np.percentile(stl_a,95):.2f}s")

    acc_r = float(parm.get("ATC_ACC_R_MAX", 100))
    acc_p = float(parm.get("ATC_ACC_P_MAX", 120))
    print("\n理论加速时间 (input shaping):")
    for v_old, v_new, name in [(80, acc_r, "Roll ACC"), (80, acc_p, "Pitch ACC")]:
        print(f"  {name}: 0->60 deg/s  {60/v_old:.2f}s -> {60/v_new:.2f}s  (快 {(1-v_old/v_new)*100:.0f}%)")

    # vs 7/30
    old_seg = (107, 1451)  # main flight from previous log
    mo = metrics(seg(att_old, *old_seg))
    print("\nvs 7/30 主飞行段:")
    for k in ["roll_err_p95", "max_roll"]:
        print(f"  {k}: 7/30={mo[k]:.2f}  7/31-after={ma[k]:.2f}")

    plot_overlay(att, rate, SEG_BEFORE, SEG_AFTER, OUT / "before_after_overlay.png")

    tb = find_big_maneuver(att, *SEG_BEFORE)
    ta = find_big_maneuver(att, *SEG_AFTER)
    plot_maneuver_zoom(att, rate, rcin, tb, 10, "Before ACC", OUT / "maneuver_before.png")
    plot_maneuver_zoom(att, rate, rcin, ta, 10, "After ACC", OUT / "maneuver_after.png")

    # Bar chart
    keys = ["roll_err_p95", "lag_p95", "rise_time_30"]
    labels = ["Roll err p95", "Rate lag p95", "Rise to 30deg/s"]
    if rb and ra:
        fig, ax = plt.subplots(figsize=(8, 5))
        x = np.arange(3)
        bv = [mb["roll_err_p95"], rb["lag_p95"], rb["rise_time_30"]]
        av = [ma["roll_err_p95"], ra["lag_p95"], ra["rise_time_30"]]
        ax.bar(x - 0.2, bv, 0.4, label="Before ACC", color="C0")
        ax.bar(x + 0.2, av, 0.4, label="After ACC", color="C2")
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.legend()
        ax.set_title("7/31: Before vs After ACC tuning")
        ax.grid(True, axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(OUT / "acc_tuning_bars.png", dpi=150)
        plt.close(fig)

    summary = dict(before=mb, after=ma, rate_before=rb, rate_after=ra,
                   overshoot_before=ovs_b, overshoot_after=ovs_a,
                   settle_before=stl_b, settle_after=stl_a, params=dict(parm))
    with open(OUT / "acc_compare.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=str)

    print(f"\nCharts: {OUT}")


if __name__ == "__main__":
    main()
