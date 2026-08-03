"""Analyze PID feel: softness, return-to-center, overshoot from flight logs."""
import json
import sys
from pathlib import Path

import numpy as np
from pymavlink import DFReader

sys.stdout.reconfigure(encoding="utf-8")

LOGS = [
    ("7/30 首飞", r"C:\Users\alu\Desktop\300kg飞机\2026-07-30 19-42-01(第一次上电试飞).log", (108, 1451)),
    ("7/31 调参后", r"C:\Users\alu\Desktop\300kg飞机\2026-07-31 09-23-15(第一次飞行 调整角加速度).log", (1615, 1912)),
    ("7/31 调参前", r"C:\Users\alu\Desktop\300kg飞机\2026-07-31 09-23-15(第一次飞行 调整角加速度).log", (849, 1429)),
]

ATC_KEYS = [
    "ATC_RAT_RLL_P", "ATC_RAT_RLL_I", "ATC_RAT_RLL_D",
    "ATC_RAT_PIT_P", "ATC_RAT_PIT_I", "ATC_RAT_PIT_D",
    "ATC_ANG_RLL_P", "ATC_ANG_PIT_P", "ATC_INPUT_TC",
    "ATC_RATE_R_MAX", "ATC_RATE_P_MAX", "ATC_ACC_R_MAX", "ATC_ACC_P_MAX",
    "ATC_ANGLE_MAX", "LOIT_SPEED_MS", "LOIT_BRK_ACC_M", "LOIT_ACC_MAX_M",
    "PSC_NE_VEL_P", "PSC_NE_VEL_I", "PSC_NE_POS_P", "PSC_NE_VEL_D",
]


def load(path):
    mlog = DFReader.DFReader_text(path)
    t0 = None
    att, rate, rcin, pidr, parm = [], [], [], [], {}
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
        elif t == "PIDR":
            pidr.append(dict(t=ts, tar=m.Tar, act=m.Act, err=m.Err))
        elif t == "PARM":
            parm[m.Name] = m.Value
    return att, rate, rcin, pidr, parm


def seg(data, t0, t1):
    return [x for x in data if t0 <= x["t"] <= t1]


def rate_saturation(rate, t0, t1, limit):
    s = seg(rate, t0, t1)
    if not s:
        return None
    dr = np.abs([x["dr"] for x in s])
    r = np.abs([x["r"] for x in s])
    return {
        "des_at_limit_pct": float(np.mean(dr >= limit * 0.95) * 100),
        "act_at_limit_pct": float(np.mean(r >= limit * 0.95) * 100),
        "max_des": float(np.max(dr)),
        "max_act": float(np.max(r)),
        "lag_p95": float(np.percentile(np.abs([x["dr"] - x["r"] for x in s]), 95)),
        "lag_mean": float(np.mean(np.abs([x["dr"] - x["r"] for x in s]))),
    }


def overshoot_events(att, rcin, t0, t1):
    a = seg(att, t0, t1)
    rc = np.array([[x["t"], x["c1"], x["c2"]] for x in rcin if t0 <= x["t"] <= t1])
    if len(rc) < 10 or len(a) < 30:
        return []
    med1, med2 = np.median(rc[:, 1]), np.median(rc[:, 2])
    events = []
    arr = np.array([[x["t"], x["des_r"], x["roll"], x["des_p"], x["pitch"]] for x in a])
    for i in range(10, len(arr) - 40):
        t = arr[i, 0]
        idx = np.searchsorted(rc[:, 0], t)
        if idx >= len(rc):
            continue
        stick_r = rc[idx, 1] - med1
        stick_p = rc[idx, 2] - med2
        # stick release: was deflected, now near center
        if idx < 5:
            continue
        prev_stick = rc[idx - 3, 1] - med1
        if abs(prev_stick) < 120 or abs(stick_r) > 60:
            continue
        if abs(arr[i, 1]) < 3:
            continue
        # measure overshoot in next 2s after release
        w = arr[i:i + 80]
        if len(w) < 20:
            continue
        err = w[:, 2] - w[:, 1]
        overs = float(np.max(np.abs(err)))
        settle_t = None
        for j, row in enumerate(w):
            if abs(row[2]) < 2 and abs(row[1]) < 3:
                settle_t = row[0] - t
                break
        events.append(dict(overshoot=overs, settle=settle_t, stick_mag=abs(prev_stick)))
    return events


def stick_to_des_lag(att, rcin, t0, t1):
    """Estimate input smoothing lag: RC stick vs desired angle."""
    a = seg(att, t0, t1)
    rc = np.array([[x["t"], x["c1"]] for x in rcin if t0 <= x["t"] <= t1])
    if len(rc) < 20:
        return None
    med = np.median(rc[:, 1])
    # find stick step events
    lags = []
    for i in range(5, len(rc) - 5):
        delta = rc[i, 1] - rc[i - 3, 1]
        if abs(delta) < 80:
            continue
        t_step = rc[i, 0]
        # find when des_roll starts moving
        for a_pt in a:
            if a_pt["t"] < t_step:
                continue
            if abs(a_pt["des_r"]) > 2:
                lags.append(a_pt["t"] - t_step)
                break
    return float(np.median(lags)) if lags else None


def pid_noise(pidr, t0, t1):
    s = seg(pidr, t0, t1)
    if len(s) < 50:
        return None
    err = np.array([x["err"] for x in s])
    return {
        "err_std": float(np.std(err)),
        "err_p95": float(np.percentile(np.abs(err), 95)),
    }


def main():
    print("=" * 72)
    print("PID / 手感综合分析：偏软、回中慢、过冲")
    print("=" * 72)

    all_results = []
    for label, path, (t0, t1) in LOGS:
        att, rate, rcin, pidr, parm = load(path)
        lim = float(parm.get("ATC_RATE_R_MAX", 60))
        rs = rate_saturation(rate, t0, t1, lim)
        ovs = overshoot_events(att, rcin, t0, t1)
        pn = pid_noise(pidr, t0, t1)
        lag = stick_to_des_lag(att, rcin, t0, t1)

        att_s = seg(att, t0, t1)
        er = np.array([x["des_r"] - x["roll"] for x in att_s])
        mb = {
            "roll_err_p95": float(np.percentile(np.abs(er), 95)),
            "roll_err_std": float(np.std(er)),
        }

        print(f"\n### {label}  [{t0:.0f}-{t1:.0f}s]")
        print("关键参数:")
        for k in ATC_KEYS:
            if k in parm:
                print(f"  {k:22s} = {parm[k]}")

        if rs:
            print("\n角速度环瓶颈:")
            print(f"  期望角速度顶限 {lim} deg/s 占比: {rs['des_at_limit_pct']:.1f}%")
            print(f"  实际角速度顶限占比:           {rs['act_at_limit_pct']:.1f}%")
            print(f"  max DesR={rs['max_des']:.1f}  max R={rs['max_act']:.1f}")
            print(f"  角速度跟踪滞后 lag_p95={rs['lag_p95']:.1f} deg/s  mean={rs['lag_mean']:.1f}")

        print(f"\n姿态跟踪: roll_err p95={mb['roll_err_p95']:.2f}° std={mb['roll_err_std']:.2f}°")

        if ovs:
            ovs_vals = [e["overshoot"] for e in ovs]
            stl = [e["settle"] for e in ovs if e["settle"] is not None]
            print(f"\n松杆回正事件 n={len(ovs)}:")
            print(f"  过冲: mean={np.mean(ovs_vals):.2f}° p95={np.percentile(ovs_vals,95):.2f}° max={np.max(ovs_vals):.2f}°")
            if stl:
                print(f"  回正时间: median={np.median(stl):.2f}s p95={np.percentile(stl,95):.2f}s")

        if pn:
            print(f"\nPIDR: err_std={pn['err_std']:.3f} err_p95={pn['err_p95']:.1f}")

        if lag is not None:
            print(f"\n杆量→期望角延迟(中位): {lag*1000:.0f} ms  (ATC_INPUT_TC 越大越软)")

        all_results.append(dict(label=label, rs=rs, mb=mb, ovs=ovs, parm={k: parm.get(k) for k in ATC_KEYS}))

    # Diagnosis
    print("\n" + "=" * 72)
    print("诊断结论")
    print("=" * 72)
    latest = all_results[-2]  # 7/31 after
    p = latest["parm"]
    rs = latest["rs"]

    issues = []
    if rs and rs["des_at_limit_pct"] > 5:
        issues.append(f"① 角速度上限 ATC_RATE_R_MAX={p.get('ATC_RATE_R_MAX')} 已频繁触顶 ({rs['des_at_limit_pct']:.0f}%)，机动被限速→手感偏软")
    if float(p.get("ATC_INPUT_TC", 0.3)) >= 0.25:
        issues.append(f"② ATC_INPUT_TC={p.get('ATC_INPUT_TC')} 偏大，杆输入被平滑→跟手慢、回中慢")
    if float(p.get("ATC_ANG_RLL_P", 3)) >= 3.5:
        issues.append(f"③ ATC_ANG_RLL_P={p.get('ATC_ANG_RLL_P')} 偏高，姿态环激进→易过冲")
    if rs and rs["lag_p95"] > 15:
        issues.append(f"④ 角速度环跟踪滞后 {rs['lag_p95']:.0f} deg/s，Rate PID 或限速不足")
    if float(p.get("LOIT_SPEED_MS", 12.5)) > 6:
        issues.append(f"⑤ LOIT_SPEED_MS={p.get('LOIT_SPEED_MS')} 偏大，位置回中惯性大→冲过头")

    for x in issues:
        print(f"  {x}")

    print("\n建议调参顺序 (一次改一项，短悬停验证):")
    recs = [
        ("ATC_RATE_R_MAX", "60 → 75", "解除角速度瓶颈，提升跟手（优先）"),
        ("ATC_RATE_P_MAX", "60 → 75", "与横滚同步"),
        ("ATC_INPUT_TC", "0.30 → 0.20", "减少输入平滑，回中更快"),
        ("ATC_ACC_R_MAX", "100 → 120", "加快角加速度（若未触顶）"),
        ("ATC_RAT_RLL_D", "0.018 → 0.022", "抑制过冲，不增 P"),
        ("ATC_ANG_RLL_P", "3.5 → 3.0", "减姿态过冲（若 D 不够）"),
        ("LOIT_SPEED_MS", "→ 4.0", "位置回中减速，减冲过头"),
    ]
    for name, change, why in recs:
        print(f"  {name:20s} {change:12s}  # {why}")

    out = Path(r"C:\Users\alu\Desktop\300kg飞机\charts_acc_tuning\pid_feel_report.txt")
    with open(out, "w", encoding="utf-8") as f:
        f.write(json.dumps(all_results, ensure_ascii=False, indent=2, default=str))
    print(f"\n报告: {out}")


if __name__ == "__main__":
    main()
