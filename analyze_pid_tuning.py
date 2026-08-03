"""Correlate in-flight PID parameter changes with attitude performance."""
import numpy as np
from pymavlink import DFReader

LOG_PATH = r"C:\Users\alu\Desktop\300kg飞机\2026-07-30 19-42-01(1).log"
WINDOW_BEFORE = 25  # seconds before change
WINDOW_AFTER = 25   # seconds after change
SETTLE_SKIP = 5   # skip first N seconds after change


def parse_log():
    mlog = DFReader.DFReader_text(LOG_PATH)
    t0_us = None
    att, rate, pidr, pidp, pidy, parm_events, arm_events, mode_events = [], [], [], [], [], [], [], []

    while True:
        m = mlog.recv_match(blocking=False)
        if m is None:
            break
        if not hasattr(m, "TimeUS"):
            continue
        t = m.get_type()
        if t0_us is None and t in ("ATT", "PARM"):
            t0_us = m.TimeUS
        if t0_us is None:
            continue
        ts = (m.TimeUS - t0_us) / 1e6

        if t == "ATT":
            att.append({
                "t": ts, "roll": m.Roll, "pitch": m.Pitch,
                "err_r": m.DesRoll - m.Roll, "err_p": m.DesPitch - m.Pitch,
            })
        elif t == "RATE":
            rate.append({"t": ts, "r": m.R, "p": m.P, "y": m.Y})
        elif t == "PIDR":
            pidr.append({"t": ts, "tar": m.Tar, "act": m.Act, "err": m.Err})
        elif t == "PIDP":
            pidp.append({"t": ts, "tar": m.Tar, "act": m.Act, "err": m.Err})
        elif t == "PIDY":
            pidy.append({"t": ts, "tar": m.Tar, "act": m.Act, "err": m.Err})
        elif t == "PARM" and m.Name.startswith(("ATC_RAT_", "ATC_INPUT", "ATC_ANG_", "MOT_THST")):
            parm_events.append({"t": ts, "name": m.Name, "val": m.Value})
        elif t == "ARM":
            arm_events.append({"t": ts, "armed": m.ArmState})
        elif t == "MODE":
            mode_events.append({"t": ts, "mode": m.Mode if isinstance(m.Mode, str) else str(m.Mode)})

    return att, rate, pidr, pidp, pidy, parm_events, arm_events, mode_events


def build_changes(parm_events):
    last = {}
    changes = []
    for e in parm_events:
        name, val, t = e["name"], e["val"], e["t"]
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


def window_metrics(att, t_start, t_end):
    if t_end <= t_start:
        return None
    samples = [a for a in att if t_start <= a["t"] <= t_end]
    if len(samples) < 10:
        return None
    er = np.array([s["err_r"] for s in samples])
    ep = np.array([s["err_p"] for s in samples])
    r = np.array([s["roll"] for s in samples])
    p = np.array([s["pitch"] for s in samples])
    return {
        "n": len(samples),
        "roll_std": np.std(r),
        "pitch_std": np.std(p),
        "roll_err_std": np.std(er),
        "pitch_err_std": np.std(ep),
        "roll_err_p95": np.percentile(np.abs(er), 95),
        "pitch_err_p95": np.percentile(np.abs(ep), 95),
        "roll_err_mean": np.mean(np.abs(er)),
        "pitch_err_mean": np.mean(np.abs(ep)),
    }


def pid_metrics(pid_data, t_start, t_end):
    if not pid_data:
        return None
    samples = [s for s in pid_data if t_start <= s["t"] <= t_end]
    if len(samples) < 10:
        return None
    err = np.array([s["err"] for s in samples])
    return {
        "err_std": np.std(err),
        "err_p95": np.percentile(np.abs(err), 95),
        "err_mean": np.mean(np.abs(err)),
    }


def fmt_delta(before, after, key, unit=""):
    if before is None or after is None:
        return "N/A"
    b, a = before[key], after[key]
    pct = (a - b) / b * 100 if b != 0 else float("inf")
    arrow = "↓" if a < b else "↑" if a > b else "→"
    better = "好" if (("std" in key or "p95" in key or "mean" in key) and a < b) else (
        "差" if (("std" in key or "p95" in key or "mean" in key) and a > b) else "-"
    )
    return f"{b:.3f}{unit}→{a:.3f}{unit} ({arrow}{abs(pct):.0f}%, {better})"


def group_changes(changes):
    groups = []
    current = []
    for c in changes:
        if not current or c["t"] - current[-1]["t"] < 30:
            current.append(c)
        else:
            groups.append(current)
            current = [c]
    if current:
        groups.append(current)
    return groups


def main():
    att, rate, pidr, pidp, pidy, parm_events, arm_events, mode_events = parse_log()
    changes = build_changes(parm_events)
    groups = group_changes(changes)

    print("=" * 70)
    print("飞行中 PID 参数调整时间线")
    print("=" * 70)
    for i, g in enumerate(groups, 1):
        t0 = g[0]["t"]
        armed = is_armed(t0, arm_events)
        mode = "?"
        for m in mode_events:
            if m["t"] <= t0:
                mode = m["mode"]
        print(f"\n【调整批次 {i}】 t={t0:.1f}s  模式={mode}  解锁={'是' if armed else '否'}")
        for c in g:
            print(f"  {c['name']}: {c['old']} → {c['new']}")

    print("\n" + "=" * 70)
    print("各批次调整前后姿态对比 (前25s vs 后25s，跳过调整后5s)")
    print("=" * 70)

    phase_summaries = []
    for i, g in enumerate(groups, 1):
        t_change = g[0]["t"]
        if not is_armed(t_change, arm_events):
            print(f"\n--- 批次 {i} t={t_change:.1f}s [地面调整，跳过飞行对比] ---")
            for c in g:
                print(f"    {c['name']}: {c['old']} → {c['new']}")
            continue

        before = window_metrics(att, t_change - WINDOW_BEFORE, t_change - 1)
        after = window_metrics(att, t_change + SETTLE_SKIP, t_change + SETTLE_SKIP + WINDOW_AFTER)

        print(f"\n--- 批次 {i} t={t_change:.1f}s ---")
        for c in g:
            print(f"    {c['name']}: {c['old']} → {c['new']}")

        if before is None or after is None:
            print("    [样本不足，无法对比]")
            continue

        print(f"    样本: 前{before['n']} / 后{after['n']}")
        print(f"    Roll跟踪误差std:  {fmt_delta(before, after, 'roll_err_std', '°')}")
        print(f"    Pitch跟踪误差std: {fmt_delta(before, after, 'pitch_err_std', '°')}")
        print(f"    Roll跟踪误差p95:  {fmt_delta(before, after, 'roll_err_p95', '°')}")
        print(f"    Pitch跟踪误差p95: {fmt_delta(before, after, 'pitch_err_p95', '°')}")
        print(f"    Roll姿态std:      {fmt_delta(before, after, 'roll_std', '°')}")
        print(f"    Pitch姿态std:     {fmt_delta(before, after, 'pitch_std', '°')}")

        pr = pid_metrics(pidr, t_change - WINDOW_BEFORE, t_change - 1)
        ar = pid_metrics(pidr, t_change + SETTLE_SKIP, t_change + SETTLE_SKIP + WINDOW_AFTER)
        if pr and ar:
            print(f"    PIDR误差std:      {fmt_delta(pr, ar, 'err_std')}")

        phase_summaries.append({
            "batch": i, "t": t_change, "before": before, "after": after, "changes": g
        })

    # Long-term phase comparison using final PID values per segment
    print("\n" + "=" * 70)
    print("按调参阶段汇总 (长窗口对比)")
    print("=" * 70)

    phases = [
        ("初始PID", 108, 372, "P=0.135 I=0.135 D=0.0036"),
        ("批次1后", 400, 576, "Roll/Pitch P/I=0.15 D=0.005, Yaw P=0.3"),
        ("批次2后", 660, 938, "Roll/Pitch P/I=0.16 D=0.006"),
        ("批次3后", 960, 1072, "Roll P/I=0.17"),
        ("批次4后", 1260, 1330, "Roll D=0.007, INPUT_TC=0.25"),
        ("批次5前期", 1340, 1373, "Roll P/I=0.18 D=0.008"),
        ("批次5回退后", 1405, 1451, "Roll P=0.16 D=0.009"),
    ]

    for name, t0, t1, desc in phases:
        m = window_metrics(att, t0, t1)
        if m is None:
            continue
        print(f"\n  [{name}] {t0}-{t1}s  ({desc})")
        print(f"    Roll误差:  std={m['roll_err_std']:.2f}° p95={m['roll_err_p95']:.2f}° mean|err|={m['roll_err_mean']:.2f}°")
        print(f"    Pitch误差: std={m['pitch_err_std']:.2f}° p95={m['pitch_err_p95']:.2f}° mean|err|={m['pitch_err_mean']:.2f}°")
        print(f"    姿态抖动:  roll_std={m['roll_std']:.2f}° pitch_std={m['pitch_std']:.2f}°")

    # Final parameter state
    print("\n" + "=" * 70)
    print("最终 PID 参数 (日志末)")
    print("=" * 70)
    final = {}
    for e in parm_events:
        final[e["name"]] = e["val"]
    keys = sorted(k for k in final if k.startswith("ATC_RAT_") or k in ("ATC_INPUT_TC", "ATC_ANG_RLL_P", "ATC_ANG_PIT_P"))
    for k in keys:
        print(f"  {k} = {final[k]}")

    # Rollback analysis
    print("\n" + "=" * 70)
    print("关键发现：P 回退事件 (t=1397.9s)")
    print("=" * 70)
    b = window_metrics(att, 1337, 1373)
    a = window_metrics(att, 1400, 1451)
    if b and a:
        print(f"  回退前 (1337-1373s, P=0.18 D=0.009):")
        print(f"    roll_err_p95={b['roll_err_p95']:.2f}° roll_std={b['roll_std']:.2f}°")
        print(f"  回退后 (1400-1451s, P=0.16 D=0.009):")
        print(f"    roll_err_p95={a['roll_err_p95']:.2f}° roll_std={a['roll_std']:.2f}°")
        if a['roll_err_p95'] < b['roll_err_p95']:
            print("  → P 从 0.18 降回 0.16 后，横滚跟踪误差略有改善，说明 0.18 可能偏高(过冲/振荡)")
        else:
            print("  → 回退后指标变化需结合机动情况判断")


if __name__ == "__main__":
    main()
