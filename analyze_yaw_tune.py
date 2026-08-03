"""偏航手感分析：过冲、角加速度突变、电机阶跃、PID 参数时间线。"""
import sys
from pathlib import Path

import numpy as np
from pymavlink import DFReader

sys.stdout.reconfigure(encoding="utf-8")
BASE = Path(r"C:\Users\alu\Desktop\300kg飞机")
OUT = BASE / "charts_yaw"
OUT.mkdir(exist_ok=True)

# 优先第六次，否则最新 bin
cands = list(BASE.glob("*第六*.bin")) + sorted(BASE.glob("*.bin"), key=lambda p: p.stat().st_mtime, reverse=True)
LOG = cands[0]
print(f"日志: {LOG.name}")

YAW_KEYS = [
    "ATC_RAT_YAW_P", "ATC_RAT_YAW_I", "ATC_RAT_YAW_D",
    "ATC_RAT_YAW_FLTT", "ATC_RAT_YAW_FLTD", "ATC_RAT_YAW_SMAX",
    "ATC_ANG_YAW_P", "ATC_SLEW_YAW", "ATC_ACCEL_Y_MAX",
    "ATC_INPUT_TC", "ATC_RATE_Y_MAX",
    "MOT_YAW_HEADROOM", "MOT_THST_EXPO", "MOT_SPIN_MIN",
]


def load():
    r = DFReader.DFReader_binary(str(LOG))
    D = {k: [] for k in [
        "ATT_t", "ATT_DesYaw", "ATT_Yaw",
        "RATE_t", "RATE_Y", "RATE_YDes",
        "RCIN_t", "RCIN_C4",
        "RCOU_t", "RCOU_C1", "RCOU_C2", "RCOU_C3", "RCOU_C4",
        "RCOU_C5", "RCOU_C6", "RCOU_C7", "RCOU_C8",
        "PIDY_t", "PIDY_P", "PIDY_I", "PIDY_D", "PIDY_Limit",
        "MOTB_t", "MOTB_ThrOut", "MOTB_ThrAvMx", "MOTB_ThLimit",
        "CTUN_t", "CTUN_ThO",
    ]}
    parm = {}
    parm_ts = []
    while True:
        m = r.recv_match(blocking=False)
        if m is None:
            break
        t = m.get_type()
        if t == "PARM":
            parm[m.Name] = m.Value
            parm_ts.append((m.TimeUS / 1e6, m.Name, m.Value))
            continue
        if not hasattr(m, "TimeUS"):
            continue
        ts = m.TimeUS / 1e6
        if t == "ATT":
            D["ATT_t"].append(ts)
            D["ATT_DesYaw"].append(m.DesYaw)
            D["ATT_Yaw"].append(m.Yaw)
        elif t == "RATE":
            D["RATE_t"].append(ts)
            D["RATE_Y"].append(m.Y)
            D["RATE_YDes"].append(m.YDes)
        elif t == "RCIN":
            D["RCIN_t"].append(ts)
            D["RCIN_C4"].append(getattr(m, "C4", np.nan))
        elif t == "RCOU":
            D["RCOU_t"].append(ts)
            for i in range(1, 9):
                D[f"RCOU_C{i}"].append(getattr(m, f"C{i}", np.nan))
        elif t == "PIDY":
            D["PIDY_t"].append(ts)
            D["PIDY_P"].append(m.P)
            D["PIDY_I"].append(m.I)
            D["PIDY_D"].append(m.D)
            D["PIDY_Limit"].append(getattr(m, "Limit", 0))
        elif t == "MOTB":
            D["MOTB_t"].append(ts)
            D["MOTB_ThrOut"].append(getattr(m, "ThrOut", np.nan))
            D["MOTB_ThrAvMx"].append(getattr(m, "ThrAvMx", np.nan))
            D["MOTB_ThLimit"].append(getattr(m, "ThLimit", 0))
        elif t == "CTUN":
            D["CTUN_t"].append(ts)
            D["CTUN_ThO"].append(m.ThO)
    out = {k: np.asarray(v, dtype=float) for k, v in D.items()}
    return out, parm, parm_ts


def wrap_deg(a):
    return (a + 180) % 360 - 180


def find_yaw_sticks(rc_t, rc4, t0, t1, thr=400):
    """找偏航杆明显动作段（C4 偏离中位）。"""
    s = (rc_t >= t0) & (rc_t <= t1)
    t = rc_t[s]
    c = rc4[s]
    if len(t) < 5:
        return []
    med = np.median(c)
    active = np.abs(c - med) > thr
    segs = []
    i = 0
    while i < len(active):
        if not active[i]:
            i += 1
            continue
        j = i
        while j < len(active) and active[j]:
            j += 1
        segs.append((t[i], t[j - 1], float(np.mean(c[i:j]) - med)))
        i = j
    return segs


def analyze_segment(D, a, b, label):
    lines = [f"\n### {label}  [{a:.0f}-{b:.0f}s]"]
    # 姿态误差
    s = (D["ATT_t"] >= a) & (D["ATT_t"] <= b)
    if s.sum() < 10:
        lines.append("  (数据不足)")
        return lines
    dy = wrap_deg(D["ATT_DesYaw"][s] - D["ATT_Yaw"][s])
    lines.append(f"  姿态 Yaw 误差: std={np.std(dy):.2f}°  p95|.|={np.percentile(np.abs(dy),95):.2f}°  max={np.max(np.abs(dy)):.2f}°")

  # 角速度
    sr = (D["RATE_t"] >= a) & (D["RATE_t"] <= b)
    if sr.sum() > 20:
        yd = D["RATE_YDes"][sr]
        ya = D["RATE_Y"][sr]
        err = ya - yd
        lines.append(f"  角速度 Y: |Y-YDes| p95={np.percentile(np.abs(err),95):.1f}°/s  maxDes={np.max(np.abs(yd)):.0f} maxY={np.max(np.abs(ya)):.0f}")
        # 角加速度（数值微分）
        tr = D["RATE_t"][sr]
        dt = np.diff(tr)
        dt = np.maximum(dt, 1e-3)
        acc_des = np.diff(yd) / dt
        acc_act = np.diff(ya) / dt
        lines.append(f"  期望角加速度: p95|.|={np.percentile(np.abs(acc_des),95):.0f}°/s²  max={np.max(np.abs(acc_des)):.0f}")
        lines.append(f"  实际角加速度: p95|.|={np.percentile(np.abs(acc_act),95):.0f}°/s²  max={np.max(np.abs(acc_act)):.0f}")
        # 过冲：实际角速度超过期望的比例
        overshoot = np.sum((np.abs(ya) > np.abs(yd) + 5) & (np.abs(yd) > 10)) / max(np.sum(np.abs(yd) > 10), 1) * 100
        lines.append(f"  角速度过冲占比(|Y|>|YDes|+5 且 |YDes|>10): {overshoot:.1f}%")

    # PID
    sp = (D["PIDY_t"] >= a) & (D["PIDY_t"] <= b)
    if sp.sum() > 10:
        p, i_, d = D["PIDY_P"][sp], D["PIDY_I"][sp], D["PIDY_D"][sp]
        tot = p + i_ + d
        dp = np.std(d) / max(np.std(p), 1e-6)
        lines.append(f"  PIDY: P_std={np.std(p):.4f} D_std={np.std(d):.4f} D/P={dp:.2f}  总输出 p95|.|={np.percentile(np.abs(tot),95):.3f}")
        lines.append(f"  PIDY Limit 触发: {np.nanmean(D['PIDY_Limit'][sp] > 0)*100:.1f}%")

    # 电机突变
    sm = (D["RCOU_t"] >= a) & (D["RCOU_t"] <= b)
    if sm.sum() > 20:
        motors = np.column_stack([D[f"RCOU_C{i}"][sm] for i in range(1, 9)])
        d_pwm = np.abs(np.diff(motors, axis=0))
        lines.append(f"  电机 PWM 单步变化: mean={np.mean(d_pwm):.1f}us  p95={np.percentile(d_pwm,95):.1f}us  max={np.max(d_pwm):.0f}us")
        # 偏航差分（假设 1,2 vs 3,4 或全电机）
        yaw_diff = (motors[:, 0] + motors[:, 1]) - (motors[:, 2] + motors[:, 3])
        dyaw = np.abs(np.diff(yaw_diff))
        lines.append(f"  偏航力矩 PWM 变化: p95={np.percentile(dyaw,95):.1f}us  max={np.max(dyaw):.0f}us")

    # 推力权限
    sb = (D["MOTB_t"] >= a) & (D["MOTB_t"] <= b)
    if sb.sum() > 5:
        lines.append(f"  MOTB ThLimit>0: {np.nanmean(D['MOTB_ThLimit'][sb]>0)*100:.1f}%  ThrOut mean={np.nanmean(D['MOTB_ThrOut'][sb]):.3f}")

    # 杆输入段过冲分析
    sticks = find_yaw_sticks(D["RCIN_t"], D["RCIN_C4"], a, b)
    if sticks:
        lines.append(f"  偏航杆动作段: {len(sticks)} 段")
        for t0, t1, amp in sticks[:5]:
            sr2 = (D["RATE_t"] >= t0 - 0.2) & (D["RATE_t"] <= t1 + 1.0)
            if sr2.sum() < 5:
                continue
            yd2 = D["RATE_YDes"][sr2]
            ya2 = D["RATE_Y"][sr2]
            peak_des = np.max(np.abs(yd2))
            peak_act = np.max(np.abs(ya2))
            os = (peak_act - peak_des) / max(peak_des, 1) * 100
            lines.append(f"    杆偏 {amp:+.0f} @{t0:.0f}s: 期望峰值{peak_des:.0f}°/s 实际峰值{peak_act:.0f}°/s 过冲{os:+.0f}%")

    return lines


def yaw_param_timeline(parm_ts):
    lines = ["\n## 偏航参数变更时间线"]
    last = {}
    for ts, name, val in parm_ts:
        if name not in YAW_KEYS:
            continue
        if name not in last or abs(last[name] - val) > 1e-6:
            lines.append(f"  {ts:8.1f}s  {name} = {val}")
            last[name] = val
    return lines


def main():
    D, parm, parm_ts = load()
    t0 = D["ATT_t"][0] if len(D["ATT_t"]) else 0
    t1 = D["ATT_t"][-1] if len(D["ATT_t"]) else 0
    # 找有效飞行段（油门>0.2）
    sc = (D["CTUN_t"] >= t0) & (D["CTUN_ThO"] > 0.2)
    if sc.sum() > 10:
        fly_a = D["CTUN_t"][sc][0]
        fly_b = D["CTUN_t"][sc][-1]
    else:
        fly_a, fly_b = t0 + 50, t1

    lines = [
        "=" * 72,
        f"偏航分析: {LOG.name}",
        f"飞行窗口: {fly_a:.0f}s ~ {fly_b:.0f}s",
        "",
        "## 当前偏航相关参数",
    ]
    for k in YAW_KEYS:
        if k in parm:
            lines.append(f"  {k:22s} = {parm[k]}")

    lines += yaw_param_timeline(parm_ts)

    # 按偏航参数变更分段
    yaw_changes = [(ts, n, v) for ts, n, v in parm_ts if n.startswith("ATC_RAT_YAW") or n in ("ATC_ANG_YAW_P", "ATC_SLEW_YAW", "ATC_ACCEL_Y_MAX")]
    boundaries = [fly_a]
    for ts, n, v in yaw_changes:
        if fly_a < ts < fly_b:
            boundaries.append(ts)
    boundaries.append(fly_b)
    boundaries = sorted(set(boundaries))

    lines.append("\n## 分段分析")
    for i in range(len(boundaries) - 1):
        a, b = boundaries[i], boundaries[i + 1]
        if b - a < 15:
            continue
        # 找该段 YAW_P
        seg_p = parm.get("ATC_RAT_YAW_P", np.nan)
        for ts, n, v in yaw_changes:
            if a <= ts < b and n == "ATC_RAT_YAW_P":
                seg_p = v
        label = f"段{i+1} YAW_P≈{seg_p}"
        lines += analyze_segment(D, a, b, label)

    # 全飞行汇总
    lines += analyze_segment(D, fly_a, fly_b, "全飞行汇总")

    text = "\n".join(lines)
    (OUT / "yaw_report.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
