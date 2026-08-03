"""8月3日第5次试飞：参数差、体检、松杆噪声、与第三次飞行对照。"""
import sys
from pathlib import Path

import numpy as np
from pymavlink import DFReader

sys.stdout.reconfigure(encoding="utf-8")
BASE = Path(r"C:\Users\alu\Desktop\300kg飞机")
OUT = BASE / "charts_aug3"
OUT.mkdir(exist_ok=True)

AUG3 = next(BASE.glob("2026-08-03*.bin"))
BASELINE_BIN = BASE / "00000091.BIN"

KEYS = [
    "INS_GYRO_FILTER", "ATC_RAT_RLL_FLTD", "ATC_RAT_PIT_FLTD",
    "ATC_RAT_RLL_FLTT", "ATC_RAT_PIT_FLTT", "INS_HNTCH_ENABLE",
    "INS_LOG_BAT_MASK", "LOG_BITMASK",
    "ATC_RAT_RLL_P", "ATC_RAT_RLL_I", "ATC_RAT_RLL_D",
    "ATC_RAT_PIT_P", "ATC_RAT_PIT_I", "ATC_RAT_PIT_D",
    "ATC_RAT_YAW_P", "ATC_RAT_YAW_I", "ATC_RAT_YAW_D",
    "ATC_ANG_RLL_P", "ATC_ANG_PIT_P", "ATC_INPUT_TC",
    "ATC_ACC_R_MAX", "ATC_ACC_P_MAX", "ATC_RATE_R_MAX", "ATC_RATE_P_MAX",
    "ATC_RAT_RLL_SMAX", "ATC_RAT_PIT_SMAX",
    "LOIT_SPEED_MS", "LOIT_BRK_ACC_M", "LOIT_BRK_DELAY", "LOIT_BRK_JRK_M",
    "ATC_THR_MIX_MIN", "ATC_THR_MIX_MAX", "MOT_THST_HOVER",
]

MODE_NAME = {2: "AltHold", 5: "Loiter", 0: "Stabilize", 9: "Land", 6: "RTL"}


def load_parms(path):
    r = DFReader.DFReader_binary(str(path))
    first, last = {}, {}
    while True:
        m = r.recv_match(blocking=False, type=["PARM"])
        if m is None:
            break
        if m.Name not in first:
            first[m.Name] = m.Value
        last[m.Name] = m.Value
    return first, last


def load_flight(path):
    r = DFReader.DFReader_binary(str(path))
    data = {k: [] for k in [
        "ATT_t", "ATT_DesRoll", "ATT_Roll", "ATT_DesPitch", "ATT_Pitch",
        "RATE_t", "RATE_R", "RATE_RDes", "RATE_P", "RATE_PDes",
        "RCIN_t", "RCIN_C1", "RCIN_C2", "RCIN_C3",
        "RCOU_t", "RCOU_C1", "RCOU_C2", "RCOU_C3", "RCOU_C4",
        "RCOU_C5", "RCOU_C6", "RCOU_C7", "RCOU_C8",
        "PIDR_t", "PIDR_P", "PIDR_I", "PIDR_D",
        "PIDP_t", "PIDP_P", "PIDP_I", "PIDP_D",
        "CTUN_t", "CTUN_Alt", "CTUN_DAlt", "CTUN_ThO", "CTUN_ThH",
        "VIBE_t", "VIBE_X", "VIBE_Y", "VIBE_Z",
        "GPS_t", "GPS_NSats", "GPS_HDop", "GPS_Status",
        "XKF4_t", "XKF4_SV", "XKF4_SP", "XKF4_SH", "XKF4_SM",
        "BAT_t", "BAT_Volt", "BAT_Curr",
        "PM_t", "PM_Load",
        "MODE_t", "MODE_v",
        "ESC_t", "ESC_i", "ESC_rpm",
        "IMU_t", "IMU_i", "IMU_gx", "IMU_gy", "IMU_gz",
    ]}
    while True:
        m = r.recv_match(blocking=False)
        if m is None:
            break
        t = m.get_type()
        if not hasattr(m, "TimeUS"):
            continue
        ts = m.TimeUS / 1e6
        if t == "ATT":
            data["ATT_t"].append(ts)
            data["ATT_DesRoll"].append(m.DesRoll); data["ATT_Roll"].append(m.Roll)
            data["ATT_DesPitch"].append(m.DesPitch); data["ATT_Pitch"].append(m.Pitch)
        elif t == "RATE":
            data["RATE_t"].append(ts)
            data["RATE_R"].append(m.R); data["RATE_RDes"].append(m.RDes)
            data["RATE_P"].append(m.P); data["RATE_PDes"].append(m.PDes)
        elif t == "RCIN":
            data["RCIN_t"].append(ts)
            data["RCIN_C1"].append(m.C1); data["RCIN_C2"].append(m.C2); data["RCIN_C3"].append(m.C3)
        elif t == "RCOU":
            data["RCOU_t"].append(ts)
            for i in range(1, 9):
                data[f"RCOU_C{i}"].append(getattr(m, f"C{i}", np.nan))
        elif t == "PIDR":
            data["PIDR_t"].append(ts)
            data["PIDR_P"].append(m.P); data["PIDR_I"].append(m.I); data["PIDR_D"].append(m.D)
        elif t == "PIDP":
            data["PIDP_t"].append(ts)
            data["PIDP_P"].append(m.P); data["PIDP_I"].append(m.I); data["PIDP_D"].append(m.D)
        elif t == "CTUN":
            data["CTUN_t"].append(ts)
            data["CTUN_Alt"].append(m.Alt); data["CTUN_DAlt"].append(m.DAlt)
            data["CTUN_ThO"].append(m.ThO); data["CTUN_ThH"].append(m.ThH)
        elif t == "VIBE":
            data["VIBE_t"].append(ts)
            data["VIBE_X"].append(m.VibeX); data["VIBE_Y"].append(m.VibeY); data["VIBE_Z"].append(m.VibeZ)
        elif t == "GPS":
            data["GPS_t"].append(ts)
            data["GPS_NSats"].append(m.NSats); data["GPS_HDop"].append(m.HDop)
            data["GPS_Status"].append(m.Status)
        elif t == "XKF4":
            data["XKF4_t"].append(ts)
            data["XKF4_SV"].append(m.SV); data["XKF4_SP"].append(m.SP)
            data["XKF4_SH"].append(m.SH); data["XKF4_SM"].append(m.SM)
        elif t == "BAT":
            data["BAT_t"].append(ts)
            data["BAT_Volt"].append(m.Volt); data["BAT_Curr"].append(m.Curr)
        elif t == "PM":
            data["PM_t"].append(ts)
            data["PM_Load"].append(getattr(m, "Load", np.nan))
        elif t == "MODE":
            data["MODE_t"].append(ts); data["MODE_v"].append(m.Mode)
        elif t == "ESC":
            data["ESC_t"].append(ts); data["ESC_i"].append(int(m.Instance))
            data["ESC_rpm"].append(m.RPM)
        elif t == "IMU":
            data["IMU_t"].append(ts); data["IMU_i"].append(int(m.I))
            data["IMU_gx"].append(np.degrees(m.GyrX))
            data["IMU_gy"].append(np.degrees(m.GyrY))
            data["IMU_gz"].append(np.degrees(m.GyrZ))
    out = {k: np.asarray(v, dtype=float) for k, v in data.items()}
    np.savez_compressed(OUT / "aug3.npz", **out)
    return out


def hands_off(D, min_len=5.0):
    t, c1, c2 = D["RCIN_t"], D["RCIN_C1"], D["RCIN_C2"]
    if t.size < 10:
        return []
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


def main():
    print("=" * 78)
    print(f"分析目标: {AUG3.name}")
    print(f"基线:     {BASELINE_BIN.name}")
    print("=" * 78)

    print("\n【参数差 第三次结束值 -> 本次】")
    _, b3 = load_parms(BASELINE_BIN)
    f3, l3 = load_parms(AUG3)
    lines = []
    for k in KEYS:
        a, b = b3.get(k), f3.get(k)
        if a is None and b is None:
            continue
        changed = a is None or b is None or abs(a - b) > 1e-6
        mark = " *" if changed else ""
        line = f"  {k:22s} {str(a):>14s} -> {str(b):>14s}{mark}"
        print(line)
        lines.append(line + "\n")
    # any other key diffs among KEYS already covered; dump flight changes
    for k in sorted(set(f3) | set(l3)):
        if k in f3 and k in l3 and abs(f3[k] - l3[k]) > 1e-6 and not k.startswith("STAT_"):
            print(f"  飞行中改动: {k} {f3[k]} -> {l3[k]}")

    with open(OUT / "param_diff.txt", "w", encoding="utf-8") as f:
        f.writelines(lines)

    print("\n加载飞行数据...")
    D = load_flight(AUG3)
    fly = D["RCOU_C1"] > 1200
    if fly.sum() < 50:
        print("未找到飞行段")
        return
    a, b = D["RCOU_t"][fly][0] + 5, D["RCOU_t"][fly][-1] - 5
    print(f"飞行窗口: {a:.1f} ~ {b:.1f} s  ({b-a:.0f}s)")

    print("\n【模式时间线】")
    mt, mv = D["MODE_t"], D["MODE_v"]
    for i in range(len(mt)):
        end = mt[i + 1] if i + 1 < len(mt) else D["ATT_t"][-1]
        if end - mt[i] < 1:
            continue
        print(f"  {mt[i]:7.1f}-{end:7.1f}s ({end-mt[i]:5.0f}s)  {MODE_NAME.get(int(mv[i]), mv[i])}")

    print("\n【整体健康度】")
    s = (D["VIBE_t"] >= a) & (D["VIBE_t"] <= b)
    if s.any():
        print(f"  振动 p95: X={np.nanpercentile(D['VIBE_X'][s],95):.1f} "
              f"Y={np.nanpercentile(D['VIBE_Y'][s],95):.1f} "
              f"Z={np.nanpercentile(D['VIBE_Z'][s],95):.1f}")
    s = (D["GPS_t"] >= a) & (D["GPS_t"] <= b)
    if s.any():
        print(f"  GPS: 最少星数 {np.nanmin(D['GPS_NSats'][s]):.0f}  "
              f"HDOP max {np.nanmax(D['GPS_HDop'][s]):.2f}  "
              f"status min {np.nanmin(D['GPS_Status'][s]):.0f}")
    s = (D["XKF4_t"] >= a) & (D["XKF4_t"] <= b)
    if s.any():
        print(f"  EKF p95: SV={np.nanpercentile(D['XKF4_SV'][s],95):.2f} "
              f"SP={np.nanpercentile(D['XKF4_SP'][s],95):.2f} "
              f"SH={np.nanpercentile(D['XKF4_SH'][s],95):.2f} "
              f"SM={np.nanpercentile(D['XKF4_SM'][s],95):.2f}")
    s = (D["BAT_t"] >= a) & (D["BAT_t"] <= b)
    if s.any():
        print(f"  电池: {np.nanmax(D['BAT_Volt'][s]):.1f}->{np.nanmin(D['BAT_Volt'][s]):.1f}V  "
              f"Imax={np.nanmax(D['BAT_Curr'][s]):.0f}A")
    s = (D["CTUN_t"] >= a) & (D["CTUN_t"] <= b)
    if s.any():
        print(f"  悬停油门 ThH 中位={np.nanmedian(D['CTUN_ThH'][s]):.3f}  "
              f"高度 {np.nanmin(D['CTUN_Alt'][s]):.1f}~{np.nanmax(D['CTUN_Alt'][s]):.1f}m")
    s = (D["PM_t"] >= a) & (D["PM_t"] <= b)
    if s.any() and np.isfinite(D["PM_Load"][s]).any():
        print(f"  CPU Load max={np.nanmax(D['PM_Load'][s])/10:.1f}%")

    spans = hands_off(D)
    total = sum(y - x for x, y in spans)
    print(f"\n【松杆时段】共 {len(spans)} 段 / {total:.0f}s")
    for x, y in spans:
        print(f"  {x:.1f}-{y:.1f}s ({y-x:.0f}s)")
    if total < 30:
        print("  [注意] 松杆样本 < 30s，噪声统计代表性有限")

    # 保存窗口信息供后续脚本
    with open(OUT / "flight_window.txt", "w", encoding="utf-8") as f:
        f.write(f"path={AUG3}\n")
        f.write(f"fly={a},{b}\n")
        f.write(f"hands_off={spans}\n")
        f.write(f"INS_GYRO_FILTER={f3.get('INS_GYRO_FILTER')}\n")
        f.write(f"FLTD={f3.get('ATC_RAT_RLL_FLTD')}\n")
    print(f"\n已保存: {OUT / 'aug3.npz'}, param_diff.txt, flight_window.txt")


if __name__ == "__main__":
    main()
