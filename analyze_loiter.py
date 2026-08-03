"""Analyze Loiter mode stability from flight logs."""
import sys
from pathlib import Path

import numpy as np
from pymavlink import DFReader

sys.stdout.reconfigure(encoding="utf-8")

LOGS = [
    r"C:\Users\alu\Desktop\300kg飞机\2026-07-31 09-23-15(第一次飞行 调整角加速度).log",
    r"C:\Users\alu\Desktop\300kg飞机\2026-07-30 19-42-01(第一次上电试飞).log",
]

LOIT_KEYS = [
    "LOIT_SPEED_MS", "LOIT_ACC_MAX_M", "LOIT_BRK_ACC_M", "LOIT_BRK_DELAY",
    "LOIT_ANG_MAX", "LOIT_OPTIONS", "LOIT_BRK_JRK_M",
    "PSC_NE_POS_P", "PSC_NE_VEL_P", "PSC_NE_VEL_I", "PSC_NE_VEL_D",
    "PSC_D_POS_P", "PSC_D_VEL_P", "PSC_D_ACC_P",
    "PHLD_BRK_RATE", "PHLD_BRK_ANGLE", "WPNAV_SPEED", "WPNAV_ACCEL",
    "ATC_ANG_RLL_P", "ATC_ANG_PIT_P", "ATC_INPUT_TC",
    "ATC_RAT_RLL_P", "ATC_RAT_RLL_D", "ATC_THR_MIX_MIN",
    "EK3_POSNE_M_NSE", "GPS_HDOP_GOOD",
]


def parse(path):
    mlog = DFReader.DFReader_text(path)
    t0 = None
    att, gps, mode, parm_events, nkpos, ctun, vibe = [], [], [], [], [], [], []
    parm = {}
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
            att.append(dict(t=ts, roll=m.Roll, pitch=m.Pitch, dr=m.DesRoll, dp=m.DesPitch))
        elif t == "GPS" and m.I == 0:
            gps.append(dict(t=ts, spd=m.Spd, alt=m.Alt, hdop=getattr(m, "HDop", np.nan)))
        elif t == "MODE":
            mode.append(dict(t=ts, mode=m.Mode if isinstance(m.Mode, str) else str(m.Mode)))
        elif t == "PARM":
            parm[m.Name] = m.Value
            if m.Name.startswith(("LOIT_", "PSC_", "PHLD_", "WPNAV_", "ATC_")):
                parm_events.append(dict(t=ts, name=m.Name, val=m.Value))
        elif t == "NKF1" or t == "XKF1":
            # position innovation if available
            pass
        elif t == "POS":
            nkpos.append(dict(t=ts, px=getattr(m, "PosN", np.nan), py=getattr(m, "PosE", np.nan)))
        elif t == "CTUN":
            ctun.append(dict(t=ts, th=m.ThO, alt=m.Alt))

    return dict(att=att, gps=gps, mode=mode, parm=parm, parm_events=parm_events, pos=nkpos, ctun=ctun)


def mode_at(t, modes):
    m = "?"
    for e in modes:
        if e["t"] <= t:
            m = e["mode"]
    return m


def loiter_segments(modes, t_end):
    segs = []
    in_loit = False
    start = None
    for i, e in enumerate(modes):
        is_loit = "Loit" in e["mode"] or e["mode"] == "5"
        if is_loit and not in_loit:
            in_loit, start = True, e["t"]
        elif not is_loit and in_loit:
            in_loit = False
            segs.append((start, e["t"]))
    if in_loit and start is not None:
        segs.append((start, t_end))
    return segs


def analyze_loiter(data, label):
    att, gps, modes = data["att"], data["gps"], data["mode"]
    if not att:
        return
    t_end = att[-1]["t"]
    segs = loiter_segments(modes, t_end)
    print(f"\n{'='*70}")
    print(f"{label}")
    print(f"{'='*70}")
    print(f"Loiter 时段数: {len(segs)}")
    for i, (s, e) in enumerate(segs):
        dur = e - s
        if dur < 5:
            continue
        a = [x for x in att if s <= x["t"] <= e]
        g = [x for x in gps if s <= x["t"] <= e]
        if len(a) < 20:
            continue
        rolls = np.array([x["roll"] for x in a])
        pitches = np.array([x["pitch"] for x in a])
        drolls = np.array([x["dr"] for x in a])
        dpitches = np.array([x["dp"] for x in a])
        des_tilt = np.sqrt(drolls**2 + dpitches**2)
        act_tilt = np.sqrt(rolls**2 + pitches**2)
        print(f"\n  Loiter #{i+1}: {s:.0f}-{e:.0f}s ({dur:.0f}s)")
        print(f"    Roll:  std={np.std(rolls):.2f}° p95|roll|={np.percentile(np.abs(rolls),95):.2f}° max={np.max(np.abs(rolls)):.1f}°")
        print(f"    Pitch: std={np.std(pitches):.2f}° p95|pitch|={np.percentile(np.abs(pitches),95):.2f}°")
        print(f"    期望倾角: std={np.std(des_tilt):.2f}° p95={np.percentile(des_tilt,95):.2f}° max={np.max(des_tilt):.1f}°")
        print(f"    实际倾角: std={np.std(act_tilt):.2f}° p95={np.percentile(act_tilt,95):.2f}°")
        if g:
            spds = np.array([x["spd"] for x in g])
            alts = np.array([x["alt"] for x in g])
            print(f"    地速: mean={np.mean(spds):.2f} max={np.max(spds):.2f} m/s std={np.std(spds):.2f}")
            print(f"    高度: std={np.std(alts):.2f}m range={np.max(alts)-np.min(alts):.2f}m")
        # oscillation: zero-crossing rate of roll
        rc = rolls - np.mean(rolls)
        zc = np.sum(np.diff(np.sign(rc)) != 0)
        hz = zc / (2 * dur)
        print(f"    Roll 晃动频率估算: ~{hz:.2f} Hz (过零次数/时长)")
        # compare des vs act oscillation
        err_r = drolls - rolls
        err_p = dpitches - pitches
        print(f"    倾角跟踪误差: roll p95={np.percentile(np.abs(err_r),95):.2f}° pitch p95={np.percentile(np.abs(err_p),95):.2f}°")


def print_params(parm, label):
    print(f"\n--- {label} Loiter/位置参数 ---")
    for k in LOIT_KEYS:
        if k in parm:
            v = parm[k]
            note = ""
            if k == "LOIT_SPEED_MS" and float(v) > 8:
                note = "  [!] 偏大，300kg易冲过头"
            if k == "LOIT_BRK_ACC_M" and float(v) < 3:
                note = "  [!] 刹车偏弱"
            print(f"  {k:22s} = {v}{note}")


for path in LOGS:
    name = Path(path).stem[:20]
    data = parse(path)
    print_params(data["parm"], name)
    analyze_loiter(data, name)
