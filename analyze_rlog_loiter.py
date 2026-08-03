"""Analyze 7/31 afternoon rlog after LOIT param changes."""
import sys
from pathlib import Path

import numpy as np
from pymavlink import mavutil

sys.stdout.reconfigure(encoding="utf-8")

LOG = r"C:\Users\alu\Desktop\300kg飞机\2026-07-31 13-09-55.rlog"
LOG_AM = r"C:\Users\alu\Desktop\300kg飞机\2026-07-31 09-23-15(第一次飞行 调整角加速度).log"
OUT = Path(r"C:\Users\alu\Desktop\300kg飞机\charts_loiter_new")
OUT.mkdir(exist_ok=True)

COPTER_MODES = {
    0: "Stabilize", 2: "AltHold", 3: "Auto", 4: "Guided", 5: "Loiter",
    6: "RTL", 9: "Land", 16: "PosHold", 17: "Brake",
}


def tb_ms(m):
    return getattr(m, "time_boot_ms", None)


def parse_rlog(path):
    mlog = mavutil.mavlogfile(path, notimestamps=True, robust_parsing=True)
    att, gpos, nav, rc, hb, parms = [], [], [], [], [], {}
    t0 = None
    nav_i = 0
    while True:
        m = mlog.recv_match(blocking=False)
        if m is None:
            break
        t = m.get_type()
        if t == "ATTITUDE":
            tb = tb_ms(m)
            if tb is None:
                continue
            if t0 is None:
                t0 = tb
            att.append(dict(t=(tb - t0) / 1000, roll=np.degrees(m.roll), pitch=np.degrees(m.pitch),
                            yaw=np.degrees(m.yaw)))
        elif t == "GLOBAL_POSITION_INT":
            tb = tb_ms(m)
            if tb is None:
                continue
            if t0 is None:
                t0 = tb
            gpos.append(dict(t=(tb - t0) / 1000, vx=m.vx / 100, vy=m.vy / 100, vz=m.vz / 100,
                             alt=m.relative_alt / 1000, hdg=m.hdg / 100))
        elif t == "NAV_CONTROLLER_OUTPUT":
            if t0 is None:
                continue
            # rlog 中 NAV 消息无 time_boot_ms，用序号近似时间 (~10Hz)
            nav_i += 1
            tb_est = t0 + nav_i * 100
            nav.append(dict(t=(tb_est - t0) / 1000,
                            wp_dist=m.wp_dist, alt_err=m.alt_error, xtrack=m.xtrack_error,
                            aspd=m.aspd_error, nav_b=m.nav_bearing))
        elif t == "RC_CHANNELS":
            tb = tb_ms(m)
            if tb is None or t0 is None:
                continue
            rc.append(dict(t=(tb - t0) / 1000, ch1=m.chan1_raw, ch3=m.chan3_raw))
        elif t == "HEARTBEAT" and getattr(m, "autopilot", 0) == 3:
            tb = tb_ms(m)
            if tb is None:
                continue
            if t0 is None:
                t0 = tb
            mode = COPTER_MODES.get(m.custom_mode, str(m.custom_mode))
            hb.append(dict(t=(tb - t0) / 1000, mode=mode, armed=bool(m.base_mode & 128)))
        elif t == "PARAM_VALUE":
            parms[m.param_id.strip(chr(0))] = m.param_value
    return dict(att=att, gpos=gpos, nav=nav, rc=rc, hb=hb, parms=parms)


def parse_df_att(path):
    from pymavlink import DFReader
    mlog = DFReader.DFReader_text(path)
    t0 = None
    att, mode, parm = [], [], {}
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
            att.append(dict(t=ts, roll=m.Roll, pitch=m.Pitch))
        elif t == "MODE":
            mode.append(dict(t=ts, mode=m.Mode if isinstance(m.Mode, str) else str(m.Mode)))
        elif t == "PARM":
            parm[m.Name] = m.Value
    return att, mode, parm


def mode_at(t, hb):
    m = "?"
    for e in hb:
        if e["t"] <= t:
            m = e["mode"]
    return m


def seg_metrics(att, gpos, t0, t1):
    a = [x for x in att if t0 <= x["t"] <= t1]
    g = [x for x in gpos if t0 <= x["t"] <= t1]
    if len(a) < 10:
        return None
    rolls = np.array([x["roll"] for x in a])
    pitches = np.array([x["pitch"] for x in a])
    out = dict(
        roll_std=float(np.std(rolls)), pitch_std=float(np.std(pitches)),
        max_roll=float(np.max(np.abs(rolls))), max_pitch=float(np.max(np.abs(pitches))),
    )
    if g:
        vx = np.array([x["vx"] for x in g])
        vy = np.array([x["vy"] for x in g])
        spd = np.sqrt(vx**2 + vy**2)
        alts = np.array([x["alt"] for x in g])
        out.update(
            spd_mean=float(np.mean(spd)), spd_max=float(np.max(spd)), spd_std=float(np.std(spd)),
            alt_std=float(np.std(alts)), alt_p95=float(np.percentile(np.abs(alts - np.mean(alts)), 95)),
        )
    return out


def loiter_segments(hb):
    segs, cur, s = [], None, None
    for e in hb:
        if e["mode"] == "Loiter" and e.get("armed"):
            if cur != "Loiter":
                s = e["t"]
                cur = "Loiter"
        else:
            if cur == "Loiter" and s is not None:
                segs.append((s, e["t"]))
            cur = e["mode"]
    return segs


def main():
    data = parse_rlog(LOG)
    parms = data["parms"]
    att, gpos, hb, nav = data["att"], data["gpos"], data["hb"], data["nav"]

    print("=" * 72)
    print("7/31 13:09 飞行 — LOIT 参数 (PARAM_VALUE)")
    print("=" * 72)
    keys = ["LOIT_SPEED_MS", "LOIT_BRK_ACC_M", "LOIT_ACC_MAX_M", "LOIT_ANG_MAX",
            "LOIT_BRK_DELAY", "LOIT_BRK_JRK_M", "LOIT_OPTIONS",
            "PSC_NE_POS_P", "PSC_NE_VEL_P", "PSC_NE_VEL_I", "PSC_NE_VEL_D",
            "PHLD_BRK_ANGLE", "ATC_ANG_RLL_P", "ATC_INPUT_TC"]
    old_ref = {
        "LOIT_SPEED_MS": 12.5, "LOIT_BRK_ACC_M": 2.5, "LOIT_ACC_MAX_M": 4.57,
        "LOIT_ANG_MAX": 25, "LOIT_BRK_DELAY": 1.0,
        "PSC_NE_POS_P": 1.0, "PSC_NE_VEL_P": 2.0, "PSC_NE_VEL_I": 1.0,
    }
    suggest = {
        "LOIT_SPEED_MS": 4.0, "LOIT_BRK_ACC_M": 4.0, "LOIT_ACC_MAX_M": 2.5,
        "LOIT_ANG_MAX": 18, "LOIT_BRK_DELAY": 0.5,
        "PSC_NE_POS_P": 1.0, "PSC_NE_VEL_P": 1.5, "PSC_NE_VEL_I": 0.8,
    }
    print(f"{'参数':22s} {'改前':>8s} {'本次':>8s} {'建议':>8s}")
    for k in keys:
        if k in parms:
            o = old_ref.get(k, "-")
            s = suggest.get(k, "-")
            mark = ""
            if k in suggest and k in parms and parms[k] != suggest[k]:
                mark = " ←未到位"
            print(f"  {k:20s} {str(o):>8s} {parms[k]:>8} {str(s):>8s}{mark}")

    if att:
        print(f"\n  时长 ~{att[-1]['t']:.0f}s  ATTITUDE样本={len(att)}")

    # mode timeline
    modes_seen = sorted(set(e["mode"] for e in hb))
    print(f"  模式: {modes_seen}")

    loit_segs = loiter_segments(hb)
    print("\n" + "=" * 72)
    print(f"Loiter 时段 ({len(loit_segs)} 段)")
    print("=" * 72)
    for i, (s, e) in enumerate(loit_segs):
        if e - s < 5:
            continue
        m = seg_metrics(att, gpos, s, e)
        if not m:
            continue
        print(f"\n  Loiter #{i+1} {s:.0f}-{e:.0f}s ({e-s:.0f}s):")
        print(f"    Roll std={m['roll_std']:.2f}° max={m['max_roll']:.1f}°  Pitch std={m['pitch_std']:.2f}°")
        if "spd_mean" in m:
            print(f"    地速 mean={m['spd_mean']:.2f} max={m['spd_max']:.2f} std={m['spd_std']:.2f} m/s")
            print(f"    高度 std={m['alt_std']:.3f}m p95={m['alt_p95']:.3f}m")

    # AltHold segments
    print("\n" + "=" * 72)
    print("AltHold 平稳段")
    print("=" * 72)
    ah_segs = []
    cur, s = None, None
    for e in hb:
        if e["mode"] == "AltHold" and e.get("armed"):
            if cur != "AltHold":
                s = e["t"]
                cur = "AltHold"
        else:
            if cur == "AltHold" and s and e["t"] - s > 20:
                ah_segs.append((s, e["t"]))
            cur = e["mode"]
    for i, (s, e) in enumerate(ah_segs[:4]):
        m = seg_metrics(att, gpos, s, min(s + 40, e))
        if m:
            print(f"  AltHold {s:.0f}s: roll_std={m['roll_std']:.2f}° spd_mean={m.get('spd_mean',0):.2f} alt_std={m.get('alt_std',0):.3f}m")

    # Compare with morning log loiter
    print("\n" + "=" * 72)
    print("与 7/31 上午 Loiter 对比 (DataFlash)")
    print("=" * 72)
    att_am, mode_am, parm_am = parse_df_att(LOG_AM)
    for label, t0, t1, rs, ss in [
        ("上午 Loiter", 939, 950, 3.43, 0.34),
        ("上午 AltHold悬停", 1014, 1044, None, None),
    ]:
        a = [x for x in att_am if t0 <= x["t"] <= t1]
        if a:
            rolls = np.array([x["roll"] for x in a])
            print(f"  {label}: roll_std={np.std(rolls):.2f}° (日志记录)")

    # NAV controller during loiter
    if nav and loit_segs:
        s, e = loit_segs[0]
        n = [x for x in nav if s <= x["t"] <= e]
        if n:
            xt = np.array([x["xtrack"] for x in n])
            ae = np.array([x["alt_err"] for x in n])
            print("\n" + "=" * 72)
            print("NAV_CONTROLLER (Loiter 第1段)")
            print("=" * 72)
            print(f"  xtrack_error: mean={np.mean(np.abs(xt)):.2f}m p95={np.percentile(np.abs(xt),95):.2f}m max={np.max(np.abs(xt)):.2f}m")
            print(f"  alt_error:    mean={np.mean(np.abs(ae)):.2f}m p95={np.percentile(np.abs(ae),95):.2f}m")

    print("\n" + "=" * 72)
    print("诊断结论")
    print("=" * 72)


if __name__ == "__main__":
    main()
