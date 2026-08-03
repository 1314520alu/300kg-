"""Analyze GPS health from ArduPilot logs - UM982 check."""
import sys
from pathlib import Path

import numpy as np
from pymavlink import DFReader

sys.stdout.reconfigure(encoding="utf-8")

LOGS = [
    ("7/31", r"C:\Users\alu\Desktop\300kg飞机\2026-07-31 09-23-15(第一次飞行 调整角加速度).log"),
    ("7/30", r"C:\Users\alu\Desktop\300kg飞机\2026-07-30 19-42-01(第一次上电试飞).log"),
]

GPS_PARAM_KEYS = [
    "GPS1_TYPE", "GPS2_TYPE", "GPS_PRIMARY", "GPS_AUTO_SWITCH", "GPS_BLEND_MASK",
    "GPS1_POS_X", "GPS1_POS_Y", "GPS1_POS_Z", "GPS1_DELAY_MS", "GPS1_RATE_MS",
    "GPS1_GNSS_MODE", "GPS1_COM_PORT", "GPS1_CAN_NODEID", "GPS1_MB_TYPE",
    "GPS1_MB_OFS_X", "GPS1_MB_OFS_Y", "GPS1_MB_OFS_Z",
    "GPS2_POS_X", "GPS2_POS_Y", "GPS2_POS_Z",
    "EK3_SRC1_POSXY", "EK3_SRC1_VELXY", "EK3_SRC1_YAW", "EK3_GPS_CHECK",
    "EK3_POSNE_M_NSE", "GPS_HDOP_GOOD", "GPS_NAVFILTER", "GPS_MIN_ELEV",
    "AHRS_GPS_MINSATS", "COMPASS_USE",
]


def parse_gps_log(path):
    mlog = DFReader.DFReader_text(path)
    t0 = None
    gps, gpa, msg, arm, mode, parm = [], [], [], [], [], {}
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
        if t == "GPS":
            gps.append(dict(
                t=ts, inst=m.I, status=m.Status, nsats=m.NSats,
                hdop=getattr(m, "HDop", np.nan), vdop=getattr(m, "VDop", np.nan),
                spd=m.Spd, alt=m.Alt, lat=m.Lat, lng=m.Lng,
                yaw=getattr(m, "Yaw", np.nan), yaw_acc=getattr(m, "YawAcc", np.nan),
                gms=getattr(m, "GMS", np.nan),
            ))
        elif t == "GPA":
            gpa.append(dict(t=ts, inst=getattr(m, "I", 0),
                            hacc=getattr(m, "HAcc", np.nan), vacc=getattr(m, "VAcc", np.nan),
                            sacc=getattr(m, "SAcc", np.nan), yacc=getattr(m, "YAcc", np.nan),
                            vdop=getattr(m, "VDop", np.nan)))
        elif t == "MSG":
            txt = m.Message if isinstance(m.Message, str) else str(m.Message)
            if any(k in txt.lower() for k in ("gps", "gnss", "ekf", "yaw", "compass", "um982", "rtk")):
                msg.append(dict(t=ts, text=txt))
        elif t == "ARM":
            arm.append(dict(t=ts, state=m.ArmState))
        elif t == "MODE":
            mode.append(dict(t=ts, mode=m.Mode if isinstance(m.Mode, str) else str(m.Mode)))
        elif t == "PARM":
            parm[m.Name] = m.Value
    return dict(gps=gps, gpa=gpa, msg=msg, arm=arm, mode=mode, parm=parm)


def gps_status_name(s):
    names = {0: "NoGPS", 1: "NoFix", 2: "2D", 3: "3D", 4: "DGPS", 5: "RTK_FLOAT", 6: "RTK_FIXED"}
    return names.get(int(s), f"unk({s})")


def analyze_instance(gps_list, inst, label):
    g = [x for x in gps_list if x["inst"] == inst]
    if not g:
        print(f"  GPS{inst+1}: 无数据")
        return None
    t = np.array([x["t"] for x in g])
    nsats = np.array([x["nsats"] for x in g])
    hdop = np.array([x["hdop"] for x in g])
    status = np.array([x["status"] for x in g])
    spd = np.array([x["spd"] for x in g])
    alt = np.array([x["alt"] for x in g])
    yaw = np.array([x["yaw"] for x in g])
    lat = np.array([x["lat"] for x in g])
    lng = np.array([x["lng"] for x in g])

    # position jump detection (lat/lng in degrees)
    dlat = np.diff(lat)
    dlng = np.diff(lng)
    dt = np.diff(t)
    dy = dlat * 111320
    dx = dlng * 111320 * np.cos(np.radians(np.mean(lat)))
    horiz_jump = np.sqrt(dx**2 + dy**2)
    jump_rate = horiz_jump / np.maximum(dt, 0.01)
    big_jumps = jump_rate > 5  # >5 m/s position jump between samples suspicious

    print(f"\n  GPS{inst+1} ({label})  n={len(g)}  t={t[0]:.0f}-{t[-1]:.0f}s")
    print(f"    定位状态: {gps_status_name(np.median(status))} (mode值 median={np.median(status):.0f})")
    st_unique, st_cnt = np.unique(status, return_counts=True)
    for su, sc in zip(st_unique, st_cnt):
        print(f"      {gps_status_name(su)}: {sc/len(status)*100:.1f}%")
    print(f"    卫星数: min={np.min(nsats):.0f} mean={np.mean(nsats):.1f} max={np.max(nsats):.0f}")
    valid_hdop = hdop[np.isfinite(hdop) & (hdop > 0)]
    if len(valid_hdop):
        print(f"    HDOP: min={np.min(valid_hdop):.2f} mean={np.mean(valid_hdop):.2f} p95={np.percentile(valid_hdop,95):.2f} max={np.max(valid_hdop):.2f}")
    print(f"    地速: mean={np.mean(spd):.2f} max={np.max(spd):.2f} m/s")
    print(f"    高度: mean={np.mean(alt):.1f} std={np.std(alt):.2f}m range={np.max(alt)-np.min(alt):.1f}m")

    valid_yaw = yaw[np.isfinite(yaw) & (yaw > -999)]
    if len(valid_yaw) > 10:
        print(f"    GPS Yaw: mean={np.mean(valid_yaw):.1f}° std={np.std(valid_yaw):.2f}° (双天线航向)")
    else:
        print(f"    GPS Yaw: 无有效双天线航向数据")

    if np.any(big_jumps):
        idx = np.where(big_jumps)[0]
        print(f"    [!] 位置跳变: {len(idx)} 次 (>5m/s等效), 最大 {np.max(jump_rate):.1f} m/s @ t={t[idx[np.argmax(jump_rate[idx])]]:.1f}s")
    else:
        print(f"    位置连续性: 正常 (无>5m/s跳变)")

    # loiter drift proxy: std of lat/lng in flight when spd low
    low_spd = spd < 0.5
    if np.sum(low_spd) > 20:
        pos_std_m = np.sqrt(np.std(dx[low_spd[:-1]])**2 + np.std(dy[low_spd[:-1]])**2) * 1000 if len(dx) else 0
        print(f"    低速时段位置抖动: 样本={np.sum(low_spd)} (地速<0.5m/s)")

    return dict(nsats=nsats, hdop=valid_hdop, status=status, spd=spd)


def armed_segments(arm, t_end):
    segs, on, s = [], False, None
    for e in arm:
        if e["state"] == 1 and not on:
            on, s = True, e["t"]
        elif e["state"] == 0 and on:
            on = False
            segs.append((s, e["t"]))
    if on and s:
        segs.append((s, t_end))
    return segs


def main():
    for logname, path in LOGS:
        if not Path(path).exists():
            continue
        data = parse_gps_log(path)
        parm = data["parm"]
        print("\n" + "=" * 72)
        print(f"{logname}  GPS 配置 ({Path(path).name})")
        print("=" * 72)
        for k in GPS_PARAM_KEYS:
            if k in parm:
                note = ""
                if k == "GPS1_TYPE":
                    types = {0: "None", 1: "AUTO", 2: "UBX", 5: "NMEA", 14: "UAVCAN", 25: "DroneCAN/MovingBaseline?"}
                    note = f"  ({types.get(int(parm[k]), 'see wiki')})"
                if k == "GPS1_POS_Y" and float(parm[k]) > 0:
                    note = "  (Y>0 = 飞控前方/右方机体系，需对照安装)"
                if k == "GPS1_MB_TYPE" and float(parm[k]) > 0:
                    note = "  (Moving Baseline 双天线航向)"
                print(f"  {k:22s} = {parm[k]}{note}")

        gps = data["gps"]
        instances = sorted(set(x["inst"] for x in gps))
        print(f"\n  日志中 GPS 实例: {instances}")
        for inst in instances:
            analyze_instance(gps, inst, "primary" if inst == 0 else "secondary")

        # GPA accuracy
        gpa0 = [x for x in data["gpa"] if x["inst"] == 0]
        if gpa0:
            hacc = np.array([x["hacc"] for x in gpa0])
            vacc = np.array([x["vacc"] for x in gpa0])
            yacc = np.array([x["yacc"] for x in gpa0])
            valid_h = hacc[np.isfinite(hacc) & (hacc < 100)]
            valid_v = vacc[np.isfinite(vacc) & (vacc < 100)]
            valid_y = yacc[np.isfinite(yacc) & (yacc < 180)]
            print(f"\n  GPA 精度 (GPS1):")
            if len(valid_h):
                print(f"    水平精度 HAcc: mean={np.mean(valid_h):.2f}m p95={np.percentile(valid_h,95):.2f}m max={np.max(valid_h):.2f}m")
            if len(valid_v):
                print(f"    垂直精度 VAcc: mean={np.mean(valid_v):.2f}m p95={np.percentile(valid_v,95):.2f}m")
            if len(valid_y):
                print(f"    航向精度 YAcc: mean={np.mean(valid_y):.3f}° p95={np.percentile(valid_y,95):.3f}° (双天线)")

        # Armed flight GPS only
        if data["arm"] and gps:
            t_end = max(x["t"] for x in gps)
            for si, (s, e) in enumerate(armed_segments(data["arm"], t_end)):
                gf = [x for x in gps if x["inst"] == 0 and s <= x["t"] <= e]
                if len(gf) < 10:
                    continue
                hdop = np.array([x["hdop"] for x in gf])
                nsats = np.array([x["nsats"] for x in gf])
                st = np.array([x["status"] for x in gf])
                vhdop = hdop[np.isfinite(hdop) & (hdop > 0)]
                print(f"\n  飞行段{si+1} ({s:.0f}-{e:.0f}s) GPS1:")
                print(f"    卫星 mean={np.mean(nsats):.0f}  HDOP mean={np.mean(vhdop):.2f} p95={np.percentile(vhdop,95):.2f}")
                print(f"    3D fix占比={np.mean(st>=3)*100:.0f}%  RTK={np.mean(st>=5)*100:.0f}%")

        if data["msg"]:
            print(f"\n  GPS/EKF 相关消息 ({len(data['msg'])}条):")
            for m in data["msg"][:15]:
                print(f"    t={m['t']:.0f}s: {m['text'][:100]}")
            if len(data["msg"]) > 15:
                print(f"    ... 共 {len(data['msg'])} 条")


if __name__ == "__main__":
    main()
