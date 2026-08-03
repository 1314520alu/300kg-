"""Quick rlog loiter stability analysis."""
import sys
import numpy as np
from pymavlink import mavutil

sys.stdout.reconfigure(encoding="utf-8")
path = r"C:\Users\alu\Desktop\300kg飞机\2026-07-31 13-09-55.rlog"
mlog = mavutil.mavlogfile(path, notimestamps=True)
COPTER = {2: "AltHold", 5: "Loiter"}

att, gpos, rc = [], [], []
cur_mode, armed, t0 = "?", False, None

while True:
    m = mlog.recv_match(blocking=False)
    if m is None:
        break
    t = m.get_type()
    if t == "HEARTBEAT" and m.autopilot == 3:
        cur_mode = COPTER.get(m.custom_mode, str(m.custom_mode))
        armed = bool(m.base_mode & 128)
    elif t == "ATTITUDE":
        tb = m.time_boot_ms
        if t0 is None:
            t0 = tb
        att.append(dict(t=(tb - t0) / 1000, roll=np.degrees(m.roll), pitch=np.degrees(m.pitch),
                        mode=cur_mode, armed=armed))
    elif t == "GLOBAL_POSITION_INT":
        tb = m.time_boot_ms
        if t0 is None:
            t0 = tb
        gpos.append(dict(t=(tb - t0) / 1000, vx=m.vx / 100, vy=m.vy / 100, alt=m.relative_alt / 1000))
    elif t == "RC_CHANNELS":
        tb = m.time_boot_ms
        if t0 is None:
            t0 = tb
        rc.append(dict(t=(tb - t0) / 1000, c1=m.chan1_raw, c2=m.chan2_raw))

segs = []
cur, s = None, None
for a in att:
    if not a["armed"]:
        continue
    if a["mode"] != cur:
        if cur and s is not None:
            segs.append((cur, s, a["t"]))
        cur, s = a["mode"], a["t"]
if cur and s:
    segs.append((cur, s, att[-1]["t"]))

print("=" * 70)
print("7/31 13:09 遥测日志 — 稳定性分析")
print("=" * 70)
print(f"飞行时长 {att[-1]['t']:.0f}s\n")

for m, s, e in segs:
    if e - s < 5:
        continue
    aa = [x for x in att if s <= x["t"] <= e]
    gg = [x for x in gpos if s <= x["t"] <= e]
    rolls = np.array([x["roll"] for x in aa])
    pitches = np.array([x["pitch"] for x in aa])
    spd = np.sqrt(np.array([x["vx"] for x in gg]) ** 2 + np.array([x["vy"] for x in gg]) ** 2)
    alts = np.array([x["alt"] for x in gg])
    ec = rolls - np.mean(rolls)
    zc = np.sum(np.diff(np.sign(ec)) != 0)
    hz = zc / (2 * (e - s)) if e > s else 0
    print(f"{m:8s} {s:6.0f}-{e:6.0f}s ({e-s:4.0f}s)")
    print(f"  Roll std={np.std(rolls):.2f}° max={np.max(np.abs(rolls)):.1f}°  Pitch std={np.std(pitches):.2f}°")
    print(f"  地速 mean={np.mean(spd):.2f} max={np.max(spd):.2f} std={np.std(spd):.2f} m/s")
    print(f"  高度 std={np.std(alts):.3f}m  晃频~{hz:.2f}Hz")
    print()

print("参考 — 7/31上午 Loiter 939-950s: roll_std=3.28° spd_mean=0.34 alt_std=0.025m")
print("参考 — 7/31上午 AltHold悬停: roll_std=1.87° alt_std=0.029m")

# params
parms = {}
mlog2 = mavutil.mavlogfile(path, notimestamps=True)
while True:
    m = mlog2.recv_match(type="PARAM_VALUE", blocking=False)
    if m is None:
        break
    parms[m.param_id.strip(chr(0))] = m.param_value

print("\n" + "=" * 70)
print("本次 LOIT 参数 vs 建议")
print("=" * 70)
rows = [
    ("LOIT_SPEED_MS", 12.5, parms.get("LOIT_SPEED_MS"), 4.0),
    ("LOIT_BRK_ACC_M", 2.5, parms.get("LOIT_BRK_ACC_M"), 4.0),
    ("LOIT_ACC_MAX_M", 4.57, parms.get("LOIT_ACC_MAX_M"), 2.5),
    ("LOIT_ANG_MAX", 25, parms.get("LOIT_ANG_MAX"), 18),
    ("LOIT_BRK_DELAY", 1.0, parms.get("LOIT_BRK_DELAY"), 0.5),
    ("PSC_NE_VEL_P", 2.0, parms.get("PSC_NE_VEL_P"), 1.5),
    ("PSC_NE_VEL_I", 1.0, parms.get("PSC_NE_VEL_I"), 0.8),
    ("PSC_NE_POS_P", 1.0, parms.get("PSC_NE_POS_P"), 1.0),
]
for name, old, new, sug in rows:
    if new is None:
        continue
    ok = "OK" if abs(float(new) - sug) < 0.51 or name == "LOIT_ACC_MAX_M" else "未到位"
    if name == "LOIT_BRK_ACC_M" and new == 2.5:
        ok = "未改!"
    print(f"  {name:18s} 改前={old}  本次={new}  建议={sug}  [{ok}]")
