import sys
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
from pymavlink import DFReader
from pathlib import Path

LOG = next(Path(r"C:\Users\alu\Desktop\300kg飞机").glob("*第六*.bin"))
r = DFReader.DFReader_binary(str(LOG))
parm = {}
att, rate, rcin, motb = [], [], [], []
while True:
    m = r.recv_match(blocking=False)
    if m is None:
        break
    t = m.get_type()
    if t == "PARM":
        parm[m.Name] = m.Value
        continue
    if not hasattr(m, "TimeUS"):
        continue
    ts = m.TimeUS / 1e6
    if t == "ATT":
        att.append((ts, m.DesYaw, m.Yaw))
    elif t == "RATE":
        rate.append((ts, m.YDes, m.Y))
    elif t == "RCIN":
        rcin.append((ts, getattr(m, "C4", np.nan)))
    elif t == "MOTB":
        motb.append((
            ts, getattr(m, "ThrOut", np.nan), getattr(m, "ThrAvMx", np.nan),
            getattr(m, "ThLimit", 0), getattr(m, "YawAv", np.nan),
            getattr(m, "YawMn", np.nan), getattr(m, "YawMx", np.nan),
        ))

keys = [
    "ATC_SLEW_YAW", "ATC_ACCEL_Y_MAX", "ATC_ANG_YAW_P", "ATC_RATE_Y_MAX",
    "ATC_INPUT_TC", "MOT_YAW_HEADROOM", "ATC_RAT_YAW_P", "ATC_RAT_YAW_I",
    "ATC_RAT_YAW_D", "ATC_RAT_YAW_FLTT", "ATC_RAT_YAW_FLTD",
    "THR_MID", "MOT_THST_HOVER", "ATC_THR_MIX_MIN", "ATC_THR_MIX_MAX",
]
for k in keys:
    v = parm.get(k, None)
    print(f"{k:22s} = {v if v is not None else '(未记录)'}")

att = np.array(att)
rate = np.array(rate)
rc = np.array(rcin)
mb = np.array(motb)
a, b = 358, 1109

wrap = lambda x: (x + 180) % 360 - 180

rcs = rc[(rc[:, 0] >= a) & (rc[:, 0] <= b)]
med = np.median(rcs[:, 1])
active = np.abs(rcs[:, 1] - med) > 400
idx = np.where(np.diff(active.astype(int)) == 1)[0]
print(f"\n偏航杆事件: {len(idx)}")
for i in idx[:10]:
    t0 = rcs[i, 0]
    s_att = att[(att[:, 0] >= t0) & (att[:, 0] <= t0 + 4)]
    if len(s_att) < 5:
        continue
    dy = wrap(s_att[:, 1] - s_att[:, 2])
    peak = np.max(np.abs(dy))
    signs = np.sign(dy)
    changes = int(np.sum(signs[1:] * signs[:-1] < 0))
    s_rate = rate[(rate[:, 0] >= t0) & (rate[:, 0] <= t0 + 4)]
    if len(s_rate) > 3:
        jerk = np.diff(s_rate[:, 2]) / np.maximum(np.diff(s_rate[:, 0]), 1e-3)
        jp95 = float(np.percentile(np.abs(jerk), 95))
    else:
        jp95 = 0.0
    # attitude overshoot: actual passes desired heading
    des_yaw = s_att[:, 1]
    act_yaw = s_att[:, 2]
    # check if act overshoots des in stick direction
    stick_dir = np.sign(rcs[i, 1] - med)
    overshoot_att = False
    if stick_dir != 0 and len(dy) > 3:
        # error flips sign = overshoot
        overshoot_att = np.any(np.sign(dy[1:]) != np.sign(dy[0]))
    print(f"  @{t0:.0f}s stick={rcs[i,1]-med:+.0f} att_peak_err={peak:.1f}° "
          f"err_flip={overshoot_att} zero_cross={changes} jerk_p95={jp95:.0f}°/s²")

mb = mb[(mb[:, 0] >= a) & (mb[:, 0] <= b)]
print(f"\nMOTB ThrOut mean={np.nanmean(mb[:, 1]):.3f} ThrAvMx mean={np.nanmean(mb[:, 2]):.3f}")
print(f"ThLimit>0: {np.mean(mb[:, 3] > 0) * 100:.1f}%")
if mb.shape[1] > 4 and np.isfinite(mb[:, 4]).any():
    print(f"YawAv mean={np.nanmean(mb[:, 4]):.3f} YawMn={np.nanmean(mb[:, 5]):.3f} YawMx={np.nanmean(mb[:, 6]):.3f}")

# compare segment before/after YAW_P=0.5 bump
for seg_a, seg_b, name in [(358, 694, "YAW_P=0.3"), (695, 860, "YAW_P调高段"), (931, 1109, "最终YAW_P=0.315")]:
    s = att[(att[:, 0] >= seg_a) & (att[:, 0] <= seg_b)]
    dy = wrap(s[:, 1] - s[:, 2])
    sr = rate[(rate[:, 0] >= seg_a) & (rate[:, 0] <= seg_b)]
    print(f"\n{name}: att_err p95={np.percentile(np.abs(dy),95):.2f}° "
          f"rate_err p95={np.percentile(np.abs(sr[:,2]-sr[:,1]),95):.1f}°/s")
