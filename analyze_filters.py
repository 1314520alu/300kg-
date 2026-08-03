"""Analyze vibration and filter parameters from logs."""
import sys
from pathlib import Path

import numpy as np
from pymavlink import DFReader

sys.stdout.reconfigure(encoding="utf-8")

LOG = r"C:\Users\alu\Desktop\300kg飞机\2026-07-31 09-23-15(第一次飞行 调整角加速度).log"

FILTER_KEYS = [
    "INS_GYRO_FILTER", "INS_ACCEL_FILTER", "INS_HNTCH_ENABLE", "INS_HNTC2_ENABLE",
    "INS_HNTCH_FREQ", "INS_HNTCH_BW", "INS_HNTCH_ATT", "INS_HNTCH_REF",
    "INS_HNTCH_MODE", "INS_HNTCH_OPTS", "INS_HNTCH_HMNCS",
    "ATC_RAT_RLL_FLTT", "ATC_RAT_RLL_FLTD", "ATC_RAT_RLL_FLTE",
    "ATC_RAT_PIT_FLTT", "ATC_RAT_PIT_FLTD", "ATC_RAT_PIT_FLTE",
    "ATC_RAT_YAW_FLTT", "ATC_RAT_YAW_FLTE", "ATC_RAT_YAW_FLTD",
    "ATC_RAT_RLL_P", "ATC_RAT_RLL_D", "ATC_RAT_PIT_D",
    "PSC_D_VEL_FLTE", "PSC_D_VEL_FLTD", "PSC_D_ACC_FLTE",
    "PILOT_THR_FILT", "RC_SPEED", "EK3_HRT_FILT",
    "FFT_ENABLE", "FFT_MINHZ", "FFT_MAXHZ",
]


def parse(path):
    mlog = DFReader.DFReader_text(path)
    t0 = None
    vibe, rate, rcou, parm, arm = [], [], [], {}, []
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
        if t == "VIBE" and getattr(m, "IMU", 0) == 0:
            vibe.append(dict(t=ts, x=m.VibeX, y=m.VibeY, z=m.VibeZ, clip=getattr(m, "Clip", 0)))
        elif t == "RATE":
            vibe  # noqa
            rate.append(dict(t=ts, r=m.R, p=m.P, rout=m.ROut, pout=m.POut))
        elif t == "RCOU":
            rcou.append(dict(t=ts, m=np.mean([getattr(m, f"C{i}") for i in range(1, 13)])))
        elif t == "ARM":
            arm.append(dict(t=ts, s=m.ArmState))
        elif t == "PARM":
            parm[m.Name] = m.Value
    return vibe, rate, rcou, parm, arm


def armed_mask(arm, t_end):
    segs = []
    on, s = False, None
    for e in arm:
        if e["s"] == 1 and not on:
            on, s = True, e["t"]
        elif e["s"] == 0 and on:
            on = False
            segs.append((s, e["t"]))
    if on and s:
        segs.append((s, t_end))
    return segs


def in_seg(t, segs):
    return any(s <= t <= e for s, e in segs)


def main():
    vibe, rate, rcou, parm, arm = parse(LOG)
    t_end = max(vibe[-1]["t"], rate[-1]["t"]) if vibe and rate else 0
    segs = armed_mask(arm, t_end)

    print("=" * 72)
    print("当前滤波相关参数 (7/31)")
    print("=" * 72)
    for k in FILTER_KEYS:
        if k in parm:
            print(f"  {k:26s} = {parm[k]}")
    # any HNTCH in parm
    for k in sorted(parm):
        if "HNTCH" in k or "FTN" in k or "FFT" in k:
            if k not in FILTER_KEYS:
                print(f"  {k:26s} = {parm[k]}")

    vf = [v for v in vibe if in_seg(v["t"], segs)]
    print("\n" + "=" * 72)
    print("振动 VIBE (IMU0, 解锁飞行)")
    print("=" * 72)
    if vf:
        for ax in "xyz":
            arr = np.array([v[ax] for v in vf])
            print(f"  Vibe{ax.upper()}: mean={arr.mean():.2f}  p95={np.percentile(arr,95):.2f}  max={arr.max():.2f}")
        clip = sum(v["clip"] for v in vf)
        print(f"  Clipping 累计: {clip}")
        # ArduPilot vibe thresholds: <30 good, 30-60 acceptable, >60 bad
        vm = np.mean([v["z"] for v in vf])
        print(f"  评估: Z轴 mean={vm:.1f}  ", end="")
        if vm < 30:
            print("良好 (<30)")
        elif vm < 60:
            print("可接受 (30-60)")
        else:
            print("偏高 (>60，建议加强滤波/动平衡)")

    # hover window vibe
    hover = [v for v in vf if 1014 <= v["t"] <= 1044]
    if hover:
        print("\n  悬停窗 1014-1044s:")
        for ax in "xyz":
            arr = np.array([v[ax] for v in hover])
            print(f"    Vibe{ax.upper()}: mean={arr.mean():.2f} p95={np.percentile(arr,95):.2f}")

    # Rate out high-freq proxy: diff of ROut
    rf = [r for r in rate if in_seg(r["t"], segs)]
    rh = [r for r in rf if 1014 <= r["t"] <= 1044]
    if len(rh) > 50:
        t = np.array([r["t"] for r in rh])
        rout = np.array([r["rout"] for r in rh])
        dr = np.diff(rout) / np.diff(t)
        print("\n" + "=" * 72)
        print("内环输出高频成分代理 (悬停 Roll ROut)")
        print("=" * 72)
        print(f"  ROut std={rout.std():.4f}  |dROut/dt| p95={np.percentile(np.abs(dr),95):.4f}")

    # Motor PWM rate of change as vibration driver
    rcf = [r for r in rcou if in_seg(r["t"], segs)]
    rch = [r for r in rcf if 1014 <= r["t"] <= 1044]
    if len(rch) > 50:
        pwm = np.array([r["m"] for r in rch])
        t = np.array([r["t"] for r in rch])
        dp = np.diff(pwm) / np.diff(t)
        print("\n" + "=" * 72)
        print("电机平均 PWM 变化率 (悬停)")
        print("=" * 72)
        print(f"  PWM std={pwm.std():.1f}us  |dPWM/dt| p95={np.percentile(np.abs(dp),95):.0f} us/s")

    # Estimate motor/prop freq from hover throttle ~0.25, 73 inch prop
  # rough: hover RPM depends on motor KV and voltage - hard to estimate
  # Use vibe dominant - without FFT log we use rules of thumb for 73" prop on 120V
    print("\n" + "=" * 72)
    print("滤波设置建议 (基于日志)")
    print("=" * 72)


if __name__ == "__main__":
    main()
