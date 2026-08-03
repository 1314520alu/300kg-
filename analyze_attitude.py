"""Analyze ArduPilot DataFlash log attitude data."""
import numpy as np
from pymavlink import DFReader

LOG_PATH = r"C:\Users\alu\Desktop\300kg飞机\2026-07-30 19-42-01(1).log"


def parse_log():
    mlog = DFReader.DFReader_text(LOG_PATH)
    att_data = []
    mode_changes = []
    arm_events = []
    gps_data = []
    vibe_data = []
    t0_us = None

    while True:
        m = mlog.recv_match(blocking=False)
        if m is None:
            break
        t = m.get_type()
        if t0_us is None and t == "ATT":
            t0_us = m.TimeUS
        if t0_us is None:
            continue
        if not hasattr(m, "TimeUS"):
            continue

        ts = (m.TimeUS - t0_us) / 1e6
        if t == "ATT":
            att_data.append({
                "t": ts,
                "des_roll": m.DesRoll, "roll": m.Roll,
                "des_pitch": m.DesPitch, "pitch": m.Pitch,
                "des_yaw": m.DesYaw, "yaw": m.Yaw,
                "err_roll": m.DesRoll - m.Roll,
                "err_pitch": m.DesPitch - m.Pitch,
            })
        elif t == "MODE":
            mode_name = m.Mode if isinstance(m.Mode, str) else str(m.Mode)
            mode_changes.append({"t": ts, "mode": mode_name})
        elif t == "ARM":
            arm_events.append({"t": ts, "armed": m.ArmState})
        elif t == "GPS" and m.I == 0:
            gps_data.append({"t": ts, "alt": m.Alt, "spd": m.Spd, "vz": m.VZ})
        elif t == "VIBE" and m.IMU == 0:
            vibe_data.append({"t": ts, "x": m.VibeX, "y": m.VibeY, "z": m.VibeZ})

    return att_data, mode_changes, arm_events, gps_data, vibe_data


def stats_line(name, arr):
    return (
        f"{name}: mean={np.mean(arr):.2f}°, std={np.std(arr):.2f}°, "
        f"min={np.min(arr):.2f}°, max={np.max(arr):.2f}°, "
        f"p95(|x|)={np.percentile(np.abs(arr), 95):.2f}°"
    )


def armed_segments(arm_events, t_end):
    segments = []
    armed = False
    seg_start = None
    for e in arm_events:
        if e["armed"] == 1 and not armed:
            armed = True
            seg_start = e["t"]
        elif e["armed"] == 0 and armed:
            armed = False
            segments.append((seg_start, e["t"]))
            seg_start = None
    if armed and seg_start is not None:
        segments.append((seg_start, t_end))
    return segments


def main():
    att_data, mode_changes, arm_events, gps_data, vibe_data = parse_log()
    times = np.array([d["t"] for d in att_data])
    rolls = np.array([d["roll"] for d in att_data])
    pitches = np.array([d["pitch"] for d in att_data])
    yaws = np.array([d["yaw"] for d in att_data])
    err_rolls = np.array([d["err_roll"] for d in att_data])
    err_pitches = np.array([d["err_pitch"] for d in att_data])

    print(f"Total duration: {times[-1]:.1f}s ({times[-1]/60:.1f} min)")
    print(f"ATT samples: {len(att_data)} @ ~{len(att_data)/times[-1]:.1f} Hz")

    print("\n=== 全程姿态统计 ===")
    print(stats_line("Roll", rolls))
    print(stats_line("Pitch", pitches))
    print(stats_line("Yaw", yaws))
    print(stats_line("Roll误差(Des-Act)", err_rolls))
    print(stats_line("Pitch误差(Des-Act)", err_pitches))

    print("\n=== 解锁/上锁事件 ===")
    for e in arm_events:
        state = "解锁" if e["armed"] == 1 else "上锁"
        print(f"  t={e['t']:.1f}s  {state}")

    print("\n=== 飞行模式切换 ===")
    for m in mode_changes:
        print(f"  t={m['t']:.1f}s  mode={m['mode']}")

    segments = armed_segments(arm_events, times[-1])
    print("\n=== 解锁飞行时段姿态 ===")
    for i, (s, e) in enumerate(segments):
        mask = (times >= s) & (times <= e)
        if not np.any(mask):
            continue
        r, p, er, ep = rolls[mask], pitches[mask], err_rolls[mask], err_pitches[mask]
        print(f"\n  时段{i+1}: {s:.1f}s - {e:.1f}s ({e-s:.1f}s)")
        print(f"    Roll:  [{np.min(r):.1f}, {np.max(r):.1f}]°  std={np.std(r):.2f}°")
        print(f"    Pitch: [{np.min(p):.1f}, {np.max(p):.1f}]°  std={np.std(p):.2f}°")
        print(f"    Roll误差 p95: {np.percentile(np.abs(er), 95):.2f}°")
        print(f"    Pitch误差 p95: {np.percentile(np.abs(ep), 95):.2f}°")

    if gps_data:
        alts = np.array([g["alt"] for g in gps_data])
        spds = np.array([g["spd"] for g in gps_data])
        gtimes = np.array([g["t"] for g in gps_data])
        print("\n=== GPS ===")
        print(f"  高度范围: {np.min(alts):.1f}m ~ {np.max(alts):.1f}m (Δ{np.max(alts)-np.min(alts):.1f}m)")
        print(f"  最大地速: {np.max(spds):.2f} m/s ({np.max(spds)*3.6:.1f} km/h)")
        for seg_s, seg_e in segments:
            gmask = (gtimes >= seg_s) & (gtimes <= seg_e)
            if np.any(gmask):
                print(f"  飞行时段 {seg_s:.0f}-{seg_e:.0f}s: 高度 {np.min(alts[gmask]):.1f}~{np.max(alts[gmask]):.1f}m")

    print("\n=== 大姿态事件 (|roll|>15° 或 |pitch|>15°) ===")
    big_mask = (np.abs(rolls) > 15) | (np.abs(pitches) > 15)
    big_idx = np.where(big_mask)[0]
    if len(big_idx) == 0:
        print("  无超过15°的大姿态事件")
    else:
        clusters = []
        start = big_idx[0]
        prev = big_idx[0]
        for idx in big_idx[1:]:
            if idx - prev > 10:
                clusters.append((start, prev))
                start = idx
            prev = idx
        clusters.append((start, prev))
        for s, e in clusters[:20]:
            print(
                f"  t={times[s]:.1f}-{times[e]:.1f}s: "
                f"roll={rolls[s]:.1f}°~{rolls[e]:.1f}°, "
                f"pitch={pitches[s]:.1f}°~{pitches[e]:.1f}°"
            )
        if len(clusters) > 20:
            print(f"  ... 共 {len(clusters)} 个时段")

    if vibe_data:
        vx = np.array([v["x"] for v in vibe_data])
        vy = np.array([v["y"] for v in vibe_data])
        vz = np.array([v["z"] for v in vibe_data])
        print("\n=== 振动 (IMU0) ===")
        print(f"  VibeX: mean={np.mean(vx):.3f}, max={np.max(vx):.3f}")
        print(f"  VibeY: mean={np.mean(vy):.3f}, max={np.max(vy):.3f}")
        print(f"  VibeZ: mean={np.mean(vz):.3f}, max={np.max(vz):.3f}")

    print("\n=== 各模式姿态 (解锁时段) ===")
    for seg_s, seg_e in segments:
        for i, mc in enumerate(mode_changes):
            mode_start = mc["t"]
            mode_end = mode_changes[i + 1]["t"] if i + 1 < len(mode_changes) else times[-1]
            s = max(seg_s, mode_start)
            e = min(seg_e, mode_end)
            if s >= e:
                continue
            mask = (times >= s) & (times <= e)
            if np.sum(mask) < 5:
                continue
            r, p = rolls[mask], pitches[mask]
            print(
                f"  [{s:.0f}-{e:.0f}s] {mc['mode']}: "
                f"roll_std={np.std(r):.2f}° pitch_std={np.std(p):.2f}° "
                f"roll=[{np.min(r):.1f},{np.max(r):.1f}]° "
                f"pitch=[{np.min(p):.1f},{np.max(p):.1f}]°"
            )

    # Rate of change (angular velocity proxy)
    dt = np.diff(times)
    roll_rate = np.diff(rolls) / dt
    pitch_rate = np.diff(pitches) / dt
    print("\n=== 角速度 (由ATT差分估算) ===")
    print(f"  Roll rate:  max={np.max(np.abs(roll_rate)):.1f}°/s, p95={np.percentile(np.abs(roll_rate),95):.1f}°/s")
    print(f"  Pitch rate: max={np.max(np.abs(pitch_rate)):.1f}°/s, p95={np.percentile(np.abs(pitch_rate),95):.1f}°/s")

    # Ground idle attitude (before first arm)
    if segments:
        pre_mask = times < segments[0][0]
        if np.any(pre_mask):
            print("\n=== 地面待机 (首次解锁前) ===")
            print(f"  Roll:  mean={np.mean(rolls[pre_mask]):.2f}° std={np.std(rolls[pre_mask]):.2f}°")
            print(f"  Pitch: mean={np.mean(pitches[pre_mask]):.2f}° std={np.std(pitches[pre_mask]):.2f}°")


if __name__ == "__main__":
    main()
