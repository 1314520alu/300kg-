"""Full ROLL axis control analysis."""
import numpy as np
from pymavlink import DFReader

LOG = r"C:\Users\alu\Desktop\300kg飞机\2026-07-30 19-42-01(1).log"


def main():
    mlog = DFReader.DFReader_text(LOG)
    t0_us = None
    att, rcin, rate, pidr, rcou, gps, parm = [], [], [], [], [], [], {}

    while True:
        m = mlog.recv_match(blocking=False)
        if m is None:
            break
        if not hasattr(m, "TimeUS"):
            continue
        if t0_us is None:
            t0_us = m.TimeUS
        ts = (m.TimeUS - t0_us) / 1e6
        t = m.get_type()
        if t == "ATT":
            att.append([ts, m.DesRoll, m.Roll])
        elif t == "RCIN":
            rcin.append([ts, m.C1])
        elif t == "RATE":
            rate.append([ts, m.R, getattr(m, "DesR", np.nan)])
        elif t == "PIDR":
            pidr.append([ts, m.Tar, m.Act, m.Err, m.P, m.I, m.D])
        elif t == "RCOU":
            rcou.append([ts] + [getattr(m, f"C{i}") for i in range(1, 13)])
        elif t == "GPS" and m.I == 0:
            gps.append([ts, m.Spd])
        elif t == "PARM":
            parm[m.Name] = m.Value

    a = np.array(att)
    r = np.array(rcin)
    t = a[:, 0]
    des, roll = a[:, 1], a[:, 2]
    err = des - roll
    rc_t, ch1 = r[:, 0], r[:, 1]
    ch1c = ch1 - np.median(ch1[(rc_t > 100) & (rc_t < 400)])

    keys = [
        "ATC_ANG_RLL_P", "ATC_ANG_LIM_TC", "ATC_INPUT_TC", "ATC_ANGLE_MAX",
        "ATC_ACC_R_MAX", "ATC_ACC_P_MAX", "ATC_RATE_R_MAX",
        "ATC_RAT_RLL_P", "ATC_RAT_RLL_I", "ATC_RAT_RLL_D",
        "ATC_RAT_RLL_FLTT", "ATC_RAT_RLL_FLTD", "ATC_RAT_RLL_IMAX",
        "ATC_THR_MIX_MIN", "ATC_THR_MIX_MAX", "MOT_THST_HOVER",
        "PHLD_BRK_RATE", "LOIT_BRK_ACC", "LOIT_SPEED_MS",
    ]
    print("=" * 65)
    print("ROLL 控制链关键参数")
    print("=" * 65)
    for k in keys:
        v = parm.get(k, "?")
        default_hint = ""
        if k == "ATC_ACC_R_MAX" and v != "?":
            default_hint = f"  (默认1100, 当前仅为默认的 {float(v)/1100*100:.1f}%)"
        print(f"  {k:22s} = {v}{default_hint}")

    print("\n" + "=" * 65)
    print("1. 跟踪误差分层")
    print("=" * 65)
    masks = [
        ("全程", np.ones(len(t), bool)),
        ("解锁飞行", (t > 107) & (t < 1451)),
        ("大杆 |des|>10°", np.abs(des) > 10),
        ("回中 |des|<3 且 |roll|>8°", (np.abs(des) < 3) & (np.abs(roll) > 8)),
        ("过冲 des与实际同号且|差|>5", (np.sign(des) == np.sign(roll)) & (np.abs(err) > 5)),
    ]
    for name, m in masks:
        e, ro = err[m], roll[m]
        if len(e) < 5:
            continue
        print(f"  {name}:")
        print(f"    n={len(e)}  err均值={np.mean(e):.2f}° std={np.std(e):.2f}° "
              f"p95|err|={np.percentile(np.abs(e), 95):.2f}° max|roll|={np.max(np.abs(ro)):.1f}°")

    print("\n" + "=" * 65)
    print("2. 过冲统计（进入大角度时）")
    print("=" * 65)
    overs = []
    for i in range(5, len(t) - 30):
        if abs(des[i] - des[i - 1]) > 3 and abs(des[i]) > 8:
            w = slice(i, min(i + 25, len(t)))
            delta = roll[w] - des[w]
            idx = int(np.argmax(np.abs(delta)))
            overs.append(abs(delta[idx]))
    if overs:
        ovs = np.array(overs)
        print(f"  事件数={len(overs)}  过冲均值={np.mean(ovs):.2f}° p95={np.percentile(ovs, 95):.2f}° max={np.max(ovs):.2f}°")

    if rate:
        rt = np.array(rate)
        print("\n" + "=" * 65)
        print("3. 角速度环 RATE")
        print("=" * 65)
        for label, s, e in [("悬停", 660, 720), ("大杆进入", 1278, 1285), ("松杆回正", 1286, 1300)]:
            m = (rt[:, 0] >= s) & (rt[:, 0] <= e)
            ra, rd = rt[m, 1], rt[m, 2]
            print(f"  {label}: 期望角速 max={np.nanmax(np.abs(rd)):.1f}°/s  实际 max={np.nanmax(np.abs(ra)):.1f}°/s")
            lag = rd - ra
            print(f"           角速误差 std={np.nanstd(lag):.2f} p95={np.nanpercentile(np.abs(lag), 95):.1f}°/s")

    if pidr:
        p = np.array(pidr)
        print("\n" + "=" * 65)
        print("4. 内环 PIDR")
        print("=" * 65)
        for label, s, e in [("悬停", 660, 720), ("大杆进入", 1278, 1285), ("松杆回正", 1286, 1300)]:
            m = (p[:, 0] >= s) & (p[:, 0] <= e)
            sub = p[m]
            print(f"  {label}: |Err| mean={np.mean(np.abs(sub[:, 3])):.3f}  "
                  f"P={np.mean(sub[:, 4]):.3f} I={np.mean(sub[:, 5]):.3f} I_peak={np.max(np.abs(sub[:, 5])):.3f} D={np.mean(sub[:, 6]):.3f}")

    if rcou:
        rc = np.array(rcou)
        print("\n" + "=" * 65)
        print("5. 电机混控余量 RCOU")
        print("=" * 65)
        hover_pwm = 1100 + (1940 - 1100) * parm.get("MOT_THST_HOVER", 0.257)
        for label, s, e in [("悬停", 660, 670), ("大杆横滚", 1280, 1290)]:
            m = (rc[:, 0] >= s) & (rc[:, 0] <= e)
            ch = rc[m, 1:13]
            pm = np.mean(ch, 0)
            print(f"  {label}: 左右电机差={np.max(pm)-np.min(pm):.0f}us  最低PWM={np.min(pm):.0f}  "
                  f"距悬停基准={hover_pwm-np.min(pm):.0f}us")

    print("\n" + "=" * 65)
    print("6. 松杆回正时间")
    print("=" * 65)
    rec3 = []
    for i in range(20, len(t) - 100):
        idx = np.searchsorted(rc_t, t[i])
        if idx >= len(ch1c):
            continue
        if abs(ch1c[idx]) > 250 and abs(roll[i]) > 10:
            for j in range(i + 1, min(i + 80, len(t))):
                idxj = np.searchsorted(rc_t, t[j])
                if idxj >= len(ch1c):
                    break
                if abs(ch1c[idxj]) < 40 and abs(des[j]) < 5:
                    for k in range(j, min(j + 120, len(t))):
                        if abs(roll[k]) < 3:
                            rec3.append(t[k] - t[j])
                            break
                    break
    if rec3:
        print(f"  松杆到|roll|<3°: 中位={np.median(rec3):.2f}s p95={np.percentile(rec3, 95):.2f}s n={len(rec3)}")

    acc = float(parm.get("ATC_ACC_R_MAX", 80))
    ang_p = float(parm.get("ATC_ANG_RLL_P", 3))
    print("\n" + "=" * 65)
    print("7. ATC_ACC_R_MAX 物理含义与实测对比")
    print("=" * 65)
    print(f"  当前值: {acc} deg/s²  (ArduPilot默认1100, 你的是默认的 {acc/1100*100:.1f}%)")
    print(f"  含义: 限制 roll 角速度的最大变化率（input shaping 加速度上限）")
    print(f"  0→30°/s 最快需: {30/acc:.2f}s")
    print(f"  0→60°/s 最快需: {60/acc:.2f}s")
    print(f"  0→90°/s 最快需: {90/acc:.2f}s")
    # angle loop commanded rate approx
    for angle in [10, 20, 25]:
        cmd_rate = ang_p * angle  # simplified deg/s estimate
        t_reach = cmd_rate / acc
        print(f"  若外环对{angle}°误差求{cmd_rate:.0f}°/s角速, 加速到位至少需 {t_reach:.2f}s")

    if rate:
        rt = np.array(rate)
        m = (rt[:, 0] >= 1278) & (rt[:, 0] <= 1290)
        dra = np.diff(rt[m, 1]) / np.diff(rt[m, 0])
        print(f"  日志大机动段实测 |d(rate)/dt| max={np.max(np.abs(dra)):.0f} p95={np.percentile(np.abs(dra),95):.0f} deg/s²")
        if np.max(np.abs(dra)) < acc * 1.5:
            print("  → 实测角加速度未达到 ATC_ACC_R_MAX 上限，该参数不是当前瓶颈")
        else:
            print("  → 实测接近或触及 ATC_ACC_R_MAX 限制")

    if gps:
        g = np.array(gps)
        print("\n" + "=" * 65)
        print("8. 大杆后水平漂移 (GPS)")
        print("=" * 65)
        for te in [676, 950, 1283]:
            m = (g[:, 0] >= te) & (g[:, 0] <= te + 8)
            if np.any(m):
                print(f"  t={te}s后8s: 地速 mean={np.mean(g[m,1]):.2f} max={np.max(g[m,1]):.2f} m/s")


if __name__ == "__main__":
    main()
