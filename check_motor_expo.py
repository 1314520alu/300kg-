"""Verify hover motor PWM vs MOT_THST_EXPO and MOT_THST_HOVER."""
import numpy as np
from pymavlink import DFReader

LOG = r"C:\Users\alu\Desktop\300kg飞机\2026-07-30 19-42-01(1).log"


def thrust_expo_actuator(throttle: float, expo: float) -> float:
    """ArduPilot AP_MotorsMulticopter thrust expo curve."""
    if expo <= 0:
        return throttle
    return throttle * (1.0 + expo) / (1.0 + expo * (1.0 - 2.0 * throttle))


def thrust_to_pwm(throttle_in, expo, spin_min, spin_max, pwm_min, pwm_max):
    act = thrust_expo_actuator(throttle_in, expo)
    out = spin_min + (spin_max - spin_min) * act
    out = max(spin_min, min(spin_max, out))
    pwm = pwm_min + (pwm_max - pwm_min) * out
    return act, out, pwm


def pwm_to_thrust(pwm, expo, spin_min, spin_max, pwm_min, pwm_max):
    out = (pwm - pwm_min) / (pwm_max - pwm_min)
    out = max(spin_min, min(spin_max, out))
    act = (out - spin_min) / (spin_max - spin_min) if spin_max > spin_min else 0.0
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2.0
        if thrust_expo_actuator(mid, expo) < act:
            lo = mid
        else:
            hi = mid
    return act, out, (lo + hi) / 2.0


def main():
    mlog = DFReader.DFReader_text(LOG)
    t0 = None
    rcou, ctun, bat, parm = [], [], [], {}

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
        if t == "RCOU":
            rcou.append([ts] + [getattr(m, f"C{i}") for i in range(1, 13)])
        elif t == "CTUN":
            ctun.append([ts, m.ThO, m.ThH])
        elif t == "BAT" and m.Inst == 0:
            bat.append([ts, m.Volt])
        elif t == "PARM":
            parm[m.Name] = m.Value

    rc = np.array(rcou)
    ct = np.array(ctun) if ctun else None
    bt = np.array(bat) if bat else None

    expo = float(parm.get("MOT_THST_EXPO", 0.3))
    hover = float(parm.get("MOT_THST_HOVER", 0.257))
    pwm_min = float(parm.get("MOT_PWM_MIN", 1100))
    pwm_max = float(parm.get("MOT_PWM_MAX", 1940))
    spin_min = float(parm.get("MOT_SPIN_MIN", 0.15))
    spin_max = float(parm.get("MOT_SPIN_MAX", 0.85))

    print("=== MOT 参数 ===")
    for k in ["MOT_THST_EXPO", "MOT_THST_HOVER", "MOT_PWM_MIN", "MOT_PWM_MAX",
              "MOT_SPIN_MIN", "MOT_SPIN_MAX", "MOT_BAT_VOLT_MAX", "MOT_BAT_VOLT_MIN"]:
        print(f"  {k} = {parm.get(k, '?')}")

    windows = [(660, 720, "AltHold 悬停"), (474, 520, "早期悬停"), (1405, 1450, "末段悬停")]
    for s, e, label in windows:
        m = (rc[:, 0] >= s) & (rc[:, 0] <= e)
        if not np.any(m):
            continue
        ch = rc[m, 1:13]
        pwm_mean = np.mean(ch, axis=0)
        pwm_all = np.mean(pwm_mean)

        act, out, pwm_pred = thrust_to_pwm(hover, expo, spin_min, spin_max, pwm_min, pwm_max)
        _, _, thr_inv = pwm_to_thrust(pwm_all, expo, spin_min, spin_max, pwm_min, pwm_max)

        print(f"\n=== {label} [{s}-{e}s] ===")
        print(f"  12路PWM均值: {pwm_all:.1f} us  (spread {np.max(pwm_mean)-np.min(pwm_mean):.0f} us)")
        print(f"  理论PWM(MOT_THST_HOVER={hover:.4f}, EXPO={expo}): {pwm_pred:.1f} us")
        print(f"  误差: {pwm_all - pwm_pred:+.1f} us ({(pwm_all/pwm_pred-1)*100:+.1f}%)")
        print(f"  反推等效油门 thrust_in: {thr_inv:.4f}  vs  HOVER={hover:.4f} ({(thr_inv/hover-1)*100:+.1f}%)")

        if ct is not None:
            cm = (ct[:, 0] >= s) & (ct[:, 0] <= e)
            if np.any(cm):
                print(f"  CTUN ThO均值: {np.mean(ct[cm, 1]):.4f}  ThH均值: {np.mean(ct[cm, 2]):.4f}")

        if bt is not None:
            bm = (bt[:, 0] >= s) & (bt[:, 0] <= e)
            if np.any(bm):
                print(f"  电池电压均值: {np.mean(bt[bm, 1]):.1f} V")

    print("\n=== 不同 EXPO 下理论悬停 PWM (hover=0.257) ===")
    actual = np.mean(rc[(rc[:, 0] >= 660) & (rc[:, 0] <= 720), 1:13])
    for ex in [0.0, 0.2, 0.3, 0.55, 0.65, 0.75]:
        _, _, p = thrust_to_pwm(hover, ex, spin_min, spin_max, pwm_min, pwm_max)
        print(f"  EXPO={ex:.2f} -> PWM={p:.0f}  (与实测差 {actual-p:+.0f} us)")

    print("\n=== 推力曲线线性度检查 (EXPO=0.3) ===")
    print("  thrust_in | actuator | norm_out | PWM")
    for t_in in [0.10, 0.15, 0.20, 0.257, 0.30, 0.40, 0.50, 0.60, 0.70]:
        a, o, p = thrust_to_pwm(t_in, expo, spin_min, spin_max, pwm_min, pwm_max)
        print(f"  {t_in:.3f}     | {a:.3f}    | {o:.3f}    | {p:.0f}")

    print("\n=== PWM 余量 (悬停段) ===")
    pwm_h = np.mean(rc[(rc[:, 0] >= 660) & (rc[:, 0] <= 720), 1:13])
    norm = (pwm_h - pwm_min) / (pwm_max - pwm_min)
    print(f"  悬停PWM={pwm_h:.0f}  占全行程 {norm*100:.1f}%")
    print(f"  向上余量 {pwm_max-pwm_h:.0f} us  向下余量 {pwm_h-pwm_min:.0f} us")
    print(f"  在SPIN_MIN={spin_min}~SPIN_MAX={spin_max}映射下，归一化输出={(norm-spin_min)/(spin_max-spin_min) if spin_max>spin_min else 0:.3f}")


if __name__ == "__main__":
    main()
