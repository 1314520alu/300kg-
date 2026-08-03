"""调参验收脚本 —— 每飞完一次跑一遍，自动打分决定能否进下一阶段。

用法:
    python check_tune.py 00000092.BIN
    python check_tune.py 00000092.BIN --base 00000091.BIN   # 与基线对比

判据来自第三次飞行(00000091.BIN)的实测基线。
"""
import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from pymavlink import DFReader

sys.stdout.reconfigure(encoding="utf-8")

OK, BAD, WARN = "[通过]", "[未通过]", "[注意]"

# 验收门限
TH = {
    "dp_ratio": 1.0,        # D项std / P项std   必须 < 1
    "rcou_std": 25.0,       # 电机输出抖动 us   必须 < 25
    "peak_db": 2.0,         # 姿态闭环谐振峰 dB 必须 < 2
    "overshoot": 2.0,       # 满杆回中反向过冲 deg 中位 < 2
    "settle": 1.5,          # 收敛到 ±3° 秒     < 1.5
    "cpu": 70.0,            # CPU 负载 %        < 70
}

# 第三次飞行基线
BASELINE = {
    "dp_roll": 2.26, "dp_pitch": 3.73, "rcou_std": 51.0,
    "peak_roll": 4.27, "peak_pitch": 4.81,
    "overshoot": 4.02, "settle": 3.20,
}


def load(path):
    p = Path(path)
    rdr = (DFReader.DFReader_text(str(p)) if p.suffix.lower() == ".log"
           else DFReader.DFReader_binary(str(p)))
    d = defaultdict(lambda: defaultdict(list))
    parm = {}
    isbh, isbd = [], []
    while True:
        m = rdr.recv_match(blocking=False)
        if m is None:
            break
        t = m.get_type()
        if t == "PARM":
            parm[m.Name] = m.Value
            continue
        if t == "ISBH":
            isbh.append(dict(seq=m.N, typ=m.type, inst=m.instance, mul=m.mul,
                             smp=m.smp_cnt, us=m.SampleUS, rate=m.smp_rate))
            continue
        if t == "ISBD":
            isbd.append(dict(seq=m.N, x=np.asarray(m.x, dtype=float),
                             y=np.asarray(m.y, dtype=float), z=np.asarray(m.z, dtype=float)))
            continue
        if t not in ("ATT", "RATE", "RCOU", "RCIN", "PIDR", "PIDP", "IMU", "PM", "MODE", "CTUN"):
            continue
        ts = getattr(m, "TimeUS", None)
        if ts is None:
            continue
        d[t]["t"].append(ts / 1e6)
        for f in m.get_fieldnames():
            if f == "TimeUS":
                continue
            v = getattr(m, f, np.nan)
            d[t][f].append(v if isinstance(v, (int, float)) else np.nan)
    out = {}
    for k, v in d.items():
        out[k] = {f: np.asarray(a, dtype=float) for f, a in v.items()}
    return out, parm, isbh, isbd


def flight_window(D):
    """取起飞后到降落前的区间（用 RCOU 判定）。"""
    if "RCOU" not in D:
        return None
    t, c1 = D["RCOU"]["t"], D["RCOU"]["C1"]
    fly = c1 > 1200
    if fly.sum() < 100:
        return None
    return t[fly][0] + 10, t[fly][-1] - 10


def tf(u, y, fs, nper=512):
    if len(u) < nper:
        nper = 2 ** int(np.log2(len(u)))
    win = np.hanning(nper)
    Pyu = np.zeros(nper // 2 + 1, dtype=complex)
    Puu = np.zeros(nper // 2 + 1)
    Pyy = np.zeros(nper // 2 + 1)
    for i in range(0, len(u) - nper + 1, nper // 2):
        U = np.fft.rfft((u[i:i + nper] - u[i:i + nper].mean()) * win)
        Y = np.fft.rfft((y[i:i + nper] - y[i:i + nper].mean()) * win)
        Pyu += Y * np.conj(U); Puu += np.abs(U) ** 2; Pyy += np.abs(Y) ** 2
    H = Pyu / np.maximum(Puu, 1e-12)
    coh = np.abs(Pyu) ** 2 / np.maximum(Puu * Pyy, 1e-12)
    return np.fft.rfftfreq(nper, 1 / fs), H, coh


def resonance(D, a, b, des_key, act_key):
    if "ATT" not in D:
        return None
    t = D["ATT"]["t"]
    s = (t >= a) & (t <= b)
    if s.sum() < 300:
        return None
    fs = 1 / np.median(np.diff(t[s]))
    tu = np.arange(a, b, 1 / fs)
    u = np.interp(tu, t[s], D["ATT"][des_key][s])
    y = np.interp(tu, t[s], D["ATT"][act_key][s])
    f, H, coh = tf(u, y, fs)
    ok = (f > 0.1) & (f < 3.0) & (coh > 0.5)
    if ok.sum() < 3:
        return None
    mag = 20 * np.log10(np.abs(H[ok]))
    i = int(np.argmax(mag))
    return float(mag[i]), float(f[ok][i])


def pid_budget(D, key, a, b):
    if key not in D:
        return None
    t = D[key]["t"]
    s = (t >= a) & (t <= b)
    if s.sum() < 100:
        return None
    P, I, Dd = D[key]["P"][s], D[key]["I"][s], D[key]["D"][s]
    return float(np.nanstd(P)), float(np.nanstd(I)), float(np.nanstd(Dd))


def step_response(D, a, b):
    if "RCIN" not in D or "ATT" not in D:
        return None, None, 0
    t_rc, c1 = D["RCIN"]["t"], D["RCIN"]["C1"]
    med = np.median(c1[(t_rc >= a) & (t_rc <= b)])
    dev = c1 - med
    ta, des, act = D["ATT"]["t"], D["ATT"]["DesRoll"], D["ATT"]["Roll"]
    ev = []
    last_t = -1e9
    for i in range(3, len(t_rc)):
        if not (a <= t_rc[i] <= b):
            continue
        if abs(dev[i - 3]) > 300 and abs(dev[i]) < 60 and t_rc[i] - last_t > 3:
            last_t = t_rc[i]
            w = (ta >= t_rc[i]) & (ta <= t_rc[i] + 4)
            if w.sum() < 15:
                continue
            dd, aa, tt = des[w], act[w], ta[w]
            sign = np.sign(dev[i - 3])
            over = float(-sign * np.min(sign * aa))
            settle = np.nan
            for j in range(len(tt)):
                if np.all(np.abs(aa[j:] - dd[j:]) < 3):
                    settle = tt[j] - t_rc[i]
                    break
            ev.append((over, settle))
    if not ev:
        return None, None, 0
    arr = np.array(ev, dtype=float)
    return float(np.nanmedian(arr[:, 0])), float(np.nanmedian(arr[:, 1])), len(ev)


def batch_fft(isbh, isbd):
    """用 ISBH/ISBD 批采样数据做真实频谱（需 INS_LOG_BAT_MASK>0）。"""
    if not isbh or not isbd:
        return None
    by_seq = {h["seq"]: h for h in isbh}
    acc, fr, n = None, None, 0
    for d in isbd:
        h = by_seq.get(d["seq"])
        if h is None or h["typ"] != 0:      # 0 = gyro
            continue
        fs = h["rate"]
        x = d["x"] * h["mul"]
        if len(x) < 32:
            continue
        w = np.hanning(len(x))
        sp = np.abs(np.fft.rfft((x - x.mean()) * w))
        f = np.fft.rfftfreq(len(x), 1 / fs)
        if acc is None or len(acc) != len(sp):
            acc, fr, n = sp.astype(float), f, 1
        else:
            acc += sp; n += 1
    if acc is None or n < 5:
        return None
    acc /= n
    band = fr > 5
    return float(fr[band][np.argmax(acc[band])]), fr, acc


def imu_alias_peak(D, a, b):
    if "IMU" not in D:
        return None
    t, gx, inst = D["IMU"]["t"], D["IMU"]["GyrX"], D["IMU"].get("I")
    s = (t >= a) & (t <= b)
    if inst is not None:
        s &= (inst == 0)
    if s.sum() < 500:
        return None
    ts, xs = t[s], np.degrees(gx[s])
    fs = 1 / np.median(np.diff(ts))
    tu = np.arange(ts[0], ts[-1], 1 / fs)
    xu = np.interp(tu, ts, xs)
    nper = min(256, len(xu))
    win = np.hanning(nper)
    acc, n = None, 0
    for i in range(0, len(xu) - nper + 1, nper // 2):
        sp = np.abs(np.fft.rfft((xu[i:i + nper] - xu[i:i + nper].mean()) * win)) ** 2
        acc = sp if acc is None else acc + sp
        n += 1
    f = np.fft.rfftfreq(nper, 1 / fs)
    acc = np.sqrt(acc / n)
    band = f > 1
    return float(np.std(xu)), float(f[band][np.argmax(acc[band])]), fs


def verdict(label, value, limit, base=None, lower_is_better=True, unit=""):
    if value is None or not np.isfinite(value):
        print(f"  {WARN} {label}: 数据不足")
        return None
    good = value < limit if lower_is_better else value > limit
    tag = OK if good else BAD
    b = f"   (基线 {base:.2f})" if base is not None else ""
    print(f"  {tag} {label}: {value:.2f}{unit}  门限 {'<' if lower_is_better else '>'} {limit}{unit}{b}")
    return good


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--stage", type=int, default=0, help="当前阶段 1/2/3")
    args = ap.parse_args()

    print("=" * 78)
    print(f"调参验收  {Path(args.log).name}")
    print("=" * 78)
    D, parm, isbh, isbd = load(args.log)
    win = flight_window(D)
    if win is None:
        print("未找到有效飞行段")
        return
    a, b = win
    print(f"飞行段 {a:.0f} ~ {b:.0f} s  ({b-a:.0f}s)\n")

    print("当前关键参数:")
    for k in ["INS_HNTCH_ENABLE", "INS_HNTCH_MODE", "INS_HNTCH_FREQ", "INS_HNTCH_BW",
              "INS_HNTCH_HMNCS", "INS_GYRO_FILTER", "ATC_RAT_RLL_D", "ATC_RAT_PIT_D",
              "ATC_RAT_RLL_FLTD", "ATC_RAT_RLL_SMAX", "ATC_ANG_RLL_P", "ATC_ANG_PIT_P",
              "ATC_INPUT_TC", "INS_LOG_BAT_MASK", "LOG_BITMASK"]:
        if k in parm:
            print(f"    {k:20s} = {parm[k]}")

    # ---------- 阶段一：噪声 ----------
    print("\n" + "-" * 78)
    print("阶段一验收：噪声")
    print("-" * 78)
    pr = pid_budget(D, "PIDR", a, b)
    pp = pid_budget(D, "PIDP", a, b)
    s1 = []
    if pr:
        print(f"  Roll  P std={pr[0]:.4f}  I std={pr[1]:.4f}  D std={pr[2]:.4f}")
        s1.append(verdict("Roll  D/P 幅值比", pr[2] / max(pr[0], 1e-9), TH["dp_ratio"],
                          BASELINE["dp_roll"]))
    if pp:
        print(f"  Pitch P std={pp[0]:.4f}  I std={pp[1]:.4f}  D std={pp[2]:.4f}")
        s1.append(verdict("Pitch D/P 幅值比", pp[2] / max(pp[0], 1e-9), TH["dp_ratio"],
                          BASELINE["dp_pitch"]))
    if "RCOU" in D:
        t = D["RCOU"]["t"]; s = (t >= a) & (t <= b)
        stds = [np.nanstd(D["RCOU"][f"C{i}"][s]) for i in range(1, 9)
                if f"C{i}" in D["RCOU"] and np.nanmax(D["RCOU"][f"C{i}"][s]) > 1200]
        if stds:
            s1.append(verdict("电机输出抖动 std", float(np.mean(stds)), TH["rcou_std"],
                              BASELINE["rcou_std"], unit=" us"))

    bf = batch_fft(isbh, isbd)
    if bf:
        print(f"  {OK} 批采样频谱可用：陀螺主峰 {bf[0]:.1f} Hz（真实频率，可据此设陷波）")
    else:
        ia = imu_alias_peak(D, a, b)
        if ia:
            print(f"  {WARN} 无批采样数据(INS_LOG_BAT_MASK=0)，只能看混叠谱：")
            print(f"        IMU0 GyrX std={ia[0]:.2f} deg/s  混叠主峰 {ia[1]:.2f} Hz "
                  f"(采样 {ia[2]:.0f} Hz，真实频率在 {ia[2]/2:.1f} Hz 以上)")

    if "PM" in D and "Load" in D["PM"]:
        t = D["PM"]["t"]; s = (t >= a) & (t <= b)
        cpu_load = np.nanmax(D["PM"]["Load"][s]) / 10.0
        verdict("CPU 峰值负载", float(cpu_load), TH["cpu"], unit=" %")

    # ---------- 阶段二：阻尼 ----------
    print("\n" + "-" * 78)
    print("阶段二验收：阻尼 / 过冲")
    print("-" * 78)
    s2 = []
    rr = resonance(D, a, b, "DesRoll", "Roll")
    rp = resonance(D, a, b, "DesPitch", "Pitch")
    if rr:
        print(f"  Roll  谐振峰 {rr[0]:+.2f} dB @ {rr[1]:.2f} Hz")
        s2.append(verdict("Roll  谐振峰", rr[0], TH["peak_db"], BASELINE["peak_roll"], unit=" dB"))
    if rp:
        print(f"  Pitch 谐振峰 {rp[0]:+.2f} dB @ {rp[1]:.2f} Hz")
        s2.append(verdict("Pitch 谐振峰", rp[0], TH["peak_db"], BASELINE["peak_pitch"], unit=" dB"))
    ov, st, n = step_response(D, a, b)
    if n:
        print(f"  满杆回中事件 n={n}")
        s2.append(verdict("反向过冲中位", ov, TH["overshoot"], BASELINE["overshoot"], unit=" °"))
        s2.append(verdict("收敛±3°用时中位", st, TH["settle"], BASELINE["settle"], unit=" s"))
    else:
        print(f"  {WARN} 没有满杆回中动作，无法评估过冲。测试时请做 3 次满杆滚转 doublet。")

    # ---------- 结论 ----------
    print("\n" + "=" * 78)
    ok1 = all(x for x in s1 if x is not None) and s1
    ok2 = all(x for x in s2 if x is not None) and s2
    if not ok1:
        print("结论：噪声未达标 —— 不要动 D，继续做阶段一（陷波 / 降滤波）")
    elif not ok2:
        print("结论：噪声已达标 —— 可以进阶段二，按步长加 ATC_RAT_*_D")
    else:
        print("结论：噪声和阻尼都达标 —— 可以进阶段三，降 ATC_INPUT_TC 提跟手")
    print("=" * 78)


if __name__ == "__main__":
    main()
