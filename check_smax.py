"""按 ArduPilot 官方方法从日志确定 ATC_RAT_*_SMAX。

官方判据 (ardupilot.org/copter/docs/common-servo-limit-cycle-detection.html):
  - SMAX 应设在实测峰值 slew rate "之上或略高"
  - 理想情况下只偶尔触发，不应频繁触发
  - 设太低会导致响应迟钝：增益最多被削减到标称值的 10%
  - 触发情况记录在 PIDx.Dmod (< 1 即表示增益被削减)

用法:
    python check_smax.py 00000091.BIN
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from pymavlink import DFReader

sys.stdout.reconfigure(encoding="utf-8")

AXES = [("Roll", "PIDR", "ATC_RAT_RLL_SMAX"),
        ("Pitch", "PIDP", "ATC_RAT_PIT_SMAX"),
        ("Yaw", "PIDY", "ATC_RAT_YAW_SMAX")]


def load(path):
    p = Path(path)
    rdr = (DFReader.DFReader_text(str(p)) if p.suffix.lower() == ".log"
           else DFReader.DFReader_binary(str(p)))
    data = {k: {"t": [], "SRate": [], "Dmod": [], "P": [], "D": []} for _, k, _ in AXES}
    rcou, parm = {"t": [], "C1": []}, {}
    while True:
        m = rdr.recv_match(blocking=False)
        if m is None:
            break
        t = m.get_type()
        if t == "PARM":
            parm[m.Name] = m.Value
        elif t == "RCOU":
            rcou["t"].append(m.TimeUS / 1e6)
            rcou["C1"].append(getattr(m, "C1", np.nan))
        elif t in data:
            d = data[t]
            d["t"].append(m.TimeUS / 1e6)
            for f in ("SRate", "Dmod", "P", "D"):
                d[f].append(getattr(m, f, np.nan))
    for k in data:
        for f in data[k]:
            data[k][f] = np.asarray(data[k][f], dtype=float)
    rcou = {k: np.asarray(v, dtype=float) for k, v in rcou.items()}
    return data, rcou, parm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    args = ap.parse_args()
    data, rcou, parm = load(args.log)

    fly = rcou["C1"] > 1200
    if fly.sum() < 100:
        print("未找到有效飞行段")
        return
    a, b = rcou["t"][fly][0] + 10, rcou["t"][fly][-1] - 10

    print("=" * 76)
    print(f"SMAX 取值核算  {Path(args.log).name}   飞行段 {a:.0f}~{b:.0f}s")
    print("=" * 76)

    # 先看噪声状态，决定这份日志能不能用来定 SMAX
    print("\n【前提检查：D 项是否被噪声主导】")
    noisy = False
    for nm, key, _ in AXES[:2]:
        d = data[key]
        s = (d["t"] >= a) & (d["t"] <= b)
        if s.sum() < 100:
            continue
        ratio = np.nanstd(d["D"][s]) / max(np.nanstd(d["P"][s]), 1e-9)
        flag = "  <== 噪声主导" if ratio > 1.0 else "  ok"
        if ratio > 1.0:
            noisy = True
        print(f"  {nm:6s} D项std/P项std = {ratio:.2f}{flag}")
    if noisy:
        print("\n  [警告] D 项仍被噪声主导。此时 SRate 主要由噪声撑起，")
        print("         用这份日志定出的 SMAX 没有意义，开启后等于让噪声")
        print("         去随机削减 P 和 D 增益。请先做完陷波再回来跑本脚本。")

    print("\n【PIDx.SRate 实测分布】")
    print(f"{'轴':6s} {'中位':>8s} {'p90':>8s} {'p95':>8s} {'p99':>8s} {'max':>9s} {'当前SMAX':>9s}")
    print("-" * 76)
    rec = {}
    for nm, key, pname in AXES:
        d = data[key]
        s = (d["t"] >= a) & (d["t"] <= b)
        sr = d["SRate"][s]
        sr = sr[np.isfinite(sr)]
        if sr.size == 0:
            continue
        cur = parm.get(pname, 0.0)
        print(f"{nm:6s} {np.median(sr):8.1f} {np.percentile(sr,90):8.1f} "
              f"{np.percentile(sr,95):8.1f} {np.percentile(sr,99):8.1f} {np.max(sr):9.1f} {cur:9.1f}")
        rec[nm] = (sr, pname)

    print("\n【不同 SMAX 取值的触发占比】")
    for nm, (sr, pname) in rec.items():
        line = f"  {nm:6s} "
        for smax in (25, 50, 75, 100, 150):
            line += f"{smax}:{np.mean(sr > smax)*100:5.1f}%  "
        print(line)
    print("  (目标：触发占比 < 1%，即只在极端动作时偶尔生效)")

    print("\n【建议值】")
    for nm, (sr, pname) in rec.items():
        p99, mx = np.percentile(sr, 99), np.max(sr)
        v = max(10, np.ceil(mx * 1.3 / 5) * 5)
        print(f"  {pname:20s} = {v:5.0f}   (实测 p99={p99:.1f} max={mx:.1f}，取 1.3×max)")

    # 已启用时检查实际削减情况
    print("\n【Dmod 实际削减情况】(仅当 SMAX 已启用时有意义)")
    for nm, key, pname in AXES:
        d = data[key]
        s = (d["t"] >= a) & (d["t"] <= b)
        dm = d["Dmod"][s]
        dm = dm[np.isfinite(dm)]
        if dm.size == 0:
            continue
        frac = np.mean(dm < 0.99) * 100
        tag = ""
        if frac > 10:
            tag = "  <== 削减过于频繁，SMAX 偏低，调高"
        elif frac > 0:
            tag = "  <== 偶尔削减，正常"
        print(f"  {nm:6s} Dmod<1 占比 {frac:5.1f}%   最小 Dmod={np.min(dm):.2f}{tag}")


if __name__ == "__main__":
    main()
