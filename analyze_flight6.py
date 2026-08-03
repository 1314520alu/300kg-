"""第六次试飞：动态陷波 + 在线加D，分段对比“变慢/变快”。"""
import sys
from pathlib import Path

import numpy as np
from pymavlink import DFReader

sys.stdout.reconfigure(encoding="utf-8")
BASE = Path(r"C:\Users\alu\Desktop\300kg飞机")
OUT = BASE / "charts_flight6"
OUT.mkdir(exist_ok=True)
LOG = next(BASE.glob("*第六*.bin"))

# 按在线改参分段（相对日志 TimeUS）
EPOCHS = [
    (355, 418, "陷波开 + 旧D(R0.021/P0.018)  [用户感觉变慢]"),
    (418, 607, "加D中 (R0.023~0.026 / P0.021~0.022)"),
    (608, 690, "D到位+小加P (R0.028/P0.024, P↑)  [感觉变快]"),
    (690, 950, "偏航PID反复调整段"),
]


def load():
    r = DFReader.DFReader_binary(str(LOG))
    D = {k: [] for k in [
        "ATT_t", "ATT_DesRoll", "ATT_Roll", "ATT_DesPitch", "ATT_Pitch",
        "RATE_t", "RATE_R", "RATE_RDes", "RATE_P", "RATE_PDes",
        "PIDR_t", "PIDR_P", "PIDR_D", "PIDP_t", "PIDP_P", "PIDP_D",
        "RCIN_t", "RCIN_C1", "RCIN_C2",
        "RCOU_t", "RCOU_C1", "RCOU_C2", "RCOU_C3", "RCOU_C4",
        "RCOU_C5", "RCOU_C6", "RCOU_C7", "RCOU_C8",
        "CTUN_t", "CTUN_ThO", "CTUN_Alt",
        "PM_t", "PM_Load",
        "ESC_t", "ESC_i", "ESC_rpm",
        "IMU_t", "IMU_i", "IMU_gx",
    ]}
    types = set()
    while True:
        m = r.recv_match(blocking=False)
        if m is None:
            break
        t = m.get_type()
        types.add(t)
        if not hasattr(m, "TimeUS"):
            continue
        ts = m.TimeUS / 1e6
        if t == "ATT":
            D["ATT_t"].append(ts)
            D["ATT_DesRoll"].append(m.DesRoll); D["ATT_Roll"].append(m.Roll)
            D["ATT_DesPitch"].append(m.DesPitch); D["ATT_Pitch"].append(m.Pitch)
        elif t == "RATE":
            D["RATE_t"].append(ts)
            D["RATE_R"].append(m.R); D["RATE_RDes"].append(m.RDes)
            D["RATE_P"].append(m.P); D["RATE_PDes"].append(m.PDes)
        elif t == "PIDR":
            D["PIDR_t"].append(ts); D["PIDR_P"].append(m.P); D["PIDR_D"].append(m.D)
        elif t == "PIDP":
            D["PIDP_t"].append(ts); D["PIDP_P"].append(m.P); D["PIDP_D"].append(m.D)
        elif t == "RCIN":
            D["RCIN_t"].append(ts); D["RCIN_C1"].append(m.C1); D["RCIN_C2"].append(m.C2)
        elif t == "RCOU":
            D["RCOU_t"].append(ts)
            for i in range(1, 9):
                D[f"RCOU_C{i}"].append(getattr(m, f"C{i}", np.nan))
        elif t == "CTUN":
            D["CTUN_t"].append(ts); D["CTUN_ThO"].append(m.ThO); D["CTUN_Alt"].append(m.Alt)
        elif t == "PM":
            D["PM_t"].append(ts); D["PM_Load"].append(getattr(m, "Load", np.nan))
        elif t == "ESC":
            D["ESC_t"].append(ts); D["ESC_i"].append(int(m.Instance)); D["ESC_rpm"].append(m.RPM)
        elif t == "IMU":
            D["IMU_t"].append(ts); D["IMU_i"].append(int(m.I))
            D["IMU_gx"].append(np.degrees(m.GyrX))
    out = {k: np.asarray(v, dtype=float) for k, v in D.items()}
    np.savez_compressed(OUT / "flight6.npz", **out)
    print("msg types with BAT/ISB:", sorted(x for x in types if "ISB" in x or x.startswith("BAT")))
    return out


def tf(u, y, fs, nper=256):
    if len(u) < nper:
        nper = 2 ** int(np.log2(max(len(u), 4)))
    if nper < 64:
        return None, None, None
    win = np.hanning(nper)
    Pyu = np.zeros(nper // 2 + 1, dtype=complex)
    Puu = np.zeros(nper // 2 + 1)
    Pyy = np.zeros(nper // 2 + 1)
    n = 0
    for i in range(0, len(u) - nper + 1, nper // 2):
        U = np.fft.rfft((u[i:i + nper] - u[i:i + nper].mean()) * win)
        Y = np.fft.rfft((y[i:i + nper] - y[i:i + nper].mean()) * win)
        Pyu += Y * np.conj(U); Puu += np.abs(U) ** 2; Pyy += np.abs(Y) ** 2
        n += 1
    if n < 2:
        return None, None, None
    H = Pyu / np.maximum(Puu, 1e-12)
    coh = np.abs(Pyu) ** 2 / np.maximum(Puu * Pyy, 1e-12)
    return np.fft.rfftfreq(nper, 1 / fs), H, coh


def rate_lag(D, a, b):
    s = (D["RATE_t"] >= a) & (D["RATE_t"] <= b)
    if s.sum() < 50:
        return None
    t = D["RATE_t"][s]
    des, act = D["RATE_RDes"][s], D["RATE_R"][s]
    fs = 1 / np.median(np.diff(t))
    tu = np.arange(t[0], t[-1], 1 / fs)
    du = np.interp(tu, t, des) - np.mean(des)
    au = np.interp(tu, t, act) - np.mean(act)
    n = int(min(fs * 1.0, len(tu) // 4))
    if n < 3:
        return None
    lags = np.arange(0, n + 1)
    cc = [np.corrcoef(du[:len(du) - l], au[l:])[0, 1] for l in lags]
    best = lags[int(np.nanargmax(cc))]
    err = np.abs(des - act)
    return dict(lag_ms=best / fs * 1000, corr=float(np.nanmax(cc)),
                lag_p95=float(np.percentile(err, 95)),
                max_des=float(np.max(np.abs(des))), max_act=float(np.max(np.abs(act))))


def seg_stats(D, a, b, label):
    print(f"\n### {label}\n    [{a:.0f}-{b:.0f}s]")
    s = (D["ATT_t"] >= a) & (D["ATT_t"] <= b)
    if s.sum() < 30:
        print("  数据不足"); return
    er = D["ATT_DesRoll"][s] - D["ATT_Roll"][s]
    ep = D["ATT_DesPitch"][s] - D["ATT_Pitch"][s]
    print(f"  姿态跟踪: Roll err p95={np.percentile(np.abs(er),95):.2f}° std={np.std(er):.2f}°")
    print(f"            Pitch err p95={np.percentile(np.abs(ep),95):.2f}° std={np.std(ep):.2f}°")

    # 闭环谐振
    fs = 1 / np.median(np.diff(D["ATT_t"][s]))
    tu = np.arange(a, b, 1 / fs)
    for nm, kd, ka in [("Roll", "ATT_DesRoll", "ATT_Roll"), ("Pitch", "ATT_DesPitch", "ATT_Pitch")]:
        u = np.interp(tu, D["ATT_t"][s], D[kd][s])
        y = np.interp(tu, D["ATT_t"][s], D[ka][s])
        fr, H, coh = tf(u, y, fs, nper=min(256, max(64, len(u) // 4)))
        if fr is None:
            continue
        ok = (fr > 0.1) & (fr < 2.0) & (coh > 0.45)
        if ok.sum() < 3:
            print(f"  {nm} 频响: 相干不足 (激励 std={np.std(u):.2f}°)")
            continue
        mag = 20 * np.log10(np.abs(H[ok]))
        i = int(np.argmax(mag))
        print(f"  {nm} 谐振: {mag[i]:+.2f} dB @ {fr[ok][i]:.2f} Hz  (激励std={np.std(u):.2f}°)")

    rl = rate_lag(D, a, b)
    if rl:
        print(f"  角速度跟踪: 延迟≈{rl['lag_ms']:.0f} ms  corr={rl['corr']:.3f}  "
              f"|R-RDes| p95={rl['lag_p95']:.1f}  maxDes={rl['max_des']:.0f} maxR={rl['max_act']:.0f}")

    for nm, pre in [("Roll", "PIDR"), ("Pitch", "PIDP")]:
        s = (D[f"{pre}_t"] >= a) & (D[f"{pre}_t"] <= b)
        P, Dd = D[f"{pre}_P"][s], D[f"{pre}_D"][s]
        print(f"  {nm} PID: P_std={np.std(P):.4f} D_std={np.std(Dd):.4f} D/P={np.std(Dd)/max(np.std(P),1e-9):.2f}")

    s = (D["RCOU_t"] >= a) & (D["RCOU_t"] <= b)
    stds = [np.std(D[f"RCOU_C{i}"][s]) for i in range(1, 9)]
    print(f"  电机抖动 std={np.mean(stds):.1f} us")

    # 松杆子段
    t, c1, c2 = D["RCIN_t"], D["RCIN_C1"], D["RCIN_C2"]
    s = (t >= a) & (t <= b)
    if s.sum() > 20:
        m1, m2 = np.median(c1[s]), np.median(c2[s])
        quiet = s & (np.abs(c1 - m1) < 30) & (np.abs(c2 - m2) < 30)
        # find longest contiguous quiet
        tt = t[quiet] if quiet.any() else np.array([])
        if tt.size > 50:
            # approximate: use all quiet points in epoch
            sa = (D["ATT_t"] >= a) & (D["ATT_t"] <= b)
            # mask att by nearest rc quiet - simpler: std when des near 0
            sa2 = sa & (np.abs(D["ATT_DesRoll"]) < 2) & (np.abs(D["ATT_DesPitch"]) < 2)
            if sa2.sum() > 30:
                print(f"  近松杆姿态: Roll std={np.std(D['ATT_Roll'][sa2]):.2f}° "
                      f"Pitch std={np.std(D['ATT_Pitch'][sa2]):.2f}°")


def main():
    print("=" * 78)
    print(f"第六次试飞  {LOG.name}")
    print("=" * 78)
    D = load()
    print(f"ATT n={len(D['ATT_t'])}  span={D['ATT_t'][-1]-D['ATT_t'][0]:.0f}s")

    s = (D["PM_t"] > 350) & (D["PM_t"] < 950)
    if s.any():
        print(f"CPU Load max={np.nanmax(D['PM_Load'][s])/10:.1f}%")

    # ESC hover rpm in first epoch
    s = (D["ESC_t"] >= 360) & (D["ESC_t"] <= 400) & (D["ESC_rpm"] > 100)
    if s.any():
        # average across motors roughly
        print(f"悬停转速样本 mean≈{np.mean(D['ESC_rpm'][s]):.0f} RPM → f1≈{np.mean(D['ESC_rpm'][s])/60:.2f} Hz")

    for a, b, lab in EPOCHS:
        seg_stats(D, a, b, lab)

    print("\n" + "=" * 78)
    print("解释")
    print("=" * 78)
    print("""
  动态陷波(BW=8, 跟踪~19Hz + 2阶~38Hz)会引入额外相位滞后。
  在姿态环工作频段(~0.5Hz)滞后通常不大，但叠加已有的
  INS_GYRO_FILTER=12 + FLTD/FLTT=6 后，角速度环阻尼/相位储备变化，
  飞手常感觉为：跟手变软、抬头回中变慢（“反应变慢”）。

  加 D 直接提高角速度阻尼与高频反馈力度，补偿陷波带来的相位损失，
  所以主观上会“又加快/更跟手”。这与本次分段数据应一致。
""")


if __name__ == "__main__":
    main()
