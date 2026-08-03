"""Flight 3 deep dive: closed-loop frequency response, actuator lag, D-term noise budget."""
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pymavlink import DFReader

sys.stdout.reconfigure(encoding="utf-8")
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

BASE = Path(r"C:\Users\alu\Desktop\300kg飞机")
OUT = BASE / "charts_flight3"
D = np.load(BASE / "_flight3.npz")
T0, T1 = 3220.0, 4640.0


def uniform(prefix, key, fs=10.0):
    t = D[f"{prefix}_t"]
    s = (t >= T0) & (t <= T1)
    tu = np.arange(T0, T1, 1 / fs)
    return tu, np.interp(tu, t[s], D[key][s])


def tf_estimate(u, y, fs, nper=512):
    """Welch cross-spectrum transfer function y/u."""
    step = nper // 2
    win = np.hanning(nper)
    Pyu = np.zeros(nper // 2 + 1, dtype=complex)
    Puu = np.zeros(nper // 2 + 1)
    Pyy = np.zeros(nper // 2 + 1)
    n = 0
    for i in range(0, len(u) - nper + 1, step):
        U = np.fft.rfft((u[i:i + nper] - u[i:i + nper].mean()) * win)
        Y = np.fft.rfft((y[i:i + nper] - y[i:i + nper].mean()) * win)
        Pyu += Y * np.conj(U)
        Puu += np.abs(U) ** 2
        Pyy += np.abs(Y) ** 2
        n += 1
    H = Pyu / np.maximum(Puu, 1e-12)
    coh = np.abs(Pyu) ** 2 / np.maximum(Puu * Pyy, 1e-12)
    f = np.fft.rfftfreq(nper, 1 / fs)
    return f, H, coh


def freq_response():
    print("=" * 82)
    print("【闭环频率响应  实际姿态 / 期望姿态】(飞手大幅打杆提供了充分激励)")
    print("=" * 82)
    fs = 10.0
    for nm, ku, ky in [("Roll", "ATT_DesRoll", "ATT_Roll"), ("Pitch", "ATT_DesPitch", "ATT_Pitch")]:
        _, u = uniform("ATT", ku, fs)
        _, y = uniform("ATT", ky, fs)
        f, H, coh = tf_estimate(u, y, fs)
        mag = 20 * np.log10(np.abs(H) + 1e-9)
        ph = np.degrees(np.unwrap(np.angle(H)))
        ok = (f > 0.05) & (f < 4.5) & (coh > 0.5)
        if not ok.any():
            continue
        fo, mo, po = f[ok], mag[ok], ph[ok]
        i_pk = np.argmax(mo)
        # -3dB bandwidth
        bw = np.nan
        for i in range(len(fo)):
            if mo[i] < -3:
                bw = fo[i]
                break
        # frequency where phase = -90 deg
        f90 = np.nan
        for i in range(len(po)):
            if po[i] < -90:
                f90 = fo[i]
                break
        print(f"  {nm}:")
        print(f"    谐振峰 {mo[i_pk]:+5.2f} dB @ {fo[i_pk]:.2f} Hz  (放大 {10**(mo[i_pk]/20):.2f} 倍)"
              f"  {'<= 阻尼不足!' if mo[i_pk] > 1.5 else ''}")
        print(f"    -3dB 带宽 {bw:.2f} Hz     相位滞后 90° 处 {f90:.2f} Hz")
        idx = [np.argmin(np.abs(fo - x)) for x in (0.2, 0.3, 0.5, 0.8, 1.0)]
        print("    " + "  ".join(f"{fo[i]:.2f}Hz:{mo[i]:+.1f}dB/{po[i]:+.0f}°" for i in idx))

    fig, ax = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    for nm, ku, ky in [("Roll", "ATT_DesRoll", "ATT_Roll"), ("Pitch", "ATT_DesPitch", "ATT_Pitch")]:
        _, u = uniform("ATT", ku, fs)
        _, y = uniform("ATT", ky, fs)
        f, H, coh = tf_estimate(u, y, fs)
        ok = (f > 0.05) & (f < 4.5) & (coh > 0.4)
        ax[0].semilogx(f[ok], 20 * np.log10(np.abs(H[ok])), "-o", ms=3, label=nm)
        ax[1].semilogx(f[ok], np.degrees(np.unwrap(np.angle(H)))[ok], "-o", ms=3, label=nm)
    ax[0].axhline(0, color="k", lw=.7); ax[0].axhline(-3, color="r", ls="--", lw=.7)
    ax[0].set_ylabel("幅值 (dB)"); ax[0].grid(alpha=.3, which="both"); ax[0].legend()
    ax[0].set_title("闭环姿态频率响应 (实际/期望)")
    ax[1].axhline(-90, color="r", ls="--", lw=.7)
    ax[1].set_ylabel("相位 (deg)"); ax[1].set_xlabel("频率 (Hz)")
    ax[1].grid(alpha=.3, which="both"); ax[1].legend()
    fig.tight_layout(); fig.savefig(OUT / "bode.png", dpi=110); plt.close(fig)


def motor_lag():
    print("\n" + "=" * 82)
    print("【执行机构延迟  电机 PWM 指令 -> 实测转速】")
    print("=" * 82)
    r = DFReader.DFReader_binary(str(BASE / "00000091.BIN"))
    esc_t, esc_rpm = defaultdict(list), defaultdict(list)
    rc_t, rc_c = [], defaultdict(list)
    while True:
        m = r.recv_match(blocking=False, type=["ESC", "RCOU"])
        if m is None:
            break
        if m.get_type() == "ESC":
            i = int(m.Instance)
            esc_t[i].append(m.TimeUS / 1e6)
            esc_rpm[i].append(m.RPM)
        else:
            rc_t.append(m.TimeUS / 1e6)
            for c in range(1, 9):
                rc_c[c].append(getattr(m, f"C{c}", np.nan))
    rc_t = np.asarray(rc_t)
    fs = 10.0
    tu = np.arange(T0, T1, 1 / fs)
    lags = []
    for c in range(1, 9):
        i = c - 1
        if i not in esc_t:
            continue
        et, er = np.asarray(esc_t[i]), np.asarray(esc_rpm[i])
        cmd = np.interp(tu, rc_t, np.asarray(rc_c[c]))
        rpm = np.interp(tu, et, er)
        cmd -= cmd.mean(); rpm -= rpm.mean()
        n = int(fs * 1.0)
        ls = np.arange(0, n + 1)
        cc = [np.corrcoef(cmd[:len(cmd) - l], rpm[l:])[0, 1] for l in ls]
        best = ls[int(np.nanargmax(cc))]
        lags.append(best / fs * 1000)
        print(f"  M{c} -> ESC{i}: 延迟 {best/fs*1000:5.0f} ms  相关 {np.nanmax(cc):.3f}")
    if lags:
        print(f"  => 电机响应延迟中位 {np.median(lags):.0f} ms")
    print("  (注: 日志 10Hz，分辨率 100ms；ESC 转速数据与 RCOU 同源采样)")


def d_noise_budget():
    print("\n" + "=" * 82)
    print("【角速度环 D 项噪声预算】")
    print("=" * 82)
    fs = 10.0
    for ax_nm, pre in [("Roll", "PIDR"), ("Pitch", "PIDP")]:
        t = D[f"{pre}_t"]
        s = (t >= T0) & (t <= T1)
        P, I, Dt = D[f"{pre}_P"][s], D[f"{pre}_I"][s], D[f"{pre}_D"][s]
        tot = P + I + Dt
        # high-frequency share (>1 Hz) of the D term
        tu = np.arange(T0, T1, 1 / fs)
        du = np.interp(tu, t[s], Dt)
        pu = np.interp(tu, t[s], P)
        sp_d = np.abs(np.fft.rfft((du - du.mean()) * np.hanning(len(du))))
        sp_p = np.abs(np.fft.rfft((pu - pu.mean()) * np.hanning(len(pu))))
        fr = np.fft.rfftfreq(len(du), 1 / fs)
        hf = fr > 1.5
        lf = (fr > 0.05) & (fr <= 1.5)
        print(f"  {ax_nm}:")
        print(f"    P std={np.std(P):.4f}   I std={np.std(I):.4f}   D std={np.std(Dt):.4f}"
              f"   合计 std={np.std(tot):.4f}")
        print(f"    D/P 幅值比 = {np.std(Dt)/max(np.std(P),1e-9):.2f}   "
              f"{'<= D 项被噪声主导 (正常应 < 1)' if np.std(Dt)/max(np.std(P),1e-9) > 1.2 else ''}")
        print(f"    D 项高频(>1.5Hz)能量占比 = {np.sum(sp_d[hf]**2)/np.sum(sp_d[(fr>0.05)]**2)*100:.0f}%"
              f"   (P 项为 {np.sum(sp_p[hf]**2)/np.sum(sp_p[(fr>0.05)]**2)*100:.0f}%)")
        print(f"    D 项峰值 |D|max={np.max(np.abs(Dt)):.3f}  "
              f"占电机总权限比例 p95={np.percentile(np.abs(Dt),95)*100:.1f}%")

    # motor output noise attributable to control noise
    fly = (D["RCOU_t"] > T0) & (D["RCOU_t"] < T1)
    ch = np.vstack([D[f"RCOU_C{i}"][fly] for i in range(1, 9)])
    hover = np.mean(ch)
    print(f"\n  电机输出: 悬停均值 {hover:.0f}us, 各通道 std ≈ {np.mean(np.std(ch,axis=1)):.0f}us "
          f"(±{np.mean(np.std(ch,axis=1))/840*100:.1f}% 权限持续抖动)")

    # ESC RPM -> expected notch frequency
    print("\n" + "=" * 82)
    print("【谐波陷波应设频率】")
    print("=" * 82)
    print("  ESC 平均转速 ~1150 RPM  =>  桨叶基频 = 1150/60 = 19.2 Hz")
    print("  INS_GYRO_FILTER = 20 Hz  <= 低通截止刚好落在桨叶基频上，几乎不衰减")
    print("  INS_HNTCH_ENABLE = 0     <= 谐波陷波未启用")
    print("  转速范围 1090~1520 RPM   =>  基频 18.2~25.3 Hz (需要动态陷波跟踪)")


def step_metrics():
    print("\n" + "=" * 82)
    print("【满杆阶跃响应指标】(RC 快速回中后 3s 内)")
    print("=" * 82)
    t_rc, c1 = D["RCIN_t"], D["RCIN_C1"]
    med = np.median(c1)
    dev = c1 - med
    ta, des, act = D["ATT_t"], D["ATT_DesRoll"], D["ATT_Roll"]
    events = []
    for i in range(3, len(t_rc) - 1):
        if abs(dev[i - 3]) > 300 and abs(dev[i]) < 60:
            t_rel = t_rc[i]
            if events and t_rel - events[-1][0] < 3:
                continue
            w = (ta >= t_rel) & (ta <= t_rel + 4)
            if w.sum() < 20:
                continue
            dd, aa, tt = des[w], act[w], ta[w]
            sign = np.sign(dev[i - 3])
            # overshoot past zero in the opposite direction
            over = -sign * np.min(sign * aa)
            over_vs_des = np.max(np.abs(aa - dd))
            settle = np.nan
            for j in range(len(tt)):
                if np.all(np.abs(aa[j:] - dd[j:]) < 3):
                    settle = tt[j] - t_rel
                    break
            events.append((t_rel, over, over_vs_des, settle))
    if events:
        a = np.array([[e[1], e[2], e[3]] for e in events], dtype=float)
        print(f"  满杆回中事件 n={len(events)}")
        print(f"  反向过冲角度:      中位 {np.nanmedian(a[:,0]):5.2f}°  p95 {np.nanpercentile(a[:,0],95):5.2f}°")
        print(f"  相对期望最大偏差:  中位 {np.nanmedian(a[:,1]):5.2f}°  p95 {np.nanpercentile(a[:,1],95):5.2f}°")
        print(f"  收敛到 ±3° 用时:   中位 {np.nanmedian(a[:,2]):5.2f}s  p95 {np.nanpercentile(a[:,2],95):5.2f}s")


if __name__ == "__main__":
    freq_response()
    motor_lag()
    d_noise_budget()
    step_metrics()
    print(f"\n图表: {OUT}")
