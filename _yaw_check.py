import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
D = np.load(r"C:\Users\alu\Desktop\300kg飞机\_flight3.npz")
A, B = 3220.0, 4640.0

t = D["ATT_t"]; s = (t >= A) & (t <= B)
dy = D["ATT_DesYaw"][s] - D["ATT_Yaw"][s]
dy = (dy + 180) % 360 - 180
print(f"Yaw 跟踪误差: std={np.std(dy):.2f}°  p95|.|={np.percentile(np.abs(dy),95):.2f}°  max={np.max(np.abs(dy)):.2f}°")

ty = D["PIDY_t"]; sy = (ty >= A) & (ty <= B)
print(f"Yaw PID: P std={np.std(D['PIDY_P'][sy]):.4f}  I std={np.std(D['PIDY_I'][sy]):.4f} "
      f"I范围 {np.min(D['PIDY_I'][sy]):+.3f}~{np.max(D['PIDY_I'][sy]):+.3f}  D std={np.std(D['PIDY_D'][sy]):.4f}")
tot = D['PIDY_P'][sy] + D['PIDY_I'][sy] + D['PIDY_D'][sy]
print(f"Yaw 总输出 p95|.|={np.percentile(np.abs(tot),95):.3f}  max={np.max(np.abs(tot)):.3f} (>0.5 说明偏航权限吃紧)")

for nm in ["PIDR", "PIDP", "PIDY"]:
    lim = D[f"{nm}_Limit"][(D[f"{nm}_t"] >= A) & (D[f"{nm}_t"] <= B)]
    print(f"{nm}_Limit 触发占比: {np.nanmean(lim > 0)*100:.2f}%")

tm = D["MOTB_t"]; sm = (tm >= A) & (tm <= B)
print(f"\nMOTB: ThrOut mean={np.nanmean(D['MOTB_ThrOut'][sm]):.3f}  "
      f"ThrAvMx mean={np.nanmean(D['MOTB_ThrAvMx'][sm]):.3f}  "
      f"ThLimit>0 占比={np.nanmean(D['MOTB_ThLimit'][sm] > 0)*100:.2f}%  "
      f"LiftMax mean={np.nanmean(D['MOTB_LiftMax'][sm]):.3f}")

# Throttle stick activity (is pilot also pumping throttle?)
tr = D["RCIN_t"]; sr = (tr >= A) & (tr <= B)
c3 = D["RCIN_C3"][sr]
print(f"\n油门杆: 中位={np.median(c3):.0f}  std={np.std(c3):.0f}  范围 {np.min(c3):.0f}~{np.max(c3):.0f}")

# vibration per axis over time
tv = D["VIBE_t"]; sv = (tv >= A) & (tv <= B)
print(f"振动: X mean={np.nanmean(D['VIBE_VibeX'][sv]):.2f} p95={np.nanpercentile(D['VIBE_VibeX'][sv],95):.2f}  "
      f"Y mean={np.nanmean(D['VIBE_VibeY'][sv]):.2f} p95={np.nanpercentile(D['VIBE_VibeY'][sv],95):.2f}  "
      f"Z mean={np.nanmean(D['VIBE_VibeZ'][sv]):.2f} p95={np.nanpercentile(D['VIBE_VibeZ'][sv],95):.2f}")
