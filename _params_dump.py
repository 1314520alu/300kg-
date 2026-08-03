"""Dump relevant parameter groups + ESC/IMU sanity for flight 3."""
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from pymavlink import DFReader

sys.stdout.reconfigure(encoding="utf-8")
BASE = Path(r"C:\Users\alu\Desktop\300kg飞机")

GROUPS = {
    "姿态角度环 / 限幅": ["ATC_ANG_RLL_P", "ATC_ANG_PIT_P", "ATC_ANG_YAW_P", "ATC_INPUT_TC",
                    "ATC_ANGLE_MAX", "ATC_SLEW_YAW", "ATC_ACCEL_R_MAX", "ATC_ACCEL_P_MAX",
                    "ATC_ACCEL_Y_MAX", "ATC_ACC_R_MAX", "ATC_ACC_P_MAX", "ATC_ACC_Y_MAX",
                    "ATC_RATE_R_MAX", "ATC_RATE_P_MAX", "ATC_RATE_Y_MAX"],
    "角速度环 PID": ["ATC_RAT_RLL_P", "ATC_RAT_RLL_I", "ATC_RAT_RLL_D", "ATC_RAT_RLL_IMAX",
                 "ATC_RAT_RLL_FLTT", "ATC_RAT_RLL_FLTE", "ATC_RAT_RLL_FLTD", "ATC_RAT_RLL_SMAX",
                 "ATC_RAT_RLL_FF", "ATC_RAT_RLL_D_FF", "ATC_RAT_RLL_NTF", "ATC_RAT_RLL_NEF",
                 "ATC_RAT_PIT_P", "ATC_RAT_PIT_I", "ATC_RAT_PIT_D", "ATC_RAT_PIT_IMAX",
                 "ATC_RAT_PIT_FLTT", "ATC_RAT_PIT_FLTE", "ATC_RAT_PIT_FLTD", "ATC_RAT_PIT_SMAX",
                 "ATC_RAT_YAW_P", "ATC_RAT_YAW_I", "ATC_RAT_YAW_D", "ATC_RAT_YAW_IMAX",
                 "ATC_RAT_YAW_FLTT", "ATC_RAT_YAW_FLTE", "ATC_RAT_YAW_FLTD", "ATC_RAT_YAW_SMAX"],
    "推力/混控": ["ATC_THR_MIX_MIN", "ATC_THR_MIX_MAX", "ATC_THR_MIX_MAN", "MOT_THST_HOVER",
              "MOT_THST_EXPO", "MOT_SPIN_MIN", "MOT_SPIN_MAX", "MOT_SPIN_ARM", "MOT_PWM_MIN",
              "MOT_PWM_MAX", "MOT_PWM_TYPE", "MOT_YAW_HEADROOM", "MOT_BAT_VOLT_MAX",
              "MOT_BAT_VOLT_MIN", "MOT_HOVER_LEARN", "MOT_SLEW_UP_TIME", "MOT_SLEW_DN_TIME",
              "FRAME_CLASS", "FRAME_TYPE"],
    "INS 滤波 / 陷波": ["INS_GYRO_FILTER", "INS_ACCEL_FILTER", "INS_HNTCH_ENABLE", "INS_HNTCH_MODE",
                   "INS_HNTCH_FREQ", "INS_HNTCH_BW", "INS_HNTCH_ATT", "INS_HNTCH_REF",
                   "INS_HNTCH_HMNCS", "INS_HNTCH_OPTS", "INS_HNTC2_ENABLE", "INS_HNTC2_MODE",
                   "INS_HNTC2_FREQ", "INS_HNTC2_BW", "INS_HNTC2_REF", "INS_HNTC2_HMNCS",
                   "INS_LOG_BAT_MASK", "INS_LOG_BAT_OPT", "INS_FAST_SAMPLE", "SCHED_LOOP_RATE"],
    "位置/速度环": ["PSC_NE_POS_P", "PSC_NE_VEL_P", "PSC_NE_VEL_I", "PSC_NE_VEL_D",
               "PSC_NE_ACC_P", "PSC_D_POS_P", "PSC_D_VEL_P", "PSC_D_VEL_I", "PSC_D_VEL_D",
               "PSC_D_ACC_P", "PSC_D_ACC_I", "PSC_D_ACC_D", "PSC_ACCZ_P", "PSC_ACCZ_I",
               "PSC_VELXY_P", "PSC_JERK_XY", "PSC_JERK_Z"],
    "Loiter": ["LOIT_SPEED_MS", "LOIT_SPEED", "LOIT_ACC_MAX_M", "LOIT_ACC_MAX", "LOIT_BRK_ACC_M",
               "LOIT_BRK_ACC", "LOIT_BRK_DELAY", "LOIT_BRK_JRK_M", "LOIT_BRK_JRK", "LOIT_ANG_MAX",
               "LOIT_OPTIONS", "WPNAV_SPEED", "WPNAV_ACCEL"],
    "日志/其他": ["LOG_BITMASK", "LOG_FILE_DSRMROT", "ARMING_CHECK", "EK3_SRC1_POSXY",
              "EK3_SRC1_VELXY", "EK3_SRC1_YAW", "AHRS_EKF_TYPE", "GPS_TYPE", "SERVO_BLH_MASK",
              "SERVO_BLH_AUTO", "BATT_MONITOR", "BATT_CAPACITY", "BATT2_MONITOR"],
}

r = DFReader.DFReader_binary(str(BASE / "00000091.BIN"))
parm, last = {}, {}
esc = defaultdict(list)
imu_i = defaultdict(int)
imu_t = defaultdict(list)
bat_i = defaultdict(list)
while True:
    m = r.recv_match(blocking=False)
    if m is None:
        break
    t = m.get_type()
    if t == "PARM":
        if m.Name not in parm:
            parm[m.Name] = m.Value
        last[m.Name] = m.Value
    elif t == "ESC":
        esc[int(getattr(m, "Instance", 0))].append((m.RPM, getattr(m, "Curr", np.nan),
                                                    getattr(m, "Temp", np.nan), getattr(m, "Volt", np.nan)))
    elif t == "IMU":
        i = int(getattr(m, "I", 0))
        imu_i[i] += 1
        imu_t[i].append(m.TimeUS / 1e6)
    elif t == "BAT":
        bat_i[int(getattr(m, "Inst", getattr(m, "Instance", 0)))].append(
            (getattr(m, "Volt", np.nan), getattr(m, "Curr", np.nan), getattr(m, "CurrTot", np.nan)))

for g, keys in GROUPS.items():
    print("=" * 70)
    print(g)
    print("=" * 70)
    for k in keys:
        if k in parm:
            v0, v1 = parm[k], last[k]
            tag = f"  (飞行中改为 {v1})" if abs(v0 - v1) > 1e-9 else ""
            print(f"  {k:22s} = {v0}{tag}")
    print()

print("=" * 70)
print("ESC 遥测")
print("=" * 70)
for i in sorted(esc):
    a = np.array(esc[i], dtype=float)
    fly = a[a[:, 0] > 100]
    if fly.size == 0:
        continue
    print(f"  ESC{i}: RPM mean={np.nanmean(fly[:,0]):7.0f} min={np.nanmin(fly[:,0]):6.0f} max={np.nanmax(fly[:,0]):6.0f} "
          f"| 电流 mean={np.nanmean(fly[:,1]):6.1f}A max={np.nanmax(fly[:,1]):6.1f}A "
          f"| 温度 max={np.nanmax(fly[:,2]):5.1f}C | n={len(a)}")

print()
print("=" * 70)
print("IMU 实例与日志速率 / 电池实例")
print("=" * 70)
for i in sorted(imu_i):
    ts = np.array(imu_t[i])
    dur = ts[-1] - ts[0] if len(ts) > 1 else 1
    print(f"  IMU{i}: n={imu_i[i]}  日志速率={imu_i[i]/dur:.1f} Hz")
for i in sorted(bat_i):
    a = np.array(bat_i[i], dtype=float)
    print(f"  BAT{i}: V {np.nanmax(a[:,0]):.1f}->{np.nanmin(a[:,0]):.1f}  Imax={np.nanmax(a[:,1]):.0f}A  "
          f"CurrTot={np.nanmax(a[:,2]):.0f}mAh")
