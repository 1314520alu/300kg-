"""Extract flight-3 (00000091.BIN) data into a npz cache for fast repeated analysis."""
import sys
from pathlib import Path

import numpy as np
from pymavlink import DFReader

sys.stdout.reconfigure(encoding="utf-8")
BASE = Path(r"C:\Users\alu\Desktop\300kg飞机")

SPEC = {
    "ATT": ["DesRoll", "Roll", "DesPitch", "Pitch", "DesYaw", "Yaw", "ErrRP", "ErrYaw"],
    "RATE": ["RDes", "R", "ROut", "PDes", "P", "POut", "YDes", "Y", "YOut", "ADes", "A", "AOut"],
    "RCOU": ["C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8"],
    "RCIN": ["C1", "C2", "C3", "C4"],
    "CTUN": ["ThI", "ThO", "ThH", "DAlt", "Alt", "BAlt", "DSAlt", "SAlt", "DCRt", "CRt"],
    "VIBE": ["VibeX", "VibeY", "VibeZ", "Clip0", "Clip1", "Clip2"],
    "IMU": ["I", "GyrX", "GyrY", "GyrZ", "AccX", "AccY", "AccZ"],
    "BAT": ["Volt", "Curr", "CurrTot", "Temp"],
    "PIDR": ["Tar", "Act", "Err", "P", "I", "D", "FF", "Dmod", "SRate", "Limit"],
    "PIDP": ["Tar", "Act", "Err", "P", "I", "D", "FF", "Dmod", "SRate", "Limit"],
    "PIDY": ["Tar", "Act", "Err", "P", "I", "D", "FF", "Dmod", "SRate", "Limit"],
    "PSCN": ["TPN", "PN", "TVN", "VN", "TAN", "AN"],
    "PSCE": ["TPE", "PE", "TVE", "VE", "TAE", "AE"],
    "PSCD": ["TPD", "PD", "TVD", "VD", "TAD", "AD"],
    "MOTB": ["LiftMax", "BatVolt", "ThLimit", "ThrAvMx", "ThrOut"],
    "XKF4": ["C", "SV", "SP", "SH", "SM", "SVT", "errRP", "OFN", "OFE", "FS", "TS", "SS", "GPS", "PI"],
    "MAG": ["I", "MagX", "MagY", "MagZ"],
    "ESC": ["Instance", "RPM", "Volt", "Curr", "Temp"],
    "GPS": ["Status", "NSats", "HDop", "Spd", "Alt"],
    "ANG": ["DesRoll", "Roll", "DesPitch", "Pitch", "DesYaw", "Yaw"],
}


def main():
    path = BASE / "00000091.BIN"
    r = DFReader.DFReader_binary(str(path))
    data = {k: {"t": [], **{f: [] for f in v}} for k, v in SPEC.items()}
    modes, events, msgs = [], [], []
    while True:
        m = r.recv_match(blocking=False)
        if m is None:
            break
        t = m.get_type()
        if t == "MODE":
            modes.append((m.TimeUS / 1e6, m.Mode))
            continue
        if t == "EV":
            events.append((m.TimeUS / 1e6, m.Id))
            continue
        if t in ("MSG", "ERR"):
            msgs.append((getattr(m, "TimeUS", 0) / 1e6, str(getattr(m, "Message", m))))
            continue
        if t not in SPEC:
            continue
        d = data[t]
        d["t"].append(m.TimeUS / 1e6)
        for f in SPEC[t]:
            d[f].append(getattr(m, f, np.nan))

    out = {}
    for k, d in data.items():
        for f, v in d.items():
            out[f"{k}_{f}"] = np.asarray(v, dtype=np.float64)
    out["MODE_t"] = np.asarray([x[0] for x in modes])
    out["MODE_v"] = np.asarray([x[1] for x in modes])
    out["EV_t"] = np.asarray([x[0] for x in events])
    out["EV_id"] = np.asarray([x[1] for x in events])
    np.savez_compressed(BASE / "_flight3.npz", **out)

    with open(BASE / "_flight3_msgs.txt", "w", encoding="utf-8") as f:
        for ts, s in msgs:
            f.write(f"{ts:9.2f}  {s}\n")

    for k in SPEC:
        print(f"{k:6s} n={len(data[k]['t'])}")
    print("saved _flight3.npz")


if __name__ == "__main__":
    main()
