"""Quick probe: identify which BIN matches the third-flight text log."""
import sys
import time
from pathlib import Path

from pymavlink import DFReader

sys.stdout.reconfigure(encoding="utf-8")

BASE = Path(r"C:\Users\alu\Desktop\300kg飞机")


def probe(path, text=False):
    t_start = time.time()
    r = DFReader.DFReader_text(str(path)) if text else DFReader.DFReader_binary(str(path))
    first_gps = None
    last_us = 0
    n = 0
    modes = []
    while True:
        m = r.recv_match(blocking=False)
        if m is None:
            break
        n += 1
        t = m.get_type()
        if hasattr(m, "TimeUS"):
            last_us = max(last_us, m.TimeUS)
        if t == "GPS" and first_gps is None and getattr(m, "GWk", 0) > 0:
            first_gps = (m.GWk, m.GMS)
        if t == "MODE":
            modes.append((getattr(m, "TimeUS", 0) / 1e6, m.Mode, getattr(m, "ModeNum", -1)))
    print(f"--- {path.name}")
    print(f"    msgs={n}  span={last_us/1e6:.0f}s  gps={first_gps}  parse={time.time()-t_start:.1f}s")
    print(f"    modes={modes[:40]}")
    return modes


if __name__ == "__main__":
    for f in ["00000090.BIN", "00000091.BIN"]:
        probe(BASE / f)
