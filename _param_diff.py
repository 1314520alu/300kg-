"""Compare parameters between flight 2 (00000090) and flight 3 (00000091),
and list in-flight parameter changes during flight 3."""
import sys
from pathlib import Path

from pymavlink import DFReader

sys.stdout.reconfigure(encoding="utf-8")
BASE = Path(r"C:\Users\alu\Desktop\300kg飞机")


def load_params(path):
    r = DFReader.DFReader_binary(str(path))
    first, last, changes = {}, {}, []
    msgs = {}
    while True:
        m = r.recv_match(blocking=False)
        if m is None:
            break
        t = m.get_type()
        msgs[t] = msgs.get(t, 0) + 1
        if t != "PARM":
            continue
        name, val = m.Name, m.Value
        ts = getattr(m, "TimeUS", 0) / 1e6
        if name not in first:
            first[name] = val
        elif last.get(name, first[name]) != val:
            changes.append((ts, name, last.get(name, first[name]), val))
        last[name] = val
    return first, last, changes, msgs


f2, l2, c2, _ = load_params(BASE / "00000090.BIN")
f3, l3, c3, msgs3 = load_params(BASE / "00000091.BIN")

print("=" * 78)
print("参数差异：第二次飞行(00000090, 结束值) -> 第三次飞行(00000091, 起始值)")
print("=" * 78)
keys = sorted(set(l2) | set(f3))
n = 0
for k in keys:
    a, b = l2.get(k), f3.get(k)
    if a is None or b is None or abs(a - b) > 1e-9:
        print(f"  {k:24s} {str(a):>14s} -> {str(b):>14s}")
        n += 1
print(f"  共 {n} 项")

print()
print("=" * 78)
print("第三次飞行中途参数改动")
print("=" * 78)
for ts, name, a, b in c3:
    print(f"  t={ts:7.1f}s  {name:24s} {a} -> {b}")
if not c3:
    print("  无")

print()
print("=" * 78)
print("第三次飞行消息类型统计 (前40)")
print("=" * 78)
for k, v in sorted(msgs3.items(), key=lambda x: -x[1])[:40]:
    print(f"  {k:10s} {v}")
