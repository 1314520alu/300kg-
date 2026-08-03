# 300kg 无人机调参与分析

ArduPilot 飞行日志分析、振动/姿态/PID 调参脚本与方案。

## 目录说明

- `analyze_*.py` — 各类飞行数据分析脚本
- `charts_*/` — 分析图表与结论文档
- `调参方案/` — 分阶段 `.param` 调参文件与操作手册

## 原始数据

`.bin` / `.log` / `.rlog` / `.npz` 等大文件通过 **Git LFS** 管理。克隆仓库前请先安装 [Git LFS](https://git-lfs.com/)，然后执行：

```bash
git lfs install
git clone https://github.com/1314520alu/300kg-.git
```
