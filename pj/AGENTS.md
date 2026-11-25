# 开发与复现约定

- 项目入口与实验状态见 [README](README.md)，数据划分与评分口径见 [评测说明](evaluation/README.md)。
- 使用同一份 RealSR V3 ×2 清单比较各模型。选权重使用验证集，测试集用于报告结果。
- Windows 上运行训练、测试或绘图时，先启用 `evaluation/storage.ps1` 中的存储设置，或使用已经启用它的评测脚本。实验产物统一放在 D 盘项目的 `evaluation/` 下。
- `sr/*.py` 的原始字节参与源码指纹校验。修改训练实现后应使用新的运行目录，旧权重的来源和配置要可追溯。
- 发布实验结果时，将可核对的逐图成绩、训练曲线和运行条件一起放入 `evaluation/reported/`。代码检查覆盖的行为见 [tests/test_contracts.py](tests/test_contracts.py)。
