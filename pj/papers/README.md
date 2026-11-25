# 参考论文

复现本项目时可以按「数据、基础模型、改进设计」的顺序阅读前三篇。以下链接指向作者、会议或 arXiv 提供的原文。完整题名和 PDF 下载地址另见[论文来源清单](sources.json)。

## 数据、基础模型与改进设计

1. **RealSR / LP-KPN（2019）**。Cai 等人通过调整镜头焦距，为同一场景获取真实的低分辨率与高分辨率图像。项目使用作者发布的 RealSR V3 ×2 图像对，训练目标是从低分辨率图像重建对应的清晰图像。[ICCV 论文](https://openaccess.thecvf.com/content_ICCV_2019/html/Cai_Toward_Real-World_Single_Image_Super-Resolution_A_New_Benchmark_and_a_ICCV_2019_paper.html) · [作者仓库与数据下载](https://github.com/csjcai/RealSR#dataset)
2. **EDSR（2017）**。Lim 等人的残差网络是项目基线的来源。本项目选用 16 个残差块和 64 个特征通道，在 RealSR 上从头训练小型 ×2 模型。[Enhanced Deep Residual Networks for Single Image Super-Resolution](https://arxiv.org/abs/1707.02921)
3. **SKNet（2019）**。两种观察范围并行、再用可学习的权重组合，借鉴了 Li 等人的选择性卷积核思路。项目让两个分支的比例随图像位置变化，并设置整图共用比例的对照。[Selective Kernel Networks](https://arxiv.org/abs/1903.06586v2)

## 与设计有关的工作

- **CDC（2020）**研究平坦区域、边缘和角点等图像成分的重建差异，启发了项目对区域差别的关注。[Component Divide-and-Conquer for Real-World Image Super-Resolution](https://arxiv.org/abs/2008.01928)
- **OR-Net（2021）**研究不同区域如何融合不同频率的特征。本项目的两条卷积分支处理不同大小的邻域，具体实现见[模型设计](../docs/模型改动与创新依据详解.md)。[Learning Omni-frequency Region-adaptive Representations for Real Image Super-Resolution](https://arxiv.org/abs/2012.06131)

## 延伸阅读

- **SwinIR（2021）**用窗口 Transformer 建模图像特征，适合了解另一类图像恢复主干。[SwinIR: Image Restoration Using Swin Transformer](https://arxiv.org/abs/2108.10257)
- **Real-ESRGAN（2021）**使用合成退化构造训练数据，研究真实照片的盲超分辨率。[Real-ESRGAN: Training Real-World Blind Super-Resolution with Pure Synthetic Data](https://arxiv.org/abs/2107.10833)
- **Mimicked Alignment（2024）**讨论真实成对图像存在对齐误差时的超分辨率训练。[Enhanced Super-Resolution Training via Mimicked Alignment for Real-World Scenes](https://arxiv.org/abs/2410.05410)
