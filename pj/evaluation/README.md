# RealSR V3 ×2 复现指南

已有结果可以直接查看。种子 42 的试验共使用 365 对训练图片、41 对验证图片和 100 对官方测试图片。Bicubic 和基础 EDSR 已完成正式测试。原版 `spatial` 在第 2,400 步暂停，可恢复到第 2,000 步。三组微调方案有实现，尚待实测。[实测结果、逐图成绩与训练曲线](reported/README.md)

## 1. 准备 Windows 环境

将仓库克隆到 D 盘，在 PowerShell 中进入仓库的 `pj` 子目录。下列各节均以 `pj` 为工作目录。评测入口使用 `evaluation/` 存放数据和结果，使用 `evaluation/.runtime/` 存放临时文件和缓存。自动下载需要系统提供 `curl.exe`。

原实验使用 Windows 11、Python 3.13.2、PyTorch 2.11.0+cu128 和 RTX 4070 Ti SUPER。以下命令假设已安装 Python 3.13，按实测版本在 D 盘创建独立环境。[PyTorch 官方安装索引](https://pytorch.org/get-started/previous-versions/#v2110) · [项目依赖范围](../requirements.txt)

```powershell
. .\evaluation\storage.ps1
$previousStorage = Enter-EvaluationStorage
try {
    py -3.13 -m venv .\evaluation\.runtime\venv
    $python = '.\evaluation\.runtime\venv\Scripts\python.exe'
    & $python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
    & $python -m pip install numpy==2.3.3 Pillow==11.3.0 scikit-image==0.26.0 matplotlib==3.10.8
} finally {
    Exit-EvaluationStorage $previousStorage
}
```

在用于复现的 PowerShell 窗口中激活这个环境。每次打开新窗口都需执行一次。

```powershell
. .\evaluation\.runtime\venv\Scripts\Activate.ps1
```

## 2. 获取数据并计算 Bicubic 基线

下载前可用人工构造的小样本检查安装、配对和指标实现。在已激活的环境中运行以下命令，测试的临时文件也会写入 D 盘的 `evaluation/.runtime/`。

```powershell
. .\evaluation\storage.ps1
$previousStorage = Enter-EvaluationStorage
try {
    python -B -m unittest discover -s tests -v
} finally {
    Exit-EvaluationStorage $previousStorage
}
```

自动入口在 `evaluation/data/` 中分段下载约 3.96 GB 的作者归档、合并分段并解压 Canon 和 Nikon 的 ×2 图像。随后创建划分清单，计算 100 张测试图的 Bicubic 成绩。下载分段、完整归档、图像和依赖会同时占用磁盘空间。[RealSR 官方数据说明](https://github.com/csjcai/RealSR#dataset)

```powershell
.\evaluation\start_realsr.ps1
```

已取得原始 RealSR V3 数据的读者，也可直接将数据放入 `evaluation/data/RealSR_V3_x2/`。请保留 Canon/Nikon、Train/Test 以及倍率目录和原始文件名。然后执行以下命令。

```powershell
.\evaluation\run.ps1 -DataRoot .\evaluation\data\RealSR_V3_x2
```

## 3. 训练并评测基础模型与对照组

要运行完整的四组从头训练，在自动入口添加 `-TrainModels`。脚本依次处理 `base`、`spatial`、`mean`、`global`，每组 20,000 步。每 1,000 步在验证集评分，选取验证 RGB PSNR 最高的权重进行正式测试，最后生成比较表。[训练配置](../configs/default.json) · [模型与对照组定义](../docs/模型改动与创新依据详解.md)

```powershell
.\evaluation\start_realsr.ps1 -TrainModels
```

默认运行名为 `realsr_v3_x2_seed42`。相同配置和运行名会复用已完成的评分，训练从最近的验证检查点恢复。配置发生变化时，使用 `run.ps1 -DataRoot … -Config … -RunId …` 选择独立的运行名。测试统一使用 RGB、范围 0–1、额外裁边 0，先逐图算 PSNR 和 SSIM，再对全体图像等权平均。

| 本地路径（相对 `evaluation/`） | 用途 |
| --- | --- |
| `data/`、`manifests/` | 原始归档、配对图像、数据划分与文件指纹 |
| `runs/<运行名>/<方法>/` | loss 与验证曲线、配置、训练环境、`checkpoints/best.pt` 和 `last.pt` |
| `results/<运行名>/<方法>/` | 测试集逐图 CSV、指标与计时摘要 |
| `results/<运行名>/comparison/` | 完整训练流程结束后生成的多方法汇总 |
| `logs/<运行名>/` | 固定配置与各阶段运行日志 |
| `.runtime/`、`.deps/` | 本地虚拟环境、缓存和可选的本机依赖 |

复用已有检查点时，请保留原运行的清单文件字节。清单记录了生成时的数据路径，在另一台机器处理同一数据时，通过 `--data-root` 指向新的目录。训练还验证源码指纹。仓库为参与校验的源文件固定了换行方式。

## 4. 从已训练的 EDSR 进行配对微调

三组实验从同一个基础模型出发。`base` 继续训练，`global` 为整张图片选择一组分支比例，`spatial` 可以在不同位置用不同的比例。对于后两组，新增分支的末端投影从零开始，使初始输出继承基础模型。三组使用相同数据划分和新种子 43 抽出的图块，每组训练 2,000 步，每 500 步验证一次。第 0 步继承基础模型的验证分数，参与最佳权重选择。

新的克隆需要先完成第 2 节，并训练自己的 `base`。如果只打算复现微调，无须等待其他三组从头训练完成。以下命令使用第 2 节生成的默认清单，在微调入口要求的位置训练基础模型。已完成第 3 节的读者可以直接运行后面的三组命令。

```powershell
. .\evaluation\storage.ps1
$previousStorage = Enter-EvaluationStorage
try {
    python -B -m sr.train --manifest evaluation/manifests/realsr_v3_x2_seed42.json --data-root evaluation/data/RealSR_V3_x2 --config configs/default.json --variant base --device cuda --run-dir evaluation/runs/realsr_v3_x2_seed42/base
} finally {
    Exit-EvaluationStorage $previousStorage
}
```

微调会读取基础模型目录下的 `checkpoints/best.pt` 和 `validation.csv`。如从自己的机器迁移，需同时复制该模型使用的原始清单和匹配的数据。在项目环境中分别执行需要比较的三组。

```powershell
.\evaluation\refine.ps1 -Variant base
.\evaluation\refine.ps1 -Variant global
.\evaluation\refine.ps1 -Variant spatial
```

训练记录写入 `evaluation/runs/realsr_v3_x2_refine_seed43/<方法>/`。先在 41 对验证图片上比较三组的 PSNR 和 SSIM。若逐位置选择同时优于继续训练的基础模型和同参数量的整图选择，且 SSIM 持平或提高，可用另一配对种子复核。结论不明确时保留基础模型。确定方案后，再用 100 对测试图片做正式比较。以下示例评测已完成微调的 `spatial`，替换方法名可评测另外两组。

```powershell
. .\evaluation\storage.ps1
$previousStorage = Enter-EvaluationStorage
try {
    $variant = 'spatial'
    $runId = 'realsr_v3_x2_refine_seed43'
    python -B -m sr.evaluate --manifest evaluation/manifests/realsr_v3_x2_seed42.json --data-root evaluation/data/RealSR_V3_x2 --split test --device cuda --checkpoint "evaluation/runs/$runId/$variant/checkpoints/best.pt" --output "evaluation/results/$runId/$variant"
} finally {
    Exit-EvaluationStorage $previousStorage
}
```
