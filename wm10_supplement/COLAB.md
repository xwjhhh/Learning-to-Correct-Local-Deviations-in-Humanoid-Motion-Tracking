# Colab L4 使用

## 仓库与文件边界

补充脚本位于 [公开 GitHub 仓库](https://github.com/xwjhhh/Learning-to-Correct-Local-Deviations-in-Humanoid-Motion-Tracking/tree/main/wm10_supplement)。这个仓库不包含论文 TeX、训练权重或动作数据。colab_setup.ipynb 会从 Google Drive 读取论文运行包和实验资产。

## 先准备 Drive 文件

在 Colab 的 Google Drive 中建立 MyDrive/wm10_assets/。

- 放入 wm10_paper_only.zip。它解压后应包含 wm10_paper_only/runtimes/B00/pyproject.toml 和论文评测脚本。
- data/ 中放置 g1_description/g1_29dof.xml 及其 URDF 或 mesh 资源，并放入 lafan1_g1/ 中 40 段论文动作。路径由 WM10_DATA 指向 data/。
- 若要复评旧权重，在 inputs/main/ 和 inputs/followup/ 中按 [检查点表](snapshot/checkpoints.csv) 的相对路径放入哈希匹配文件。训练 TERM25_B00_s1 不要求这些旧权重。

目前桌面下载包没有这些动作数据和模型权重。因此只 clone GitHub 还不能开始 GPU 训练。

## 首个运行

1. 打开 colab_setup.ipynb，在运行时类型选择 GPU，并确认设备显示 L4。
2. 依次运行 Notebook 中的仓库拉取、Drive 挂载和依赖安装单元格。
3. 运行 TERM25_B00_s1 输入检查。它对应最重要的 25 cm 局部终止对照第三个种子。历史 s1 在 750 轮中断，本入口使用新的输出目录完整重训。
4. 输入检查成功后，单独运行该训练单元格。入口只把可见设备映射到 Colab 的物理 GPU 0，并在执行前检查空闲显存、利用率、温度、RAM 和磁盘。
5. 任务结束后将 runs/TERM25_B00_s1 复制回 Drive。Notebook 提供了同步单元格。运行结果只有验证收据与输出文件都通过哈希检查才会打勾。

不要将整个 queue 文件一次传给执行入口。Colab 免费/付费运行时会回收实例，先完成一个种子并保存结果。

## 依赖

Notebook 使用论文包 runtimes/B00 中的锁文件，通过 uv sync --frozen 创建独立环境。当前 Colab 的 Python 和 NVIDIA 驱动必须支持锁文件中的 Linux x86_64、Torch 2.9.0 CUDA 12.8、Warp 1.16.0 与 mjlab 依赖。若依赖安装失败，先保留错误日志，不要跳过版本锁继续训练。
