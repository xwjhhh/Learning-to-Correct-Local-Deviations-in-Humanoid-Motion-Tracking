# WM10 论文补充实验

**先找回 TERM25_B00 的第 2、3 个种子，在统一评测环境复评。** 第 1 个种子曾在 750 轮中断。先核查是否另有成功记录，缺少完整检查点时再决定是否重训。此次整理没有连接服务器、开启训练或修改原稿。

| 从这里开始 | 用途 |
|---|---|
| [进度清单](TASKS.md) | 对照历史勾选和新实验进度，区分待核查、待评测、待训练 |
| [文件找回清单](RECOVERY.md) · [逐文件路径与哈希](snapshot/checkpoints.csv) | 原服务器路径、优先级、校验与导入方法 |
| [实验定义](PROTOCOL.md) | 四组对照、额外对照、敏感性、鲁棒性、零样本和统计口径 |
| [服务器旧脚本审计](SCRIPT_AUDIT.md) | 下载的 `script` 中哪些是运行记录，原队列有哪些错误和新脚本补了什么 |
| [Colab L4 指南](COLAB.md) | GitHub 克隆、Drive 资产布局和第一个单任务 |
| [自检结果](VALIDATION.md) | 本地通过的测试和仍未做的真实 GPU 验证 |
| [历史结果](snapshot/history.csv) · [配对统计](tables/paired.csv) | 历史队列独立保留。统计表只用论文收据和统一复评结果 |
| [外部方法](external/README.md) | 官方程序、自有策略适配、待补的 40 段基线 |
| [可编辑顺序](queue.txt) · [任务目录](tables/catalog.csv) | queue.txt 每行一个任务 ID。tasks.jsonl 是由 protocol.py 导出的只读索引 |

## 下载的内容还缺什么

`script` 中的 12 条任务有 6 份可核对的完成日志、2 条中断或状态不明、4 条待做。另有 13 条暂存任务，在此次下载的状态记录里没有启动事件。快照截止 2026-12-24 19:21:21（UTC+8），不能据此判断服务器此刻是否在运行。

| 对照 | s1 | s2 | s3 | 下一步 |
|---|---:|---:|---:|---|
| TERM25_B00 | 750 轮后需核查 | 148/160 | 148/160 | 优先复评 s2、s3，补齐 s1 |
| RISK_MEAN | 105/160 | 100/160 | 105/160 | 三份先复用权重。逐点超限后取平均另见 MEAN_HINGE |
| RISK_UNIFORM | 139/160 | 末条为 running | 待做 | 查 s2 的最终记录，再补 s3 |
| POS2X_B00 | 待做 | 待做 | 待做 | 三个种子都需要 |

旧脚本依赖服务器上的独立运行目录、训练和评测程序，只复制 `script` 无法独立复现。旧激活脚本还会按保存的 PID 停进程，去重检查的 ID 与暂存清单不一致。保留整个原文件夹作记录，不要把它和本包同时启动。

## 建议执行顺序

1. 在服务器状态稳定后，先做一个 `TERM25_B00_s2` 统一复评，核查严格通过率及常规失败数。再跑 `queue.txt` 里剩余五个已知权重的复评。中断任务保留原现场。
2. 优先补两个单组件的零样本回放，再复评四组在 clean 和各扰动下的表现。官方程序从单段检查开始。论文回放和官方结果分表。
3. 补齐核心对照，尤其是终止条件的第三个有效种子。用同种子比较 RISK_MLP。若训练终止已追平峰值惩罚，论文应讨论严格通过率以外的收益和代价。
4. 先做 6 个非中心敏感性配置，再按预先固定的计划补 s2、s3。四组扩到 8 个种子需另训 20 次。先找 NOHIST、SHARED 旧收据。
5. 需要外部对比时，优先解决同一 40 段和统一评分。编码的两项新消融按之前要求不加入示例队列。目录列出了备选实验，无需全部运行。

## 本地查看与自检

把 `wm10_supplement` 和 `wm10_paper_only` 并排放置。两个 ZIP 都要解压。工作目录为 `wm10_supplement`。预览和表格生成只需 Python 3.11 或 3.12，Windows 中文控制台可加 `-X utf8`。

```sh
python -B run.py
python -B run.py --queue queue.txt
python -B run.py --phase zero
python -B run.py --id TERM25_B00_s2 --check
python -B collect.py
python -B selftest.py
python -B selftest.py --cpu
python -B report.py
python -B run.py --refresh
```

`--check` 验证选定任务的文件，缺失时停止。`--cpu` 需要 PyTorch。`report.py` 重建 tables 下的结果表，缺失结果不会填成 0。`inventory.py` 重新导出索引和勾选清单，保留手改的 queue.txt。

## Linux 运行入口

采用论文包中的 Python 环境与依赖，参见兄弟目录 `wm10_paper_only/environment`。本包没有自动安装程序。可分别设置 WM10_PAPER、WM10_DATA、WM10_WEIGHTS、WM10_OUT，默认指向相邻论文包、论文包 data、本目录 inputs 和本目录 runs。所有路径均可使用绝对路径。下列命令只预览或检查文件。

```sh
python -B run.py --id TERM25_B00_s2 --check
python -B run.py --id ZERO_RISK_MLP_s1
python -B run.py --id ROB_RT01_s1_clean
python -B run.py --phase screen
python -B run.py --phase seeds
python -B run.py --queue queue.txt
```

正式执行时将 `--check` 去掉，在选定的一条命令末尾加 `--execute`。不要把 `--phase core` 当成无条件启动命令，该组包括两条待核查记录。启动时读取一次 queue.txt，按顺序运行，遇到错误停止。更新队列后下次启动生效。每个任务结束或报错时刷新 TASKS.md。已完成且结果哈希一致的任务跳过。存在未完成目录时拒绝覆写，可用新的 WM10_OUT 进行独立复查。保留旧结果时注意同一轮汇总只读一个 WM10_OUT。

默认通过 nvidia-smi 检查物理 GPU 1。Colab 单卡可以显式设置 `WM10_GPU_INDEX=0`。脚本读取所选 GPU 的 UUID，只把这个 UUID 传给子进程，进程中的 `cuda:0` 指这张可见卡。若已有 CUDA_VISIBLE_DEVICES 与它冲突则退出。单用户文件锁只协调本包。所选 GPU 有计算进程、空闲显存不足 18000 MiB、利用率高于 10%、温度达到 75°C、可用主存低于 16 GiB 或输出盘空闲低于 10 GiB 时拒绝启动新阶段。阈值是本次保守设置。启动前检查和限线程无法排除内核 Oops、驱动错误、运行中资源增长或他人随后启动的任务。不会停止其他进程或重启服务器。

## 本次验证范围

完成源码编译、任务和输入索引核对、旧收据复算、CPU 合成测试及预览。BeyondMimic 的分段采样入口对固定上游源码做过本地编译预检和合成边界测试。尚未在目标 Linux、GPU、真实权重或外部环境端到端验证。首轮建议只选一个任务。官方程序与外部方法需要各自独立的依赖和资产。没有下载动作集或模型权重，也没有填入未实测的外部成绩。
