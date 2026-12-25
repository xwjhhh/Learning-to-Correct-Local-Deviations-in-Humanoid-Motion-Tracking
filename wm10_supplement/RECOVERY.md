# 从服务器找回哪些文件

服务器项目根目录使用环境变量 `SERVER_ROOT` 表示，下面使用相对根目录的路径。目标盘位置由 `WM10_WEIGHTS` 指定，默认 `wm10_supplement/inputs`。此次桌面目录未找到训练权重或动作 NPZ。文件路径按已有脚本和收据还原，尚未在线确认文件是否还在。

## 1　先拿小文件

- `icml35_followup_v1/runs/TERM25_B00_s1/` 和 `icml35_followup_v1/runs/RISK_UNIFORM_s2/` 的 `trained.json`、`endpoint*.json`、`train/args.json`、`train/train_log.csv` 以及最后日志。缺少结果时查是否有后续同名成功运行。s1 的 Oops 是队列记录，无法据此断言实验导致了系统崩溃。
- `icml35_ac_v1/NOHIST_s{1,2,3}/` 与 `icml35_ac_v1/SHARED_s3/` 的同名收据、`endpoint.csv`。旧协议注明 SHARED 的前两个种子复用 PS01，另查 `icml35_ram_v2/PS01/` 的运行目录、指标和种子映射。若只找回表格，请先核对评测口径，保留在单独的历史记录中。
- 若仍可取得，留存 `icml35_followup_v1/queue_followup.py`、对应评测器、各变体改动过的 `train.py` 和 `mdp.py`，便于审计旧实验。新入口不依赖旧队列。

## 2　找回已有的六个对照权重

优先 `icml35_followup_v1/robustness_checkpoints/TERM25_B00_s2.pt` 和 `TERM25_B00_s3.pt`。其余为三个 RISK_MEAN 和一个 RISK_UNIFORM。若归档不存在，再查 `icml35_followup_v1/runs/<ID>/train/last.pt`。完整的 last.pt 较大，只需保留一份哈希相符的文件。

## 3　找回四组主模型的最终 EMA

每组只需要 s1、s2、s3 的 `icml35_ac_v1/<组名>_s<种子>/train/ckpt_003500.pt`。先拿 RISK_MLP 和 LS02 六份补单组件零样本，再拿 B00 与 RT01 六份。用这些文件即可做四组冻结权重复评。无需先搬全部中间检查点、优化器、缓存和视频。

[checkpoints.csv](snapshot/checkpoints.csv) 列出以上 18 份文件各自的服务器路径、目标相对路径和 SHA-256。旧主实验的哈希来自 trained.json，旧对照取自日志。两个缺少成功记录的任务及附录消融没有已核验的预期哈希，未列入自动复制。

```sh
python -B collect.py --source /path/to/wm10 --id TERM25_B00_s2
python -B collect.py --source /path/to/wm10 --set followup
python -B collect.py --source /path/to/wm10 --set main
```

以上命令在能读到源目录的机器上本地核验。加 `--copy` 才复制到该机器的 WM10_WEIGHTS，不会跨网络下载到 Windows。可在服务器核验后逐个传输，避免再次拖动整个项目。不同哈希或现有目标文件不会被覆盖。

## 4　复用中断任务或附录权重

只处理本人信任的检查点。先核对配置、训练种子、3500 轮、架构、奖励和源代码，再使用已有可信收据的哈希。示例只检查输入。

```sh
python -B run.py --id RISK_UNIFORM_s2 --checkpoint /path/to/last.pt --sha256 HASH_FROM_RECEIPT --check
python -B run.py --id NOHIST_s1 --checkpoint /path/to/ckpt_003500.pt --sha256 HASH_FROM_RECEIPT --check
python -B run.py --id TERM25_B00_s1 --retrain
```

也可把附录权重放入 `inputs/restore/NOHIST_s1.pt`，配套 `NOHIST_s1.sha256` 第一列存可信摘要。一个完整检查点若只有权重、缺训练参数或来自不同策略实现，不能直接套用。确认旧运行没有可复用结果时，`--retrain` 仅对单条恢复任务有效，仍要显式 `--execute` 才训练。750 轮的临时文件不能充当 3500 轮结果。

## 5　数据和环境

- `WM10_DATA/g1_description/g1_29dof.xml` 和它引用的资源，保留原目录结构。用论文清单的 XML 哈希校验。
- `WM10_DATA/lafan1_g1/` 下 40 段 G1 动作。脚本核对文件名和数量。旧记录未提供每段原始 LAFAN1 文件的哈希，使用同一份转换数据更可靠。
- 零样本另需 `WM10_DATA/humantracker_sources/official_test.json` 和 `test/` 下 2500 段分组 NPZ。原回放器按论文索引核对每段哈希。官方程序另需场景、HumanScore 和相应模型。
- 两个包并排保留。原环境记录为 Python 3.12、PyTorch 2.9.0、MuJoCo 3.11.0、Warp 1.16.0、mjlab 1.6.0。外部仓库使用各自的环境。
