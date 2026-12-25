# 服务器脚本审计

审计对象是本机 `ICML/1/script` 中下载的服务器队列。原目录保留在本机，作为日志证据使用。本目录提供一套独立的补充实验入口，默认只预览，不启动训练。

## 原队列里已有的内容

| 文件 | 用途 | 处理方式 |
|---|---|---|
| `tasks.jsonl`、`supplement_tasks.jsonl` | 旧任务定义 | 保留原文件。本包重新生成任务索引 |
| `status.jsonl`、`logs/` | 运行记录 | 保留原文件。本包把可核对的历史结果写入 `snapshot/` |
| `queue_worker.py`、`start_worker.sh` | 服务器上的旧串行 worker | 不作为本包的启动入口。它依赖服务器绝对路径和旧训练目录 |
| `activate_supplemental.sh` | 等核心队列结束后追加任务 | 不再使用。下载的 `activation.log` 已记录 `unexpected EOF` |
| `worker.pid`、`activation.pid`、`worker.lock`、`__pycache__/` | 进程和临时状态 | 不需要备份或搬到新的运行目录 |

## 已修正的实验定义

- 原 `supplement_tasks.jsonl` 的 epsilon、tau、eta 任务登记为 `RISK_MEAN`。本包按主方法 `RISK_MLP` 重新定义，中心档位只作为已知基准，不重复训练。
- 原鲁棒性队列依赖一个敏感性任务产生的检查点，并只登记四种扰动。本包把四组主模型、三个种子和 clean、dynamics、sensing_delay、all、push 五种条件显式列出。
- 原队列没有官方 HumanTracker 评测入口、外部轨迹统一评分、零样本单组件评测和恢复旧消融的独立入口。本包均已提供脚本，但它们仍需要真实权重和外部资产。
- `ENC_UNIFORM` 和 `NO_COORD` 保留为可选任务，没有放入默认队列，符合当前实验范围。

## 本包已经提供的入口

- `run.py` 负责串行执行、结果校验、TASKS.md 自动打勾和 GPU1 启动前检查。只有显式加 `--execute` 才会运行。
- `protocol.py`、`core_patches.py` 定义四个损失对照、参数敏感性、鲁棒性和种子扩展。
- `endpoint.py`、`zero.py`、`robust.py` 分别处理统一端点评测、2500 段零样本回放和五种鲁棒性条件。
- `external/official.py`、`external/score_lafan.py`、`external/lafan.py` 处理官方 HumanTracker、外部轨迹评分以及 SuperMimic、BeyondMimic、BFM-Zero 的预检和入口。
- `collect.py` 只找回哈希匹配的检查点。`report.py`、`inventory.py`、`selftest.py` 负责结果汇总、任务目录和离线自检。

## 仍需从服务器或外部仓库补齐的文件

1. `snapshot/checkpoints.csv` 列出的 12 份主模型 EMA 和 6 份已完成对照权重。当前桌面论文包没有这些 `.pt` 文件。
2. 40 段 LAFAN1 G1 动作、G1 MJCF 及其引用资源。`collect.py` 只复制权重，不替代动作数据。
3. HumanTracker 的 2500 段官方测试 NPZ、测试清单、场景、HumanScore 权重，以及 SONIC 和 Humanoid-GPT 的模型文件。
4. SuperMimic 的 40 段转换 NPZ。BeyondMimic 需要相同的 40 段联合命令适配。BFM-Zero 需要可信的预训练模型、LAFAN1 数据和 40 个动作 ID 映射。
5. 如果论文要恢复附录消融，还需要 `NOHIST`、`SHARED` 的旧权重和可核对收据。本包已有 actor 恢复代码，但没有虚构这些结果。

## 不需要再下载的文件

原 `script` 下的 PID、锁文件、Python 缓存、空的 worker 日志和激活日志不参与实验复现。原队列脚本也不需要与本包同时启动，否则会有两个 worker 争用 GPU1。
