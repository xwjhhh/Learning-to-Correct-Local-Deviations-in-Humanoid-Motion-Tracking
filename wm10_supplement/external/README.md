# 外部对照的准备程度

把外部仓库放在独立目录，按 [revisions.json](revisions.json) 核对版本。以下命令从 wm10_supplement 根目录运行，默认只打印计划。加 `--check` 核对输入，加 `--execute` 才运行，两项互斥。训练和推理共用本包的 GPU1 资源检查和锁。只处理来源可信、使用权限明确的模型与数据。官方仓库、模型和各自环境没有打入本补充包。

| 方法 | 已提供 | 距离可以填论文表格还差什么 |
|---|---|---|
| [HumanTracker](https://github.com/GalaxyGeneralRobotics/HumanTracker) | 官方 eval_parallel_tracker 启动、WM10 自定义后端、单段测试、逐条结果核验 | 在指定提交和真实资产上跑通单段，再做 2500 段全量 |
| SONIC、Humanoid-GPT | HumanTracker 内置 sonic 和 hgpt 后端启动 | 对齐版本、策略可见信息、终止和成功定义，保存真实输出 |
| [SuperMimic](https://github.com/HybridRobotics/supermimic) | 官方多动作训练入口，固定三种子选择，3500 轮与延长训练的策略快照 | 适配和核对 40 段 NPZ、导入官方策略到同一回放器、独立验证收敛条件 |
| [BeyondMimic](https://github.com/HybridRobotics/whole_body_tracking) | `beyond_entry.py` 加入 40 段边界内的自适应采样与段尾重置，保留上游 PPO 和奖励，转入 GPU1 受检启动器 | 先以转换动作在 Linux Isaac Lab 上核实 body 顺序、首尾重置、GPU 映射、显存和真实启动，再导出官方状态与关节轨迹，统一评分。目前只通过固定上游源码的编译预检与合成边界测试 |
| [BFM-Zero](https://github.com/LeCAR-Lab/BFM-Zero) | 40 段名称到官方 motion ID 的映射模板、官方推理启动器 | motion ID 和模型资产核实，并补充状态与动作导出器。目前官方 inference 只写 latent 序列，不能单靠进程退出或这些 latent 得到 WM10 统一评分。该仓库标注 CC BY-NC 4.0 |

## 零样本

```sh
export HT_REPO=/path/to/HumanTracker
python -B external/official.py RISK_MLP_s1 --smoke
python -B external/official.py LS02_s1 --check
python -B external/official.py RT01_s1
python -B external/official.py B00_s1
python -B external/official.py sonic
python -B external/official.py hgpt
```

实际使用相同测试清单、whole_body、无参考噪声和单 worker。每个主模型运行 s1、s2、s3。外部冻结策略分别跑一次。单段测试在 official_smoke 目录，不进入主表。指定版本的官方程序预先检查清单中的全部文件路径，单段测试也要先备好完整数据。需要 `storage/assets/unitree_g1_5010/`、HumanScore 的 `storage/checkpoints/reward_model/best.pt`，以及所选后端的模型。参见 [官方评测说明](https://github.com/GalaxyGeneralRobotics/HumanTracker/blob/492f128dc903d1c859d2ff535c549c149f9adda8/src/humantracker/eval/README.md)。

- [SONIC 后端](https://github.com/GalaxyGeneralRobotics/HumanTracker/blob/492f128dc903d1c859d2ff535c549c149f9adda8/src/humantracker/eval/backends/sonic.py) 默认使用 sonic_v1_1 的 encoder 与 decoder。报告实际模型版本。
- [HGPT 后端](https://github.com/GalaxyGeneralRobotics/HumanTracker/blob/492f128dc903d1c859d2ff535c549c149f9adda8/src/humantracker/eval/backends/hgpt.py) 默认选择 pns_wo_priv264.onnx。本入口未启用 privileged 选项。逐项核对策略是否读取真实骨盆误差、朝向等信息，按实际配置分栏。不要直接套用另一版本的特权标记或成绩。
- wm10_backend.py 是项目自编后端，使用官方 MJSim、原策略的参考与观测构造、50 Hz 控制、每步 4 次 5 ms 子步、按参考首帧放置并平移至原点、初速度清零、训练 PD 增益和扭矩上限。它调用官方逐帧误差、终止、运动平滑度、接触和 HumanScore 程序。通过 ht_entry.py 仅在该进程注册。该过程会校验关节与驱动顺序。官方场景、显式力矩 PD 和原版仿真器的隐式驱动存在差异，需先核对初始姿态、动作尺度、首帧和关节顺序。该后端尚未在真数据上验证。
- 每段必须有有效分数、正确类别和文件名，任何 error 都会阻止打勾。完成比例至少 1 才计成功。官方版本与原回放器的评分模块版本单独记录。引用文献结果时注明协议和来源，不以手工数字代替本次运行。

## 40 段 LAFAN1

```sh
python -B run.py --phase sm_local
python -B external/lafan.py supermimic --repo /path/to/supermimic --motions /path/to/converted --seed 1
python -B external/lafan.py whole_body_tracking --repo /path/to/whole_body_tracking --motions /path/to/converted --check
python -B external/lafan.py BFM-Zero --repo /path/to/BFM-Zero --model /path/to/model --data /path/to/lafan_29dof.pkl
```

1. SM_LOCAL 使用 [BlinkMimic](https://github.com/fuyichen0725/blinkmimic) 的 SuperMimic 复现预设，直接调用 train 模块，保留默认无 EMA。它在本项目原评测环境跑 3500 轮端点，单独标为复现。`scripts/train.sh` 会加载 main 预设，不能用它代表 SuperMimic。
2. 官方 SuperMimic 需相匹配的 mjlab_research 等依赖。输入为按 [motions.csv](motions.csv) 中 40 个动作命名的已转换 NPZ，含 50 Hz 关节与全身位姿和速度。预检包含键名、帧数、数值和关节数，仍须人工或通过转换器核对关节顺序、骨架、接触和单位。启动器传入逗号分隔列表，在内存中加入保存策略的钩子，不改仓库。每隔 1000 步、3500 步和最后一步留存策略。`--iterations` 可明确指定更长预算，取同一训练过程中的 3500 轮和后续快照，避免重复训练。比较时另外报告环境步数和实际墙钟时间，3500 轮本身不能证明计算预算一致。
3. 建议在运行前固定独立验证集、评测间隔与停止条件。例如每 1000 轮验证，连续三个区间平均回报变化绝对值均小于 0.002 且严格率变化均小于 1 个百分点，记为进入平台期。明确最大预算和未达平台期的情况。不要用 HumanTracker 测试动作或论文达标时间代替收敛判据。当前只保存快照，未自动判定收敛。
4. BeyondMimic 的单动作演示不能作为 40 段联合训练。新入口在串接动作时排除各段最后一帧，并在段尾复位到新的动作段，避免跨动作边界状态跳变。它只是适配候选，必须先在 Linux Isaac Lab 上完成一段短 smoke，再训练。该分支默认 PPO 场景和策略也与本项目不同，报告时单列算法、环境步数、可见信息和训练预算。
5. BFM-Zero 的官方脚本将预测 latent 写为 `zs_<motion id>.pkl`，没有保存本评分器需要的完整仿真状态和电机目标。因此当前入口只做模型加载和推理预检，不是可发表的统一评测。要报告分数，仍需添加并核验 rollout 导出适配。
6. 按最后一组基线筛选意见，梯度截断、InstantTrack v1.2、XMimic 为备选，本包未新增训练入口。原论文包保留 InstantTrack v1.0 以复现旧稿。没有把近似改版当成官方 v1.2，也未对各方法的发表状态作新的认定。

## 外部轨迹统一评分

score_lafan.py 提供独立的 CPU 评分入口，调用原 B00 的奖励、常规终止和 strict 几何评分。它消费外部控制器导出的轨迹。每个方法仍须把策略对接到统一的仿真场景和动作导出器，核对骨架、动力学、观测权限、训练数据与预算。通过格式校验无法证明协议完全一致，因此结果单独输出到 external_scores。

每种方法和种子一个目录，每个动作一个与 motions.csv 同名的 NPZ，四个副本都从原参考首帧开始，完整录制 T 帧。按机器人关节顺序存储下列数组。

| 键 | 格式 |
|---|---|
| fps、joint_names | 标量 50 和 29 个 G1 关节名称的字符串数组 |
| qpos | [4,T,36]，根位置、wxyz 四元数、29 关节角 |
| qvel_world | [4,T,35]，世界坐标系根线速度、根角速度和 29 关节速度。MuJoCo 自由关节局部角速度要先转到世界系 |
| motor_targets | [4,T−1,29]，每步实际的关节目标角，用 G1 默认角和动作比例换算为统一动作 |
| reset_after_start | [4,T−1]，每步是否发生重置，任何中途重置都会被拒绝 |

例如先运行 `python -B external/score_lafan.py supermimic /path/to/rollouts --seed 1 --check`。将最后一个选项改为 `--execute` 才计算分数。评测使用原模型与动作数据，常规奖励截至首次终止，严格判据逐帧检查全程。当前只验证了合成文件格式和异常拦截，未在真实基线轨迹上验证。
