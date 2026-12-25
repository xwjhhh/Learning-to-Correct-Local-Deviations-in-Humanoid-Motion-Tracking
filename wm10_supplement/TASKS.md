# 补充实验进度

## 已下载的服务器记录

最后事件为 2026-12-24 19:21:21 +08:00。这里的勾代表日志和完成状态吻合，未代表通过了统一复评。

- [ ] `TERM25_B00_s1` 750 轮出现 Oops，保留现场，核查后再决定
- [x] `TERM25_B00_s2` 已完成 148/160，保留历史结果
- [x] `TERM25_B00_s3` 已完成 148/160，保留历史结果
- [x] `RISK_MEAN_s1` 已完成 105/160，保留历史结果
- [x] `RISK_MEAN_s2` 已完成 100/160，保留历史结果
- [x] `RISK_MEAN_s3` 已完成 105/160，保留历史结果
- [x] `RISK_UNIFORM_s1` 已完成 139/160，保留历史结果
- [ ] `RISK_UNIFORM_s2` 最后记录为 running，未见完成收据，需核查
- [ ] `RISK_UNIFORM_s3` 快照中待做
- [ ] `POS2X_B00_s1` 快照中待做
- [ ] `POS2X_B00_s2` 快照中待做
- [ ] `POS2X_B00_s3` 快照中待做

## 新队列

只有结果文件和收据核验通过才会自动打勾。执行后刷新，也可运行 python -B run.py --refresh。各节可单独选用，非全量训练计划。

### core · 原 4 组主对照，旧权重优先复评

- [ ] `TERM25_B00_s1` 核查中断记录，默认阻止启动
- [ ] `TERM25_B00_s2` 只复评旧权重
- [ ] `TERM25_B00_s3` 只复评旧权重
- [ ] `RISK_MEAN_s1` 只复评旧权重
- [ ] `RISK_MEAN_s2` 只复评旧权重
- [ ] `RISK_MEAN_s3` 只复评旧权重
- [ ] `RISK_UNIFORM_s1` 只复评旧权重
- [ ] `RISK_UNIFORM_s2` 核查中断记录，默认阻止启动
- [ ] `RISK_UNIFORM_s3` 训练和统一评测
- [ ] `POS2X_B00_s1` 训练和统一评测
- [ ] `POS2X_B00_s2` 训练和统一评测
- [ ] `POS2X_B00_s3` 训练和统一评测

### zero · 原回放器，两个缺失的单组件

- [ ] `ZERO_RISK_MLP_s1` 冻结 EMA，2500 段
- [ ] `ZERO_RISK_MLP_s2` 冻结 EMA，2500 段
- [ ] `ZERO_RISK_MLP_s3` 冻结 EMA，2500 段
- [ ] `ZERO_LS02_s1` 冻结 EMA，2500 段
- [ ] `ZERO_LS02_s2` 冻结 EMA，2500 段
- [ ] `ZERO_LS02_s3` 冻结 EMA，2500 段

### robust · 四组鲁棒性配对复评

- [ ] `ROB_B00_s1_clean` 冻结 EMA，160 次
- [ ] `ROB_RISK_MLP_s1_clean` 冻结 EMA，160 次
- [ ] `ROB_LS02_s1_clean` 冻结 EMA，160 次
- [ ] `ROB_RT01_s1_clean` 冻结 EMA，160 次
- [ ] `ROB_B00_s2_clean` 冻结 EMA，160 次
- [ ] `ROB_RISK_MLP_s2_clean` 冻结 EMA，160 次
- [ ] `ROB_LS02_s2_clean` 冻结 EMA，160 次
- [ ] `ROB_RT01_s2_clean` 冻结 EMA，160 次
- [ ] `ROB_B00_s3_clean` 冻结 EMA，160 次
- [ ] `ROB_RISK_MLP_s3_clean` 冻结 EMA，160 次
- [ ] `ROB_LS02_s3_clean` 冻结 EMA，160 次
- [ ] `ROB_RT01_s3_clean` 冻结 EMA，160 次
- [ ] `ROB_B00_s1_dynamics` 冻结 EMA，160 次
- [ ] `ROB_RISK_MLP_s1_dynamics` 冻结 EMA，160 次
- [ ] `ROB_LS02_s1_dynamics` 冻结 EMA，160 次
- [ ] `ROB_RT01_s1_dynamics` 冻结 EMA，160 次
- [ ] `ROB_B00_s2_dynamics` 冻结 EMA，160 次
- [ ] `ROB_RISK_MLP_s2_dynamics` 冻结 EMA，160 次
- [ ] `ROB_LS02_s2_dynamics` 冻结 EMA，160 次
- [ ] `ROB_RT01_s2_dynamics` 冻结 EMA，160 次
- [ ] `ROB_B00_s3_dynamics` 冻结 EMA，160 次
- [ ] `ROB_RISK_MLP_s3_dynamics` 冻结 EMA，160 次
- [ ] `ROB_LS02_s3_dynamics` 冻结 EMA，160 次
- [ ] `ROB_RT01_s3_dynamics` 冻结 EMA，160 次
- [ ] `ROB_B00_s1_sensing_delay` 冻结 EMA，160 次
- [ ] `ROB_RISK_MLP_s1_sensing_delay` 冻结 EMA，160 次
- [ ] `ROB_LS02_s1_sensing_delay` 冻结 EMA，160 次
- [ ] `ROB_RT01_s1_sensing_delay` 冻结 EMA，160 次
- [ ] `ROB_B00_s2_sensing_delay` 冻结 EMA，160 次
- [ ] `ROB_RISK_MLP_s2_sensing_delay` 冻结 EMA，160 次
- [ ] `ROB_LS02_s2_sensing_delay` 冻结 EMA，160 次
- [ ] `ROB_RT01_s2_sensing_delay` 冻结 EMA，160 次
- [ ] `ROB_B00_s3_sensing_delay` 冻结 EMA，160 次
- [ ] `ROB_RISK_MLP_s3_sensing_delay` 冻结 EMA，160 次
- [ ] `ROB_LS02_s3_sensing_delay` 冻结 EMA，160 次
- [ ] `ROB_RT01_s3_sensing_delay` 冻结 EMA，160 次
- [ ] `ROB_B00_s1_all` 冻结 EMA，160 次
- [ ] `ROB_RISK_MLP_s1_all` 冻结 EMA，160 次
- [ ] `ROB_LS02_s1_all` 冻结 EMA，160 次
- [ ] `ROB_RT01_s1_all` 冻结 EMA，160 次
- [ ] `ROB_B00_s2_all` 冻结 EMA，160 次
- [ ] `ROB_RISK_MLP_s2_all` 冻结 EMA，160 次
- [ ] `ROB_LS02_s2_all` 冻结 EMA，160 次
- [ ] `ROB_RT01_s2_all` 冻结 EMA，160 次
- [ ] `ROB_B00_s3_all` 冻结 EMA，160 次
- [ ] `ROB_RISK_MLP_s3_all` 冻结 EMA，160 次
- [ ] `ROB_LS02_s3_all` 冻结 EMA，160 次
- [ ] `ROB_RT01_s3_all` 冻结 EMA，160 次
- [ ] `ROB_B00_s1_push` 冻结 EMA，160 次
- [ ] `ROB_RISK_MLP_s1_push` 冻结 EMA，160 次
- [ ] `ROB_LS02_s1_push` 冻结 EMA，160 次
- [ ] `ROB_RT01_s1_push` 冻结 EMA，160 次
- [ ] `ROB_B00_s2_push` 冻结 EMA，160 次
- [ ] `ROB_RISK_MLP_s2_push` 冻结 EMA，160 次
- [ ] `ROB_LS02_s2_push` 冻结 EMA，160 次
- [ ] `ROB_RT01_s2_push` 冻结 EMA，160 次
- [ ] `ROB_B00_s3_push` 冻结 EMA，160 次
- [ ] `ROB_RISK_MLP_s3_push` 冻结 EMA，160 次
- [ ] `ROB_LS02_s3_push` 冻结 EMA，160 次
- [ ] `ROB_RT01_s3_push` 冻结 EMA，160 次

### sm_local · BlinkMimic 仓库内 SuperMimic 复现，3500 轮

- [ ] `SM_LOCAL_s1` 训练和统一评测
- [ ] `SM_LOCAL_s2` 训练和统一评测
- [ ] `SM_LOCAL_s3` 训练和统一评测

### screen · 敏感性 s1

- [ ] `EPS010_s1` 训练和统一评测，ε/τ/η = (0.1, 0.025, 1.4)
- [ ] `EPS020_s1` 训练和统一评测，ε/τ/η = (0.2, 0.025, 1.4)
- [ ] `TAU0125_s1` 训练和统一评测，ε/τ/η = (0.15, 0.0125, 1.4)
- [ ] `TAU050_s1` 训练和统一评测，ε/τ/η = (0.15, 0.05, 1.4)
- [ ] `ETA07_s1` 训练和统一评测，ε/τ/η = (0.15, 0.025, 0.7)
- [ ] `ETA28_s1` 训练和统一评测，ε/τ/η = (0.15, 0.025, 2.8)

### confirm · 敏感性 s2、s3

- [ ] `EPS010_s2` 训练和统一评测，ε/τ/η = (0.1, 0.025, 1.4)
- [ ] `EPS020_s2` 训练和统一评测，ε/τ/η = (0.2, 0.025, 1.4)
- [ ] `TAU0125_s2` 训练和统一评测，ε/τ/η = (0.15, 0.0125, 1.4)
- [ ] `TAU050_s2` 训练和统一评测，ε/τ/η = (0.15, 0.05, 1.4)
- [ ] `ETA07_s2` 训练和统一评测，ε/τ/η = (0.15, 0.025, 0.7)
- [ ] `ETA28_s2` 训练和统一评测，ε/τ/η = (0.15, 0.025, 2.8)
- [ ] `EPS010_s3` 训练和统一评测，ε/τ/η = (0.1, 0.025, 1.4)
- [ ] `EPS020_s3` 训练和统一评测，ε/τ/η = (0.2, 0.025, 1.4)
- [ ] `TAU0125_s3` 训练和统一评测，ε/τ/η = (0.15, 0.0125, 1.4)
- [ ] `TAU050_s3` 训练和统一评测，ε/τ/η = (0.15, 0.05, 1.4)
- [ ] `ETA07_s3` 训练和统一评测，ε/τ/η = (0.15, 0.025, 0.7)
- [ ] `ETA28_s3` 训练和统一评测，ε/τ/η = (0.15, 0.025, 2.8)

### seeds · 主实验扩至 8 个种子

- [ ] `RT01_s4` 训练和统一评测
- [ ] `LS02_s4` 训练和统一评测
- [ ] `RISK_MLP_s4` 训练和统一评测
- [ ] `B00_s4` 训练和统一评测
- [ ] `B00_s5` 训练和统一评测
- [ ] `RISK_MLP_s5` 训练和统一评测
- [ ] `LS02_s5` 训练和统一评测
- [ ] `RT01_s5` 训练和统一评测
- [ ] `RT01_s6` 训练和统一评测
- [ ] `LS02_s6` 训练和统一评测
- [ ] `RISK_MLP_s6` 训练和统一评测
- [ ] `B00_s6` 训练和统一评测
- [ ] `B00_s7` 训练和统一评测
- [ ] `RISK_MLP_s7` 训练和统一评测
- [ ] `LS02_s7` 训练和统一评测
- [ ] `RT01_s7` 训练和统一评测
- [ ] `RT01_s8` 训练和统一评测
- [ ] `LS02_s8` 训练和统一评测
- [ ] `RISK_MLP_s8` 训练和统一评测
- [ ] `B00_s8` 训练和统一评测

### restore · 恢复附录消融，先找旧权重或结果

- [ ] `NOHIST_s1` 先找回权重，再复评
- [ ] `NOHIST_s2` 先找回权重，再复评
- [ ] `NOHIST_s3` 先找回权重，再复评
- [ ] `SHARED_s1` 先找回权重，再复评
- [ ] `SHARED_s2` 先找回权重，再复评
- [ ] `SHARED_s3` 先找回权重，再复评

### zero_repeat · 原回放器，复核已有两组

- [ ] `ZERO_B00_s1` 冻结 EMA，2500 段
- [ ] `ZERO_B00_s2` 冻结 EMA，2500 段
- [ ] `ZERO_B00_s3` 冻结 EMA，2500 段
- [ ] `ZERO_RT01_s1` 冻结 EMA，2500 段
- [ ] `ZERO_RT01_s2` 冻结 EMA，2500 段
- [ ] `ZERO_RT01_s3` 冻结 EMA，2500 段

### optional_actor · 可选编码消融，默认不排队

- [ ] `ENC_UNIFORM_s1` 训练和统一评测
- [ ] `ENC_UNIFORM_s2` 训练和统一评测
- [ ] `ENC_UNIFORM_s3` 训练和统一评测
- [ ] `NO_COORD_s1` 训练和统一评测
- [ ] `NO_COORD_s2` 训练和统一评测
- [ ] `NO_COORD_s3` 训练和统一评测

### optional_loss · 可选定义检查，默认不排队

- [ ] `HARD25_B00_s1` 训练和统一评测
- [ ] `HARD25_B00_s2` 训练和统一评测
- [ ] `HARD25_B00_s3` 训练和统一评测
- [ ] `MEAN_HINGE_s1` 训练和统一评测
- [ ] `MEAN_HINGE_s2` 训练和统一评测
- [ ] `MEAN_HINGE_s3` 训练和统一评测
- [ ] `UNIFORM_H_s1` 训练和统一评测
- [ ] `UNIFORM_H_s2` 训练和统一评测
- [ ] `UNIFORM_H_s3` 训练和统一评测

### HumanTracker 官方程序 · 只计 2500 段全量完成

- [ ] B00_s1  ·  whole_body
- [ ] B00_s2  ·  whole_body
- [ ] B00_s3  ·  whole_body
- [ ] RISK_MLP_s1  ·  whole_body
- [ ] RISK_MLP_s2  ·  whole_body
- [ ] RISK_MLP_s3  ·  whole_body
- [ ] LS02_s1  ·  whole_body
- [ ] LS02_s2  ·  whole_body
- [ ] LS02_s3  ·  whole_body
- [ ] RT01_s1  ·  whole_body
- [ ] RT01_s2  ·  whole_body
- [ ] RT01_s3  ·  whole_body
- [ ] sonic  ·  whole_body
- [ ] hgpt  ·  whole_body

### 外部方法

- [ ] supermimic_s1_n3500  ·  只表示外部训练或导出进程结束，尚需统一评测
- [ ] supermimic_s2_n3500  ·  只表示外部训练或导出进程结束，尚需统一评测
- [ ] supermimic_s3_n3500  ·  只表示外部训练或导出进程结束，尚需统一评测
- [ ] BFM-Zero  ·  只表示外部训练或导出进程结束，尚需统一评测
- [ ] BeyondMimic 联合 40 段训练适配
- [ ] 三个外部方法的统一回放评分
- [ ] SuperMimic 延长训练的独立验证与收敛判定

具体限制见 [external/README.md](external/README.md)。
