# UniRxnAxis 发布前脚本审计

审计对象：`/Users/yilishen/UniRxnAxis`，起点 commit `5fce760`（即通过了 2.81 小时验收跑的那棵树 `1c6b3a2` 加一条文档提交）。
产出三条提交：`504bb85`（非代码）、`8c2ad31`（代码）、`0a3f16e`（文档）。

本文件未被 git 跟踪，不会随仓库发布。

---

## 0. 一句话结论

**没有找到任何一处死分支。** 泄漏个人信息的是路径，不是凭据：全仓库没有邮箱、主机名、IP、token 或密钥。
真正值得改的三件事，有两件不是"清理"而是潜在故障：一个硬编码的 run tag，和一个把绝对路径写进交付 CSV 的产出脚本。

---

## 1. 个人信息泄漏

### 查了什么，结果是什么

| 模式 | 命中文件数 |
|---|---|
| 邮箱 / `gmail` / 姓名拼写 | **0** |
| 主机名 `crcfe*` / `*.crc.nd.edu` / `xzws*` | **0** |
| IP `10.64.3.*` | **0** |
| `ssh` 配置 / `ControlMaster` / token / 密钥 | **0** |
| 第二台机器的名字（`zillow`） | **0** |
| 另一个账号 `kguo2` | **0** |
| `/home/yshen7`、`/users/yshen7` | 34 → **21** |
| `/groups/xzhang33`（共享课题组目录） | 6 → **0** |

所以泄漏只有一类：**作者机器上的目录树**。但其中一条比其他更敏感：`/groups/xzhang33/...` 暴露的是
共享课题组的路径，也就是第三方的标识符，不只是作者自己的。这 6 处已经清零。

### 已修

1. **6 个配置文件里被注释掉的 `encoder_ckpt` / `backbone_ckpt`**（12 行）。既是死配置又是泄漏，
   所以直接删掉而不是改写。其中 `backbone_ckpt` 那 6 行就是 `/groups/xzhang33` 的全部来源。
2. **6 个 `training_snapshot/configs/*.yaml` 里生效的 `full_ckpt_path` / `init_ckpt_path`**。
   有信息量的是实验目录名和文件名，前面的绝对路径不是，所以改成 `"<your experiments dir>/..."`。
   这 6 个文件仓库里没有任何代码读取；被读的只有 `training_snapshot/resolved_config.yaml`，它本来就是干净的。
   改完 19 个 YAML 全部能解析（在论文环境里用 `yaml.safe_load` 验过）。
3. **`training_snapshot/models/playground.py`** 删除。它是一个 Jupyter cell 风格的草稿，内容是
   *condition SMILES* 统计 —— 另一个项目的东西，不属于 UniRxnAxis；它在 import 时就去读一个发布里
   没有的 pickle，末尾还有一行注释掉的 `to_csv`。没有任何文件 import 它。
4. **`analysis/readout/README.md`** 原文直接写出作者的 raw 目录绝对路径，改成写环境变量名并指向 §5.13。
5. **`experiments/rebuttal_444/` 的三个文件**硬编码了作者的 conda 解释器
   `/home/yshen7/anaconda3/envs/flower/bin/python`。这个值只被写进 metadata 或当作子进程的 argv[0]，
   **从不参与相等比较**（我查了全部 3 个使用点才改的），所以改成默认 `sys.executable`，
   另给 `UNIRXNAXIS_ALIGNMENT_PYTHON` 覆盖。这同时是个可移植性修复：原来在别人机器上必然失败。

### 已修（但这条是个产出 bug，不只是泄漏）

6. **`paper_results_polish.py` 把输入文件的绝对路径写进交付 CSV。**
   `source_file` 和 `location` 两列原来直接 `str(path)`，于是每次跑都把自己的绝对路径盖进
   `bootstrap_ci_summary_all.csv` 和 `architecture_ablation_inventory.{csv,md}`
   —— 就这三个文件，归档里没有 `bootstrap_ci_tables/` 这个子目录。

   **归档里那批泄漏至少有一部分是这么来的** —— 不是谁手滑写错，是脚本每次跑都会重新生产出来。
   现在改成仓库内的路径一律写相对路径。注意这只堵住这三个点，同类的还有 22 个没动，见 §7。

   验证（不是推断）：重跑后与验收跑逐列比，`bootstrap_ci_summary_all.csv` 553 行 × 除路径列外的
   18 列**完全相同**，16 个 CI 表的数字**全部相同**；新产出里 `grep /home/yshen7` 为空；
   而且 `--run-root` 传绝对路径和传相对路径，产出 31 个文件**逐字节一致**（以前不一致）。

### 已定：保留并注明（已落实）

**`results/paper_reference/` 里剩 133 处，20 个文件**，只有两种形式：

- `/home/yshen7/dev/FlowNERF/...` ×130 —— 原始仓库工作目录
- `/home/yshen7/anaconda3/bin/python` ×3 —— 在 `original_commands.tsv` 和 `original_run_manifest.md` 里

决定保留，理由是归档的全部价值就在于与原始跑逐字节一致（`compare_to_paper.py` 的 `d_ref` 列
本次 34 个确定性格子全是 `+0.000000`），改写后就不能再说"这是原始跑的原样输出"。
已写成 **REPRODUCIBILITY.md §5.15**，连同一个此前没说清的事实：这些路径里的大部分是
`paper_results_polish.py` **每次跑生成**的，而不是谁写进去的 —— 修完之后**新跑不再产生它们**。

写文档时还纠正了我自己的一处口误：归档里并**没有** `bootstrap_ci_tables/` 这个子目录（那 16 个
CSV 只在新跑里有），归档受影响的只有 3 个文件。

`REPRODUCIBILITY.md` 里那一处必须留着 —— 它是记录这些路径修复的偏差表条目，本身就得写出被删掉的模式。

---

## 2. 死代码

### 扫描方式

从 `reproduce/run_audits.sh` 实际调用的 28 个入口脚本出发做 import 传递闭包，得到 33 个"在路径上"的文件；
然后用 AST 扫未用 import、unreachable 语句、常量条件分支、以及全局未被引用的顶层定义。

### 结果

| 类别 | 数量 | 处理 |
|---|---|---|
| 未使用的 import | **28**（16 个文件） | 已删 |
| 定义了但从未被引用的函数 | **2** | 已删 |
| **unreachable 语句** | **0** | —— |
| **常量条件分支（`if False:` 之类）** | **0** | —— |

**"清理无用分支"这件事没有对象。** 扫描报告 0 条 unreachable、0 个常量 if。
我没有删任何分支，因为没有可删的 —— 这是个否定结论，不是遗漏。

删掉的两个函数：`decoder_gradient_residual_alignment.py` 的 `_as_np`，
`opposite_endpoint_probe_audit.py` 的 `_selected_reaction_rows`。后者除了没人调用，**自身还是冗余的**：
四个 OR 分支选的是同样两个 `endpoint_role`，看起来是改到一半放下的。

### 我自己的第一轮扫描报错了，这个得说

第一遍报了 **4** 个"未使用的函数"。我拿全树（而不是只拿路径上的 33 个文件）复查，发现其中 2 个是假阳性：
`common.py` 的 `compute_direction_target_similarity_batch` 被 `layerwise_signal_analysis.py` 调用，
`official_eval_single` 被 `audit_correctness.py` 调用 —— 两个调用方都是孤立脚本，但确实是调用方。
真正的死函数只有 2 个。语料范围选窄了就会把"只被孤立脚本用"误判成"没人用"。

### 未用 import 为什么可以放心删

28 处逐一看过：要么是多名字 `from` 导入里去掉一个名字（模块照样被导入），要么是无 import 副作用的
标准库/三方模块。唯一的单名字导入
（`mechanism_card_causal_audit.py` 导 `intermediate_state_decode._sample_proxy_row`）我专门查了被导模块的
顶层语句：只有 `sys.path` 插入和 `__main__` 守卫，没有副作用。**没有任何模块因此不再被加载。**

---

## 3. 过时 / 误导的注释

| 位置 | 原文 | 实测 |
|---|---|---|
| `run_audits.sh` 头、`README.md` | core `~2.5 h`，full `~5 h` | **core 1.6 h（20 步）、full 2.8 h（33 步）**，单张 RTX 3090 |
| `run_audits.sh` 头 core 表清单 | 漏了 Table 15 | 已补 |
| `run_audits.sh` 头 full 表清单 | 漏了 Table 24（program atypicality） | 已补 |
| 两处都没有 | 没写磁盘需求 | 已补：run root 约 8 GB |

时间估计不是小事：它偏大一倍，会让人以为跑挂了还在跑。实测值来自 `commands.tsv` 的 `duration_sec` 求和。

---

## 4. 两个潜在故障（本次审计最有价值的部分）

### 4.1 硬编码的 run tag

`tune_residual_dosage_rescue.py` 的三个默认目录全都从原始跑的 tag `20260506_062832_paper_rerun` 派生，
而这个 tag 在任何别的机器上都不存在。手工调用它会**读一次跑的特征、写进另一次跑的目录**，而且不报错。

流水线一直没踩到，是因为 `run_audits.sh` 三个参数都显式传了 —— 但这正是我在上一轮验收里撞见的那个
`exit 1`。现在 tag 从 `UNIRXNAXIS_RUN_TAG`（由 `env.sh` 导出）取；tag 没设时三个参数变成 `required`，
**缺参数是报错而不是指向错误的目录**。`visualize_offdiag_failure_batch.py` 同样的一行也一起改了（它不在路径上）。

### 4.2 磁盘满不会让流水线停下

这条是昨晚真实发生的：磁盘写满后，后续每一步都在写盘时失败、退出码一律 120，
连 `commands.tsv` 自己都 append 不进去 —— **那个唯一用来证明"跑干净了"的文件先坏掉了**。
脚本是故意设计成"失败不中断"的，所以它一路跑到底，看起来像跑完了。

`run_audits.sh` 现在开跑前检查剩余空间，core 要 6 GB、full 要 8 GB，不够就直接退出 2。
实测占用：core 5.6 GB、full 7.7 GB（其中 `prototype_shortcut` 2.6 GB、两个 endpoint dump 各 1.3 GB、
Table 2 的 cache 1.9 GB）。`UNIRXNAXIS_SKIP_DISK_CHECK=1` 可绕过。

---

## 5. 没动但你应该知道的五件事

### 5.1 84 个 readout 脚本里有 50 个跑不到

| | 数量 |
|---|---|
| `analysis/readout/*.py` | 84 |
| 在复现路径上 | 33（28 个作为步骤被调用，5 个只提供 helper） |
| **孤立（永远跑不到）** | **50** |
| 其中画图脚本 | 14 |
| 其余 | 36 |

50 个全都有 `__main__`，也就是都是能独立跑的脚本，不是库。其中 **44 个在发布文档里完全没被提到过**。

**我没删。** "跑不到"不等于"没用"：论文的附录图表可能来自其中一些，而我无法从仓库内部断定这一点。
但有件事让删除不是简单操作：**复现路径上的步骤会从这些脚本里借函数**。
比如 `adaptive_residual_dosage.py` 和 `decoder_gradient_residual_alignment.py` 这两个流水线入口，
都只为了一个 `_decode_endpoint_state_with_scores` 去 import `mechanism_card_causal_audit`——
而后者自己那套实验流水线根本不跑（`run_audits.sh` 给它传的是 `empty_optional_mechanism` 空目录）。
这种借用关系让孤立集合没法整块砍。

### 5.2 6 个发布的脚本根本 import 不起来

在论文环境里逐个 import 86 个模块：79 个成功，7 个失败，**全是既存问题，和这次改动无关**：

- 6 个需要 `preprocess_legacy`，**这个模块不在仓库里**（`fine_label_baseline_sanity`、`fine_label_hierarchy`、
  `fine_label_readout`、`schneider_reconstruction_sweep`、`uspto_tpl_baseline_sanity`、`uspto_tpl_readout`）
- 1 个需要 `plotly`，而 `environment.yml` 没列（`visualize_urf_embeddings_3d`）

7 个都是孤立脚本，所以不影响论文数字。但它们是**发布里拿不起来的代码**：
要么补依赖，要么从发布里去掉，要么在文档里说明。

### 5.3 归档里有 5 个目录没有生产者

`results/paper_reference/` 下这 5 个目录（37 个文件，约 1.1 MB）**在流水线里没有产出步骤，
在 `paper_tables.json` 里没有引用，在 `REPRODUCIBILITY.md` 里也没有提及**：

```
offdiag_failure_candidates_20260506                      2 文件
offdiag_failure_candidates_20260506_source_labeled       2 文件
offdiag_refinement_to_program_batch2_source_labeled      2 文件
uspto50k_urf_k1_adaptive_residual_dosage_raw_anchor_retune_fine     12 文件
uspto50k_urf_k1_adaptive_residual_dosage_v2_raw_anchor_retune_fine  19 文件
```

这和我上一轮修掉的 Tables 3/14 缺生产者是**同一类缺陷**，只是方向相反：那次是论文引用了却没人产出，
这次是产出了却没人引用。两种选择：补上生产者和说明，或者从发布里移除。
`compare_to_paper.py` 报 0 missing，说明 36 个已发表格子都不依赖它们。

### 5.4 13 个训练配置没有被任何地方引用

`training_snapshot/configs/` 下 14 个 YAML，只有 `urf_joint_v1.yaml`（论文模型的配置）被引用了 6 次，
另外 13 个是 sanity / overfit / smoke / diag 的历史变体，无人引用。我只清了它们的路径泄漏，没有删 ——
作为训练过程的记录它们可能是故意留的。

### 5.5 发布里有约 9000 个汉字，包括会被重新生成的输出

63 个被跟踪的文本文件含汉字：`analysis/readout/` 28 个、其他代码 24 个、
以及 **11 个 `results/` 下的产出文件** —— 比如 `unified_vs_split_summary.md`、
`prototype_replacement_summary.md`，正文段落是中文。其中 4 个是**复现路径上的步骤脚本**
（`intermediate_state_decode.py`、`prototype_shortcut.py`、`selective_ablation.py`、
`unified_vs_split_observation_window.py`），所以新跑会把中文摘要**再生产一遍**。

没改：这是你自己的分析批注，没有一处是某个数字的依据；而且改路径上的脚本会让发布的树
进一步偏离被验证的树。已记录为 **§5.16**，你要不要统一成英文由你决定。

---

## 6. 验证了什么，没验证什么

**做过的检查：**

- 133 个被跟踪的 `.py` 全部 `py_compile` 通过
- 4 个 shell 脚本 `bash -n` 通过
- 论文环境里 86 个模块 import：79 过，7 个既存失败（见 5.2）
- 19 个 YAML `yaml.safe_load` 全部通过
- 验收 gate 重跑：self-test **36/36**；对验收跑 **34 在容差内 / 0 超差 / 0 缺失 / 2 随机项**，退出 0 —— 与改动前完全一致
- 重跑 3 个被改过的步骤（`paper_results_polish`、`tune_residual_dosage_rescue`、`opposite_endpoint_probe_audit`），
  与验收跑的产出比对：**除了那条有意修改的路径列，逐字节一致**

---

## 7. 补：清理后的完整重跑（2026-12-02）

上面"没验证的"那一条已经作废，全流水线重跑过了。

跑的是 `git archive HEAD`（`0a3f16e`）的全新 checkout，`checkpoints/*.pt` 作为真实文件拷入
（见下），`RUN_TAG=20261202b_final`：

| | |
|---|---|
| 步骤 | 33 步，**退出码全部为 0** |
| 墙上时间 | 3.8 h（RTX 3090） |
| gate | 34 在容差内 / 0 超差 / 0 缺失 / 2 随机项，退出 0 |
| 与上一轮验收 gate 对比 | **除了打印 run root 和 reference root 的两行，逐字节一致** |
| `d_ref` | 33 个确定性格子全部 `+0.000000` |

所以"发布的树"和"被验证的树"现在是同一棵。

### 重跑暴露的两件事

**一、checkpoint 一直是符号链接。** 新 checkout 里三个 `.pt` 都是指向
`/home/yshen7/dev/FlowNERF/...` 的链接 —— **上一轮验收跑也是这样**。`sha256sum -c`
会跟随链接，所以 9 个校验全过，但那个 checkout 从来不是自包含的：它依赖一个发布里不存在的目录。
已解引用成真实文件（512 MB）并重新校验（9/9 OK，`find . -type l` 为空）。
这个陷阱已写进 REPRODUCIBILITY.md 的输入一节 —— 别人照着验证时会踩同一脚。

**二、`_src()` 这个修复只覆盖了三个文件。** 那三个 `paper_results_polish` 产出现在
绝对路径命中数为 0，确认有效。但一个跑完的 run root 里**还有 22 个文件照旧嵌绝对路径** ——
各个 `*_manifest.csv` 和若干 `*_summary.md`，因为写它们的是别的脚本，每个都自己拼 provenance 字符串。
这不影响仓库里被跟踪的任何文件（归档路径你已决定保留并注明），但意味着**别人跑**也会把
**自己的 home 路径**盖进那 22 个文件。它们是跑的产物、不是任何数字的输入，gate 一个都不读。

我在第 2 节里说"路径泄漏已处理"是说过头了：准确的说法是归档里那 3 个由脚本生成的泄漏点已堵住，
另外 22 个同类点没动。

### 还是没验证的

三个 checkpoint 不在这里重新训练（训练不在本发布范围内）。§5.10 里那些孤立脚本依赖的
split-model / alignment-sweep checkpoint 从来不在发布内，那些代码路径仍未执行过。
