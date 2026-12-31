`challenge.jsonl` 当前有 22 条人工复核样本：

- 真实 ASR 13 条：`multi_error_long` 6 条、`few_error_fixed` 3 条、
  `clean_long` 2 条、`proper_hotword_ambiguous` 2 条；
- 本地合成 9 条：`clean_long` 5 条、`multi_error_long` 4 条。

合成样本通过 `source_type: "synthetic_tts_stt"` 显式标记。默认评测只读取
`real_asr`，真实 ASR 指标的分母仍是原来的 13 条；需要查看合成诊断时使用
`--challenge-source synthetic_tts_stt`，需要合并查看时使用
`--challenge-source all`。合成结果不能代表真实录音的误改率。

当前 9 条合成样本按复核人给定的文本入库，`asr_raw == corrected`，用于正确长句
安全检查，不采用 TTS→STT 的转写作为金标。对应音频在
`clone-corpus/T001.wav`–`T009.wav`，原始意图分组保存在 `intended_group`。
它们不进入发布分母，也不计入真实记录的扩充目标。

## 录入要求

每行一个 JSON 对象，字段见 `challenge.schema.json`。最低要求：

- `id`：挑战集内唯一；
- `asr_raw`：原始 ASR；
- `expected`：`A` / `B` / `C`；
- `review_status`：必须为 `reviewed`；
- `reviewed_by` / `reviewed_at`：记录复核人和时间；
- `challenge_group`：必须为下列四组之一，且正式报告要求四组都有样本：
  - `multi_error_long`：多错误、长距离上下文互相干扰；
  - `few_error_fixed`：错误较少且第一轮已经修对；
  - `clean_long`：完全正确的长句；
  - `proper_hotword_ambiguous`：专名、热词或 B 档歧义；
- `source_type`：缺省为 `real_asr`；合成数据必须显式写
  `synthetic_tts_stt`，不能伪装成真实 ASR。
- A 档必须有唯一 `corrected` 金标；
- 可选 `gold_edits` 用于人工锁定编辑边界。每项写
  `source_start` / `source_end` / `gold_text`，建议同时写 `source_text`；
  所有编辑应用到 `asr_raw` 后必须恰好等于 `corrected`。有该字段时优先于
  LCS，字段非法或无法重建金标会整批拒绝。标点编辑和 LCS 歧义编辑分别单列，
  不计入纠错残差；
- B 档必须有 `ambiguity_note`，不参与强制金标编辑归因，但仍检查错误自动修改；
- 多编辑或重复字样本必须人工复核 LCS 对齐，不能把自动对齐直接当作语言学事实；
- `source_text`、`first_round_trace` 和 `before_after_note` 用于记录规范化、候选偏移和真实失败背景。

## 从真实日志建立复核队列

```bash
python3 spaces/eval/collect_challenge.py collect \
  --log "$HOME/Library/Application Support/com.voxflow.desktop/voxflow.log" \
  --out /tmp/voxflow_challenge_review.jsonl
```

工作表不是挑战集。脚本只提取真实 `before / after`，把日志中的 `after`
保存为 `first_round_output`，同时把 `review_status` 设为 `pending`，
`corrected` 留空。复核时填写 A/B/C、`corrected`、`challenge_group`、
复核人和时间；B 档另填歧义说明。

人工复核完成后，只提升已复核行：

```bash
python3 spaces/eval/collect_challenge.py promote \
  --review /tmp/voxflow_challenge_review.jsonl \
  --out spaces/eval/challenge.jsonl
```

存在未复核行不会阻止其他已复核行进入挑战集；但任一已复核行缺字段、
有重复 id 或 B 档缺歧义说明，整批都不会写入。完全正确长句没有纠错日志，
需要从真实 ASR 记录单独补入，不能拿自动输出充当正确金标。

## 运行

```bash
# 复用发布评测的真实候选范围；路径按实际仓库位置调整
COMMON="--config --hotwords --glossary spaces/eval/wow_extra.tsv"

# 只做独立双跑硬门禁
python3 spaces/eval/run_eval.py --challenge --determinism-check $COMMON

# 候选库 / 生成侧 oracle
python3 spaces/eval/run_eval.py --challenge --oracle $COMMON

# 上下文 oracle + 五组上下文污染实验
python3 spaces/eval/run_eval.py --challenge --context-experiment $COMMON

# 三个阶段一起跑；默认写入 stage_a_results.json
python3 spaces/eval/run_eval.py --challenge \
  --determinism-check --oracle --context-experiment $COMMON

# 单独跑合成样本；默认不会覆盖真实 ASR 的 stage_a_results.json
python3 spaces/eval/run_eval.py --challenge --challenge-source synthetic_tts_stt \
  --determinism-check --oracle --context-experiment $COMMON

# 合并诊断；同样需要显式指定，输出独立文件
python3 spaces/eval/run_eval.py --challenge --challenge-source all \
  --determinism-check --oracle --context-experiment $COMMON
```

`--challenge` 不带路径时读取本目录的 `challenge.jsonl`。挑战集普通评测结果写入 `challenge_results.json`，阶段 A 报告写入 `stage_a_results.json`，都不会覆盖发布用 `results.json`。`--challenge` 不能配合 `--gate`，挑战集成绩也不进入现有 806 条发布分母。

Oracle 的口径固定如下，不能按样本调参：

- 候选库 oracle 只绕过生成与窗口 Top-K，金标候选仍经过硬准入、评分和全局选择；模型候选只构造单字精确同音；
- 生成侧 oracle 额外执行生成侧规则：模型候选使用 `model_candidate_plan` 的支持度/边际门槛，词库候选使用生产 Top-K；
- 上下文 oracle 冻结基线候选，只改变等长评分上下文；`baseline_recallable` 只清理基线已召回位置，`all_gold` 是包含编辑能力缺口的上界。

上下文五组的延迟分两项：`anchor_triggered` 是冻结候选重评分成本，`anchor_replay` 在锚点上下文上正常重新生成候选，才接近第二轮真实成本。

阶段 A 只输出诊断和停止条件，不自动开启第二轮。只有真实挑战集、确定性门禁、oracle 和锚点安全性都通过后，才进入计划中的固定锚点最小原型。