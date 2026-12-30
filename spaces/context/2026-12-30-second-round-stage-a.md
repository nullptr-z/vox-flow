# 2026-12-30 第二轮修正阶段 A 与第一轮窄修复

## 当前结论

阶段 A 的目标已经从“能否归因”推进到“先修第一轮，再决定是否做第二轮”。真实挑战集上，候选供给、准入、评分/选择和上下文收益可以同时存在，不能用单一互斥结论概括。

当前生产链路仍是一轮候选召回、评分和全局选择，阶段 B 未启动。第一轮三项窄修复已经进入代码，但全局阈值实验和宽口径三字同音准入均被否决。

下一步入口见 [think2.md](../think2.md) 第 0 节。核心优先级是：扩充真实挑战集，继续修第一轮候选供给和评分，最后再判断阶段 B。

## 阶段 A 已落地内容

- `spaces/eval/challenge.jsonl`：12 条真实、人工复核样本，独立于 806 条发布分母。
- `spaces/eval/edit_alignment.py`：字符级 LCS 对齐，区分支持形状歧义与 unsupported-only 歧义。
- `spaces/eval/edit_metrics.py`：七阶段生命周期；unsupported 编辑单列为 `edit_capability_unsupported`。
- `spaces/eval/challenge_data.py`：挑战集校验、分组覆盖和加载。
- `spaces/eval/eval_experiments.py`：确定性双跑、候选库/生成侧/上下文 oracle、五组上下文实验、分组生命周期和同时性诊断。
- `spaces/eval/collect_challenge.py`：真实日志只生成待复核工作表；只有复核后的行才能提升为挑战集。
- `desktop/src-tauri/src/correct/eval_diagnostics.rs`：只读生命周期、oracle 和冻结候选诊断。
- `desktop/src-tauri/src/zh_lm/eval_diagnostics.rs`：eval-only 模型候选重评分和 oracle 构造。

冻结候选重评分最初对整句计算 PASSES，和生产逐块生成不一致。修复后按 `chunk_ranges` 转成块内坐标重评分，并用跨块测试固定行为。

## 挑战集第一轮窄修复

### 1. 完整词库近音短语

`弱水山千 → 弱水三千` 已由 `near_index` 召回，但长句中模型增益只有 0.609、0.772，低于 `NearPhrase` 的 2.0 门槛。

将完整词库 `NearPhrase` 的模型增益门槛降到 0.5。这里只影响完整词库条目，不开放任意逐字近音扩展。

位置：`desktop/src-tauri/src/zh_lm.rs` 的 `near_phrase_threshold`。

### 2. 三字普通词精确同音

`守亡者 → 守望者` 是 `CommonRelaxed`，模型增益 2.453，低于原来的 3.0 门槛。

将 `CommonRelaxed` 门槛降到 2.0。发布集中的普通三字词候选复测未改变输出。

位置：`desktop/src-tauri/src/zh_lm.rs` 的 `common_context_threshold`。

### 3. 三字 rare 词库纯同音准入

`无线符/无线幅 → 无限服` 不是近音问题，而是三字纯同音准入问题：严格索引从四字开始，原三字 relaxed 规则又拒绝纯同音。

新增窄准入，必须同时满足：

- 只针对 `RareRelaxed`、非普通词包；
- 只接受词库同拼音规范形，避免 `安度因/安杜因` 这类次选形同时进入候选库；
- 所有变化字声调也完全一致；
- 至少一个原字保持不变。

位置：`desktop/src-tauri/src/correct.rs` 的 `exact_tone_homophone_relaxed` 和 `relaxed_candidate_allowed`。

## 验证结果

- Rust：85 项测试通过。
- Python：26 项测试通过。
- 完整 806 条发布集：与 `spaces/eval/results.json` 逐条语义结果一致，净退化 0。
- 挑战集确定性双跑：12/12 通过。
- 冻结候选重跑：通过。

挑战集变化：

| 指标 | 修复前 | 修复后 |
|---|---:|---:|
| 金标编辑已修复 | 6/39 | 11/39 |
| 支持形状召回 | 10/27 | 12/27 |
| 残差 | 33 | 28 |
| `admission_rejected` | 2 | 0 |
| 候选库 oracle 到达 | 12/27 | 14/27 |
| 候选库 oracle 构造后未修对 | 6 | 3 |
| 生成侧 oracle 到达 | 10/27 | 12/27 |
| 生成侧 oracle 构造后未修对 | 4 | 1 |
| 第一轮输出 / 锚点上下文新增误改 | 1 | 0 |

当前基线生命周期为 `not_generated=15`、`score_rejected=1`、`auto_correct=11`、`edit_capability_unsupported=12`，另有 1 个非金标编辑。

## 剩余归因

候选库 oracle 构造后仍失败的 3 项：

- `磁 → 词`：生成侧未生成。目标“词条”在当前生成支持中不可用。
- `草 → 槽`：模型增益 7.921，通过生成阈值 7.5，但被选择阈值 12.0 拒绝。
- `妇 → 复`：生成侧未生成。目标“复联/新复联”当前没有可生成的词库/分词支持。

候选库 oracle 另有 13 个支持形状编辑未到达；生成侧 oracle 有 15 个未到达。另有 12 个 unsupported 编辑，属于补字、删字或非等长能力，不能记成第二轮可修复残差。

上下文 oracle 仍有上界收益：`baseline_recallable` 净增益 1、退化 0；`all_gold` 净增益 16、退化 0。这个上界不是可部署收益。

锚点只有 3 个、0 错误，Wilson 95% 上界 56.2%，样本不足。当前停止原因为 `oracle_scoring_or_selection`、`anchor_not_better`、`anchor_not_safer`。

## 已否决的实验

### 全局模型选择阈值 12.0 → 7.5

虽然能让 `草→槽` 通过，但发布集出现：

- `#249`：`堆精神 → 对精神` 错误自动修改；
- `#757`：`格鲁儿 → 戈鲁尔`，正确形式应为 `格鲁尔`；
- `#609`：`喀拉赞 → 卡拉赞` 从自动修正退为待确认；
- `#801`：`鲜艳包 → 显眼包` 从自动修正退为待确认。

已完全回退。

### 放开全部三字纯同音准入

引入错误别名并改变多个候选排序，挑战集候选库构造后失败数从 6 增至 7，发布集同样出现回归。已完全回退，只保留上述规范形、同声调、至少一个原字不变的窄规则。

## 下一阶段

1. 扩充 `few_error_fixed` 和 `clean_long`，改变残差全部集中在 `multi_error_long` 的状态。
2. 继续修第一轮候选生成；优先检查可下载词库和数据支持，不针对具体词硬编码。
3. 为 `草→槽` 这类生成已通过、选择失败的案例补更多真实样本，再寻找可泛化特征；不直接调全局阈值。
4. 将 12 个 unsupported 编辑单独立项，不与第二轮状态机捆绑。
5. 重新满足上下文收益、锚点安全性、样本量和延迟门禁后，才讨论阶段 B。

未提交、未推送。