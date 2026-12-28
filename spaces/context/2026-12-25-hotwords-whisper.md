# 2026-12-25 热词策略与 Whisper 模型选择

## 2026-12-25 热词策略修正 + 3 字近音纠错（拍卖行 → 排面行）

### 问题一：开启热词后断句/标点崩坏

- 根因（日志确认）：`hotwords::resolve` 把词库前 60 字拼进 Whisper `initial_prompt`，实际内容是「魔兽世界、魔兽、正式服、怀旧服、经典旧世……」（全是资料片名），同时 `stt.rs` 开启 `carry_initial_prompt`。Whisper 的 prompt 是续写/风格提示而非热词列表，列表风格 + 每 30s 窗口覆盖前文条件，导致输出变成列表、标点/断句劣化。
- 修改：
  - **热词包只做转写后纠错**，不再注入 `initial_prompt`；
  - 仅**自定义热词**进入 prompt，预算 32 字，改为自然句式「以下是普通话语音，可能会提到 A、B 等词语。」，仍不写指令；
  - 移除 `carry_initial_prompt`，长音频恢复 whisper.cpp 默认的前文条件；短音频只影响首窗口；
  - 同步 README、index.html、settings.rs 文案和 hotwords 单测（`pack_lexicon_feeds_glossary_but_not_prompt`）。
- 这部分已提交（`7776380 热词策略优化`，随后 `4303726 Release v0.1.17`）。

### 问题二：3 字近音误听（拍卖行 → 排面行）

- 原因：`卖 mai4` 被听成 `面 mian4`，现有匹配要求去调拼音完全一致，且 `MIN_GLOSSARY_CHARS = 4` 排除了 3 字词。
- 新增通用近音规则（不硬编码词条）：
  - 词库中 **jieba 收录且词频 ≥ 10 的常见 3 字词**自动进入 relaxed 索引（如「拍卖行」freq 72）；
  - 匹配条件：len 相同，仅 1 个音节无声调拼音不同，该音节要求**声母相同 + 声调相同 + 拼音编辑距离 ≤ 2**（`mai` vs `mian` 满足），其余音节拼音相同，且**至少 1 个字完全相同**；
  - relaxed 匹配跳过本身已是 jieba 词典词的片段；包词条**不启用纯同音 3 字匹配**（防止「实验时 / 使用时 → 实验室」），只启用近音错；
  - **自定义热词**：3 字及以上支持近音匹配，3 字额外允许 1 个同音错字（如「乌妖王 → 巫妖王」），2 字仍不处理；
  - 4 字以上包词条维持原严格规则（同拼音、最多 2 字不同）。
- 代码：`correct.rs` 增加 `Glossary::new_mixed(pack_terms, custom_terms)`、`near_syllable` / `relaxed_match`、`is_common_three_char_term`（jieba `has_word` + `suggest_freq >= 10`）；`hotwords::build_set` 改用 `new_mixed`。
- 测试：`correct::tests` 9 项、`hotwords::tests` 7 项通过，覆盖 排面行→拍卖行、乌妖王→巫妖王、实验时/使用时不被误改、已知词不改写；另用 jieba 词典 + 仓库中文语料做过碰撞估算，词频 ≥10 门槛下样本误报为 0。
- 局限：只处理单音节近音（同声母同声调、编辑距离 ≤2）；多音节错、声母/声调不同、生僻 3 字专名（德鲁伊/巫妖王等不在 jieba 常见词）在词库模式下不自动纠正，需自定义热词；2 字不处理；拼音使用 pinyin crate 主读音（多音字如「行」在词条与窗口间取值一致时才匹配）。
- 状态：本次 3 字近音改动在工作区未提交（`correct.rs`、`hotwords.rs`，连同本地其他 UI/版本未提交改动）。
## 2026-12-25 Whisper 模型多选（Medium / Large v3 Turbo）

- 可选模型（`models.rs::WHISPER_MODELS`，均来自 `ggerganov/whisper.cpp`，SHA256/大小取自 HF API）：
  - `medium`：`ggml-medium-q5_0.bin` 539,212,467 字节（默认，保持原有行为）
  - `large-v3-turbo`：`ggml-large-v3-turbo-q5_0.bin` 574,041,195 字节，sha256 `394221709cd5ad1f40c46e6031ca61bce88931e6e088c188294c6d5a55ffa7e2`（可选，用户确认只加这一档，不加完整 Large v3）
- 推理层零改动：`stt.rs` 只接收模型路径，whisper-rs/whisper.cpp 对三个 ggml 通用；`state.rs` 模型缓存按路径失效（切换后首次转写自动重载）
- 改动：`settings.rs` 新增 `whisper_model`（默认 `medium`，未知值归一化为 medium）+ `settings::whisper_model(app)`；`models.rs` 列表项 id 改为 `whisper:<key>`（`download()` 仍兼容旧 `"whisper"` = medium），`find_whisper` 按所选模型查找，未安装时回退到其他已安装的 Whisper 模型（旧用户只装 medium 不受影响）；`ModelFileInfo` 增加 `active` 字段
- UI：设置 → 模型与语音 → 模型文件，两个 Whisper 模型并列（Medium 必选默认 / Large v3 Turbo 可选）；已安装非当前项显示「使用」按钮，点击写入 `whisper_model` 并刷新；当前项显示「使用中」；`required` 跟随当前所选模型（缺当前模型时设置齿轮红点 + 自动勾选）
- 验证：`cargo check --tests` 通过、`node --check` 通过；未做真机下载/切换实测（大模型实际速度待测，尤其 Windows 纯 CPU）
