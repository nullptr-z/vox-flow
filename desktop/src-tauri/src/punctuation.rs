//! Chinese/English punctuation restoration with the CT-Transformer ONNX model.
//!
//! The model vocabulary is embedded in the ONNX metadata, so only the model
//! file is needed. Tokenization and segmented decoding follow sherpa-onnx's
//! reference implementation.

use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

use ort::session::builder::AutoDevicePolicy;
use ort::session::Session;
use ort::value::Tensor;

pub const MODEL_FILE: &str = "model.int8.onnx";
pub const MODEL_FILES: &[&str] = &[MODEL_FILE];

const SEGMENT_SIZE: usize = 20;
const MAX_LEN: usize = 200;

struct Token {
    text: String,
    leading_space: bool,
}

pub struct Engine {
    _env: ort::environment::Environment,
    session: Session,
    token2id: HashMap<String, i32>,
    unk_id: i32,
    punctuations: Vec<String>,
    dot_id: i32,
    comma_id: i32,
    question_id: i32,
    pause_id: i32,
    underline_id: i32,
}

impl Engine {
    pub fn load(dir: &Path) -> Result<Self, String> {
        let model_path = dir.join(MODEL_FILE);
        if !model_path.is_file() {
            return Err(format!(
                "找不到中文标点模型文件 {MODEL_FILE}: {}",
                model_path.display()
            ));
        }
        let threads = std::thread::available_parallelism()
            .map(|n| n.get().clamp(2, 8))
            .unwrap_or(4);
        let env = crate::onnx::env()?;
        let started = Instant::now();
        let session = Session::builder(&env)
            .map_err(|e| format!("创建 ONNX 会话失败: {e}"))?
            .with_auto_device(AutoDevicePolicy::PreferCPU)
            .map_err(|e| format!("设置 CPU 执行设备失败: {e}"))?
            .with_intra_threads(threads)
            .map_err(|e| format!("设置 ONNX 线程失败: {e}"))?
            .commit_from_file(&model_path)
            .map_err(|e| format!("加载中文标点模型失败: {e}"))?;

        let (token2id, unk_id, punctuations, dot_id, comma_id, question_id, pause_id, underline_id) = {
            let meta = session
                .metadata()
                .map_err(|e| format!("读取中文标点模型元数据失败: {e}"))?;
            let get = |key: &str| -> Result<String, String> {
                meta.custom(key)
                    .ok_or_else(|| format!("中文标点模型元数据缺少 {key}"))
            };
            let tokens: Vec<String> = get("tokens")?
                .split('|')
                .map(|token| token.to_string())
                .collect();
            let vocab_size = get("vocab_size")?
                .trim()
                .parse::<usize>()
                .map_err(|e| format!("中文标点模型 vocab_size 无效: {e}"))?;
            if tokens.len() != vocab_size {
                return Err(format!(
                    "中文标点模型词表大小不符（期望 {vocab_size}，实际 {}）",
                    tokens.len()
                ));
            }
            let punctuations: Vec<String> = get("punctuations")?
                .split('|')
                .map(|p| p.to_string())
                .collect();
            let punct_id = |symbol: &str| -> Result<i32, String> {
                punctuations
                    .iter()
                    .position(|p| p == symbol)
                    .map(|id| id as i32)
                    .ok_or_else(|| format!("中文标点模型缺少符号 {symbol}"))
            };
            let token2id: HashMap<String, i32> = tokens
                .into_iter()
                .enumerate()
                .map(|(id, token)| (token, id as i32))
                .collect();
            let unk_symbol = get("unk_symbol")?;
            let unk_id = *token2id
                .get(&unk_symbol)
                .ok_or_else(|| "中文标点模型词表缺少未知符号".to_string())?;
            let dot_id = punct_id("。")?;
            let comma_id = punct_id("，")?;
            let question_id = punct_id("？")?;
            let pause_id = punct_id("、")?;
            let underline_id = punct_id("_")?;
            (
                token2id,
                unk_id,
                punctuations,
                dot_id,
                comma_id,
                question_id,
                pause_id,
                underline_id,
            )
        };

        crate::diag::log(&format!(
            "punctuation model loaded: {:.2}s {}",
            started.elapsed().as_secs_f32(),
            dir.display()
        ));
        Ok(Self {
            _env: env,
            session,
            token2id,
            unk_id,
            punctuations,
            dot_id,
            comma_id,
            question_id,
            pause_id,
            underline_id,
        })
    }

    fn infer_punctuations(&mut self, ids: &[i32]) -> Result<Vec<i32>, String> {
        let len = ids.len();
        let input = Tensor::from_array((vec![1i64, len as i64], ids.to_vec()))
            .map_err(|e| format!("构造标点模型输入失败: {e}"))?;
        let lengths = Tensor::from_array((vec![1i64], vec![len as i32]))
            .map_err(|e| format!("构造标点长度输入失败: {e}"))?;
        let out = self
            .session
            .run(ort::inputs![
                "inputs" => input,
                "text_lengths" => lengths,
            ])
            .map_err(|e| format!("中文标点推理失败: {e}"))?;
        let (shape, logits) = out["logits"]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("读取中文标点输出失败: {e}"))?;
        let classes = shape.get(2).copied().unwrap_or(0) as usize;
        if classes != self.punctuations.len() || logits.len() < len * classes {
            return Err("中文标点输出尺寸异常".to_string());
        }
        let mut result = Vec::with_capacity(len);
        for row in logits[..len * classes].chunks_exact(classes) {
            let mut best = 0usize;
            let mut best_value = f32::NEG_INFINITY;
            for (index, &value) in row.iter().enumerate() {
                if value > best_value {
                    best_value = value;
                    best = index;
                }
            }
            result.push(best as i32);
        }
        Ok(result)
    }

    pub fn punctuate(&mut self, text: &str) -> Result<String, String> {
        if text.trim().is_empty() {
            return Ok(text.to_string());
        }
        let tokens = tokenize(text);
        if tokens.is_empty() {
            return Ok(text.to_string());
        }
        let ids: Vec<i32> = tokens
            .iter()
            .map(|token| {
                self.token2id
                    .get(&token.text.to_lowercase())
                    .copied()
                    .unwrap_or(self.unk_id)
            })
            .collect();

        let num_segments = ids.len().div_ceil(SEGMENT_SIZE);
        let mut punctuations = Vec::new();
        let mut last: Option<usize> = None;
        for index in 0..num_segments {
            let mut start = index * SEGMENT_SIZE;
            let mut end = (start + SEGMENT_SIZE).min(ids.len());
            if let Some(last_start) = last {
                start = last_start;
                end = end.max(start);
            }
            if start >= end {
                continue;
            }
            let segment = &ids[start..end];
            let mut segment_punct = self.infer_punctuations(segment)?;
            let len = segment.len();

            let mut dot_index: Option<usize> = None;
            let mut comma_index: Option<usize> = None;
            if len >= 2 {
                for i in (1..=len - 2).rev() {
                    match segment_punct[i] {
                        id if id == self.dot_id || id == self.question_id => {
                            dot_index = Some(i);
                            break;
                        }
                        id if id == self.comma_id && comma_index.is_none() => {
                            comma_index = Some(i);
                        }
                        _ => {}
                    }
                }
            }
            if dot_index.is_none() && len >= MAX_LEN {
                if let Some(comma) = comma_index {
                    dot_index = Some(comma);
                    segment_punct[comma] = self.dot_id;
                }
            }
            if let Some(dot) = dot_index {
                last = Some(start + dot + 1);
                punctuations.extend_from_slice(&segment_punct[..=dot]);
            } else {
                if last.is_none() {
                    last = Some(start);
                }
                if index == num_segments - 1 {
                    punctuations.extend_from_slice(&segment_punct);
                }
            }
        }
        if punctuations.is_empty() {
            return Ok(format!("{text}。"));
        }
        Ok(reconstruct(
            tokens,
            &punctuations,
            &self.punctuations,
            self.underline_id,
            self.comma_id,
            self.pause_id,
            self.dot_id,
            self.question_id,
        ))
    }
}

fn is_ascii_word(ch: char) -> bool {
    ch.is_ascii() && !ch.is_ascii_punctuation() && !ch.is_ascii_whitespace()
}

fn tokenize(text: &str) -> Vec<Token> {
    let mut tokens = Vec::new();
    let mut ascii_word = String::new();
    let mut pending_space = false;
    let flush = |word: &mut String, tokens: &mut Vec<Token>, leading_space: bool| {
        if word.is_empty() {
            return;
        }
        tokens.push(Token {
            text: std::mem::take(word),
            leading_space,
        });
    };
    let mut word_leading_space = false;
    for ch in text.chars() {
        if ch.is_whitespace() {
            flush(&mut ascii_word, &mut tokens, word_leading_space);
            if !tokens.is_empty() {
                pending_space = true;
            }
            continue;
        }
        if is_ascii_word(ch) {
            if ascii_word.is_empty() {
                word_leading_space = pending_space;
            }
            ascii_word.push(ch);
            pending_space = false;
            continue;
        }
        flush(&mut ascii_word, &mut tokens, word_leading_space);
        if ch.is_ascii() {
            tokens.push(Token {
                text: ch.to_string(),
                leading_space: pending_space,
            });
        } else {
            tokens.push(Token {
                text: ch.to_string(),
                leading_space: pending_space,
            });
        }
        pending_space = false;
    }
    flush(&mut ascii_word, &mut tokens, word_leading_space);
    tokens
}

fn starts_ascii(text: &str) -> bool {
    text.as_bytes().first().is_some_and(|byte| *byte < 0x80)
}

#[allow(clippy::too_many_arguments)]
fn reconstruct(
    tokens: Vec<Token>,
    punctuations: &[i32],
    punctuation_symbols: &[String],
    underline_id: i32,
    comma_id: i32,
    pause_id: i32,
    dot_id: i32,
    question_id: i32,
) -> String {
    let mut out: Vec<String> = Vec::new();
    for (index, token) in tokens.into_iter().enumerate() {
        let Some(&punctuation) = punctuations.get(index) else {
            break;
        };
        let previous = out.last().map(String::as_str).unwrap_or("");
        let previous_ascii = starts_ascii(previous);
        let previous_ascii_punctuation = previous.len() == 1
            && previous
                .as_bytes()
                .first()
                .is_some_and(|byte| byte.is_ascii_punctuation());
        let current_ascii = starts_ascii(&token.text);
        if !out.is_empty()
            && ((token.leading_space && previous_ascii_punctuation)
                || (previous_ascii && !previous_ascii_punctuation && current_ascii))
        {
            out.push(" ".to_string());
        }
        out.push(token.text);
        if punctuation != underline_id {
            if let Some(symbol) = punctuation_symbols.get(punctuation as usize) {
                out.push(symbol.clone());
            }
        }
    }
    if out.is_empty() {
        return String::new();
    }
    let last = out.last().map(String::as_str).unwrap_or("");
    let is_symbol =
        |id: i32| punctuation_symbols.get(id as usize).map(String::as_str) == Some(last);
    if is_symbol(comma_id) || is_symbol(pause_id) {
        out.pop();
        if let Some(symbol) = punctuation_symbols.get(dot_id as usize) {
            out.push(symbol.clone());
        }
    }
    let last = out.last().map(String::as_str).unwrap_or("");
    let is_symbol =
        |id: i32| punctuation_symbols.get(id as usize).map(String::as_str) == Some(last);
    if !is_symbol(dot_id) && !is_symbol(question_id) {
        if let Some(symbol) = punctuation_symbols.get(dot_id as usize) {
            out.push(symbol.clone());
        }
    }
    out.concat()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokenizes_cjk_and_ascii_words() {
        let tokens = tokenize("  你好 hello  world！ ");
        let texts: Vec<&str> = tokens.iter().map(|token| token.text.as_str()).collect();
        assert_eq!(texts, ["你", "好", "hello", "world", "！"]);
        assert!(!tokens[0].leading_space);
        assert!(tokens[2].leading_space);
        assert!(tokens[3].leading_space);
    }

    #[test]
    fn reconstructs_spacing_and_final_punctuation() {
        let symbols = ["<unk>", "_", "，", "。", "？", "、"]
            .iter()
            .map(|s| s.to_string())
            .collect::<Vec<_>>();
        let tokens = tokenize("你好hello world");
        let result = reconstruct(tokens, &[1, 2, 1, 1], &symbols, 1, 2, 5, 3, 4);
        assert_eq!(result, "你好，hello world。");
    }

    #[test]
    fn punctuates_local_model() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/punctuation-zh-en");
        if !dir.join(MODEL_FILE).is_file() {
            eprintln!("skip: punctuation model missing");
            return;
        }
        let mut engine = Engine::load(&dir).expect("load punctuation");
        let text = "今天我们来测试一下本地语音转文字管线 it should work properly 对吗";
        let result = engine.punctuate(text).expect("punctuate");
        println!("{result}");
        assert!(result.contains('，'));
        assert!(result.ends_with('？'));
    }

    #[test]
    fn punctuates_and_normalizes_paraformer_text() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/punctuation-zh-en");
        if !dir.join(MODEL_FILE).is_file() {
            eprintln!("skip: punctuation model missing");
            return;
        }
        let mut engine = Engine::load(&dir).expect("load punctuation");
        let text = "所以接下来我们讲第四装备搭配和附魔无限服练级过程中必须锻造专业十二到二十五级可以获取全套保护的装备该配方为无限服新增通过后勤管理处军需官用板条箱换清代避活局所需材料均可以在排面行直接购买三十到五十级首选同样方式制造的守望者套装设计开始可以提升后勤不声望以解锁更高等级图纸不会冲声浪的兄弟可以等我后续制造升";
        let normalized = crate::itn::normalize(text);
        let result = engine.punctuate(&normalized).expect("punctuate");
        println!("{result}");
        assert!(result.contains("第4"));
        assert!(result.contains("12到25级"));
        assert!(result.contains("30到50级"));
        assert!(result.contains('，'));
        assert!(!result.contains("<unk>"));
    }
}
