//! Shared ONNX Runtime environment (only one is allowed per process).

use std::sync::OnceLock;

use ort::environment::Environment;

pub fn env() -> Result<Environment, String> {
    static ENV: OnceLock<Result<Environment, String>> = OnceLock::new();
    ENV.get_or_init(|| {
        ort::init()
            .with_name("vox-flow")
            .build()
            .map_err(|e| format!("初始化 ONNX Runtime 失败: {e}"))
    })
    .clone()
}
