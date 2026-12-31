//! 手机麦克风：内置局域网 HTTPS 服务。
//!
//! 手机浏览器打开页面后录音（原始 PCM），在停顿处分句 POST 到本服务，
//! 由当前 Whisper 模型转写并把文字回显给手机。手机只负责采集与显示，
//! 所有语音处理都在电脑端完成。可选开启电脑实时监听（`/api/monitor/*`）
//! 把手机 PCM 直接播放到电脑输出设备，用于确认声音已传到电脑。

use std::net::{IpAddr, Ipv4Addr, SocketAddr, TcpListener, UdpSocket};
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use axum::body::Bytes;
use axum::extract::{DefaultBodyLimit, Query, State};
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use rcgen::{
    BasicConstraints, CertificateParams, DnType, ExtendedKeyUsagePurpose, IsCa, KeyPair,
    KeyUsagePurpose,
};
use serde::{Deserialize, Serialize};
use tauri::{AppHandle, Emitter, Manager};

use crate::state::{transcribe_cached, AppState};

pub const HTTPS_PORT: u16 = 8765;
pub const HTTP_PORT: u16 = 8766;

const INDEX_HTML: &str = include_str!("../../ui/mobile.html");
const CA_PAGE: &str = r#"<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Vox Flow 手机麦克风</title>
<style>body{font-family:-apple-system,system-ui,sans-serif;background:#111318;color:#e8eaf0;padding:24px;line-height:1.7}
a.btn{display:block;text-align:center;background:#4f8cff;color:#fff;text-decoration:none;padding:14px;border-radius:12px;margin:16px 0;font-weight:600}
p{color:#a8adba;font-size:14px}code{background:#1e2129;padding:2px 6px;border-radius:5px}</style></head>
<body><h2>安装根证书</h2>
<p>手机首次使用 Vox Flow 手机麦克风前，需要安装并信任下面的根证书，浏览器才允许通过局域网 HTTPS 使用麦克风。</p>
<a class="btn" href="/ca.crt">下载证书 (vox-flow-ca.crt)</a>
<p>下载后在系统的「设置 → 安全 → 更多安全设置 → 加密和凭据 → 从存储设备安装」里选择该证书（选「CA 证书」）。安装完成后回到电脑上的「设置 → 手机麦克风」复制 HTTPS 地址打开。</p>
</body></html>"#;

/// 显示在设置页里的服务信息。
#[derive(Clone, Serialize)]
pub struct MobileInfo {
    pub running: bool,
    /// 带访问码的 HTTPS 收音页地址。
    pub url: String,
    /// 纯 HTTP 根证书下载地址（手机尚未信任证书时使用）。
    pub ca_url: String,
    pub origin: String,
    pub ca_origin: String,
}

impl MobileInfo {
    fn stopped() -> Self {
        Self {
            running: false,
            url: String::new(),
            ca_url: String::new(),
            origin: String::new(),
            ca_origin: String::new(),
        }
    }
}

pub struct MobileServer {
    info: MobileInfo,
    shutdown: Option<tokio::sync::oneshot::Sender<()>>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl MobileServer {
    pub fn info(&self) -> MobileInfo {
        self.info.clone()
    }

    fn stop(mut self) {
        if let Some(tx) = self.shutdown.take() {
            let _ = tx.send(());
        }
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

struct Ctx {
    app: AppHandle,
    token: String,
    ca_pem: String,
    /// 串行化转写，避免手机连续说话时同时占用 Whisper 上下文。
    transcribe_lock: Arc<Mutex<()>>,
    /// 实时监听：把手机端推来的 PCM 直接播放到电脑输出设备。
    monitor: Mutex<Option<Monitor>>,
}

struct Monitor {
    _player: crate::player::Player,
    sink: crate::player::StreamSink,
}

/// 启动手机麦克风服务（已启动则直接返回当前信息）。
pub fn start(app: &AppHandle) -> Result<MobileInfo, String> {
    let state = app.state::<AppState>();
    if let Ok(guard) = state.mobile.lock() {
        if let Some(server) = guard.as_ref() {
            return Ok(server.info());
        }
    }
    let server = MobileServer::start(app.clone())?;
    let info = server.info();
    crate::diag::log(&format!(
        "手机麦克风服务已启动: {} (证书 {} )",
        info.url, info.ca_url
    ));
    let replaced = {
        let mut guard = state
            .mobile
            .lock()
            .map_err(|_| "手机麦克风状态异常".to_string())?;
        guard.replace(server)
    };
    if let Some(old) = replaced {
        old.stop();
    }
    Ok(info)
}

/// 停止手机麦克风服务（未启动时什么也不做）。
pub fn stop(app: &AppHandle) {
    let state = app.state::<AppState>();
    let server = state.mobile.lock().ok().and_then(|mut g| g.take());
    if let Some(server) = server {
        server.stop();
    }
}

/// 当前服务状态（给设置页显示地址用）。
pub fn info(app: &AppHandle) -> MobileInfo {
    let state = app.state::<AppState>();
    state
        .mobile
        .lock()
        .ok()
        .and_then(|g| g.as_ref().map(|s| s.info()))
        .unwrap_or_else(MobileInfo::stopped)
}

impl MobileServer {
    fn start(app: AppHandle) -> Result<Self, String> {
        let ip = local_ip();
        let dir = ca_dir(&app)?;
        let (ca_cert_pem, ca_key_pem) = ensure_ca(&dir)?;
        let (leaf_cert_pem, leaf_key_pem) = issue_leaf(&ca_cert_pem, &ca_key_pem, ip)?;
        let token = ensure_token(&dir)?;

        let origin = format!("https://{ip}:{HTTPS_PORT}");
        let ca_origin = format!("http://{ip}:{HTTP_PORT}");
        let info = MobileInfo {
            running: true,
            url: format!("{origin}/?t={token}"),
            ca_url: format!("{ca_origin}/ca.crt"),
            origin,
            ca_origin,
        };

        let ctx = Arc::new(Ctx {
            app,
            token,
            ca_pem: ca_cert_pem.clone(),
            transcribe_lock: Arc::new(Mutex::new(())),
            monitor: Mutex::new(None),
        });
        let (stop_tx, stop_rx) = tokio::sync::oneshot::channel::<()>();
        let (ready_tx, ready_rx) = std::sync::mpsc::channel::<Result<(), String>>();

        let handle = std::thread::Builder::new()
            .name("voxflow-mobile".to_string())
            .spawn(move || {
                #[allow(deprecated)]
                let _ = rustls::crypto::ring::default_provider().install_default();
                let rt = match tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                {
                    Ok(rt) => rt,
                    Err(e) => {
                        let _ = ready_tx.send(Err(format!("创建服务运行时失败: {e}")));
                        return;
                    }
                };
                let setup = rt.block_on(async {
                    let tls_config = axum_server::tls_rustls::RustlsConfig::from_pem(
                        leaf_cert_pem.into_bytes(),
                        leaf_key_pem.into_bytes(),
                    )
                    .await
                    .map_err(|e| format!("加载 HTTPS 证书失败: {e}"))?;
                    let tls_listener = bind_listener(HTTPS_PORT)?;
                    let http_listener = bind_listener(HTTP_PORT)?;
                    Ok::<_, String>((tls_config, tls_listener, http_listener))
                });
                let (tls_config, tls_listener, http_listener) = match setup {
                    Ok(v) => v,
                    Err(e) => {
                        let _ = ready_tx.send(Err(e));
                        return;
                    }
                };
                let tls_app = tls_router(ctx);
                let http_app = http_router(ca_cert_pem);
                let _ = ready_tx.send(Ok(()));
                rt.block_on(async move {
                    let tls_server = axum_server::from_tcp_rustls(tls_listener, tls_config)
                        .serve(tls_app.into_make_service());
                    let http_server =
                        axum_server::from_tcp(http_listener).serve(http_app.into_make_service());
                    tokio::select! {
                        res = tls_server => {
                            if let Err(e) = res {
                                eprintln!("手机麦克风 HTTPS 服务错误: {e}");
                            }
                        }
                        res = http_server => {
                            if let Err(e) = res {
                                eprintln!("手机麦克风 HTTP 服务错误: {e}");
                            }
                        }
                        _ = stop_rx => {}
                    }
                });
                rt.shutdown_background();
            })
            .map_err(|e| format!("启动手机麦克风线程失败: {e}"))?;

        match ready_rx.recv() {
            Ok(Ok(())) => Ok(Self {
                info,
                shutdown: Some(stop_tx),
                handle: Some(handle),
            }),
            Ok(Err(e)) => {
                let _ = handle.join();
                Err(e)
            }
            Err(_) => {
                let _ = handle.join();
                Err("手机麦克风服务启动失败".to_string())
            }
        }
    }
}

fn bind_listener(port: u16) -> Result<TcpListener, String> {
    let addr = SocketAddr::from(([0, 0, 0, 0], port));
    let listener =
        TcpListener::bind(addr).map_err(|e| format!("端口 {port} 被占用或无法监听: {e}"))?;
    listener
        .set_nonblocking(true)
        .map_err(|e| format!("设置端口 {port} 非阻塞失败: {e}"))?;
    Ok(listener)
}

fn tls_router(ctx: Arc<Ctx>) -> Router {
    Router::new()
        .route("/", get(index_page))
        .route("/ca.crt", get(ca_page))
        .route("/api/transcribe", post(transcribe_handler))
        .route("/api/monitor/start", post(monitor_start))
        .route("/api/monitor/audio", post(monitor_audio))
        .route("/api/monitor/stop", post(monitor_stop))
        .layer(DefaultBodyLimit::max(8 * 1024 * 1024))
        .with_state(ctx)
}

fn http_router(ca_pem: String) -> Router {
    Router::new()
        .route("/", get(|| async { Html(CA_PAGE) }))
        .route("/ca.crt", get(http_ca))
        .with_state(ca_pem)
}

async fn index_page() -> Response {
    let mut headers = HeaderMap::new();
    headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("text/html; charset=utf-8"),
    );
    headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    (headers, INDEX_HTML).into_response()
}

async fn ca_page(State(ctx): State<Arc<Ctx>>) -> Response {
    ca_response(ctx.ca_pem.clone())
}

async fn http_ca(State(ca_pem): State<String>) -> Response {
    ca_response(ca_pem)
}

fn ca_response(pem: String) -> Response {
    let mut headers = HeaderMap::new();
    headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/x-x509-ca-cert"),
    );
    headers.insert(
        header::CONTENT_DISPOSITION,
        HeaderValue::from_static("attachment; filename=\"vox-flow-ca.crt\""),
    );
    (headers, pem).into_response()
}

#[derive(Deserialize)]
struct TranscribeQuery {
    rate: Option<u32>,
}

async fn transcribe_handler(
    State(ctx): State<Arc<Ctx>>,
    Query(query): Query<TranscribeQuery>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    if !authorized(&ctx, &headers) {
        return error_response(
            StatusCode::UNAUTHORIZED,
            "访问码无效，请使用电脑上显示的完整地址",
        );
    }
    let rate = query.rate.unwrap_or(48_000).clamp(8_000, 96_000);
    let samples = match pcm16_to_f32(&body) {
        Ok(s) => s,
        Err(e) => return error_response(StatusCode::BAD_REQUEST, e),
    };
    let duration = samples.len() as f64 / rate as f64;
    if duration < 0.15 {
        return Json(serde_json::json!({ "text": "" })).into_response();
    }

    let app = ctx.app.clone();
    let lock = ctx.transcribe_lock.clone();
    let started = Instant::now();
    let result =
        tokio::task::spawn_blocking(move || -> Result<crate::stt::Transcription, String> {
            let _guard = lock.lock().unwrap_or_else(|e| e.into_inner());
            let state = app.state::<AppState>();
            let language = state
                .settings
                .lock()
                .map(|s| s.language.clone())
                .unwrap_or_else(|_| "zh".to_string());
            transcribe_cached(&app, &state, &samples, rate, &language, duration)
        })
        .await;

    match result {
        Ok(Ok(transcription)) => {
            // The phone page and the desktop are two views of the same
            // transcription. Send the full result (including the correction
            // trace) to the desktop so it can append the text, update review
            // candidates, and apply the usual auto-copy/playback settings.
            if !transcription.text.trim().is_empty() {
                let _ = ctx.app.emit("mobile-transcription", &transcription);
            }
            let needs_review = transcription
                .correction
                .as_ref()
                .map_or(false, |trace| trace.needs_review());
            let reviews: Vec<serde_json::Value> = transcription
                .correction
                .as_ref()
                .map(|trace| {
                    trace
                        .decisions
                        .iter()
                        .filter(|d| d.decision == crate::correct::DecisionKind::NeedsReview)
                        .map(|d| {
                            serde_json::json!({
                                "start": d.display_start,
                                "end": d.display_end,
                                "original": d.original,
                                "candidates": d
                                    .candidates
                                    .iter()
                                    .map(|c| serde_json::json!({
                                        "text": c.text,
                                        "source": c.source,
                                    }))
                                    .collect::<Vec<_>>(),
                            })
                        })
                        .collect()
                })
                .unwrap_or_default();
            Json(serde_json::json!({
                    "text": transcription.text,
                "ms": started.elapsed().as_millis() as u64,
                    "needs_review": needs_review,
                    "reviews": reviews,
            }))
            .into_response()
        }
        Ok(Err(e)) => error_response(StatusCode::INTERNAL_SERVER_ERROR, &e),
        Err(e) => error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            &format!("转写任务失败: {e}"),
        ),
    }
}

fn authorized(ctx: &Ctx, headers: &HeaderMap) -> bool {
    headers
        .get("x-vox-token")
        .and_then(|v| v.to_str().ok())
        .map(|t| t == ctx.token)
        .unwrap_or(false)
}

fn pcm16_to_f32(body: &Bytes) -> Result<Vec<f32>, &'static str> {
    if body.len() < 2 || body.len() % 2 != 0 {
        return Err("音频数据格式不正确");
    }
    Ok(body
        .chunks_exact(2)
        .map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32_768.0)
        .collect())
}

async fn monitor_start(
    State(ctx): State<Arc<Ctx>>,
    Query(query): Query<TranscribeQuery>,
    headers: HeaderMap,
) -> Response {
    if !authorized(&ctx, &headers) {
        return error_response(
            StatusCode::UNAUTHORIZED,
            "访问码无效，请使用电脑上显示的完整地址",
        );
    }
    let rate = query.rate.unwrap_or(48_000).clamp(8_000, 96_000);
    let (device, volume) = ctx
        .app
        .state::<AppState>()
        .settings
        .lock()
        .ok()
        .map(|s| (s.output_device.trim().to_string(), s.playback_volume))
        .unwrap_or_else(|| (String::new(), 1.0));
    let result = tokio::task::spawn_blocking(move || -> Result<Monitor, String> {
        let dev = if device.is_empty() {
            None
        } else {
            Some(device.as_str())
        };
        let (player, sink) = crate::player::play_stream(dev, rate, volume, || {})?;
        Ok(Monitor {
            _player: player,
            sink,
        })
    })
    .await;
    match result {
        Ok(Ok(monitor)) => {
            let old = ctx
                .monitor
                .lock()
                .ok()
                .and_then(|mut guard| guard.replace(monitor));
            drop(old);
            Json(serde_json::json!({ "ok": true })).into_response()
        }
        Ok(Err(e)) => error_response(StatusCode::INTERNAL_SERVER_ERROR, &e),
        Err(e) => error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            &format!("启动电脑监听失败: {e}"),
        ),
    }
}

async fn monitor_audio(State(ctx): State<Arc<Ctx>>, headers: HeaderMap, body: Bytes) -> Response {
    if !authorized(&ctx, &headers) {
        return error_response(
            StatusCode::UNAUTHORIZED,
            "访问码无效，请使用电脑上显示的完整地址",
        );
    }
    let samples = match pcm16_to_f32(&body) {
        Ok(s) => s,
        Err(e) => return error_response(StatusCode::BAD_REQUEST, e),
    };
    let pushed = ctx
        .monitor
        .lock()
        .ok()
        .and_then(|guard| guard.as_ref().map(|m| m.sink.push(&samples)))
        .unwrap_or(false);
    Json(serde_json::json!({ "ok": pushed })).into_response()
}

async fn monitor_stop(State(ctx): State<Arc<Ctx>>, headers: HeaderMap) -> Response {
    if !authorized(&ctx, &headers) {
        return error_response(
            StatusCode::UNAUTHORIZED,
            "访问码无效，请使用电脑上显示的完整地址",
        );
    }
    let old = ctx.monitor.lock().ok().and_then(|mut guard| guard.take());
    let _ = tokio::task::spawn_blocking(move || drop(old)).await;
    Json(serde_json::json!({ "ok": true })).into_response()
}

fn error_response(status: StatusCode, message: &str) -> Response {
    (status, Json(serde_json::json!({ "error": message }))).into_response()
}

/* ---------- 证书与地址 ---------- */

fn ca_dir(app: &AppHandle) -> Result<std::path::PathBuf, String> {
    let dir = app
        .path()
        .app_data_dir()
        .map_err(|e| format!("无法获取应用数据目录: {e}"))?
        .join("mobile");
    std::fs::create_dir_all(&dir).map_err(|e| format!("创建证书目录失败: {e}"))?;
    Ok(dir)
}

/// 读取或生成持久化的根证书（手机只需安装一次）。
fn ensure_ca(dir: &Path) -> Result<(String, String), String> {
    let cert_path = dir.join("ca.pem");
    let key_path = dir.join("ca.key");
    if let (Ok(cert), Ok(key)) = (
        std::fs::read_to_string(&cert_path),
        std::fs::read_to_string(&key_path),
    ) {
        if !cert.trim().is_empty() && !key.trim().is_empty() {
            return Ok((cert, key));
        }
    }
    let mut params = CertificateParams::new(Vec::<String>::new())
        .map_err(|e| format!("生成根证书参数失败: {e}"))?;
    params.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
    params
        .distinguished_name
        .push(DnType::CommonName, "Vox Flow Mobile CA");
    params.key_usages = vec![KeyUsagePurpose::KeyCertSign, KeyUsagePurpose::CrlSign];
    let now = time::OffsetDateTime::now_utc();
    params.not_before = now - time::Duration::days(1);
    params.not_after = now + time::Duration::days(3650);
    let key = KeyPair::generate().map_err(|e| format!("生成根证书密钥失败: {e}"))?;
    let cert = params
        .self_signed(&key)
        .map_err(|e| format!("签发根证书失败: {e}"))?;
    let cert_pem = cert.pem();
    let key_pem = key.serialize_pem();
    std::fs::write(&cert_path, &cert_pem).map_err(|e| format!("写入根证书失败: {e}"))?;
    std::fs::write(&key_path, &key_pem).map_err(|e| format!("写入根证书密钥失败: {e}"))?;
    Ok((cert_pem, key_pem))
}

/// 用根证书为当前局域网 IP 签发服务器证书（IP 变化时自动重新签发）。
fn issue_leaf(ca_cert_pem: &str, ca_key_pem: &str, ip: IpAddr) -> Result<(String, String), String> {
    let ca_params = CertificateParams::from_ca_cert_pem(ca_cert_pem)
        .map_err(|e| format!("解析根证书失败: {e}"))?;
    let ca_key = KeyPair::from_pem(ca_key_pem).map_err(|e| format!("解析根证书密钥失败: {e}"))?;
    let ca_cert = ca_params
        .self_signed(&ca_key)
        .map_err(|e| format!("准备根证书失败: {e}"))?;

    let mut params = CertificateParams::new(vec![
        ip.to_string(),
        "127.0.0.1".to_string(),
        "localhost".to_string(),
    ])
    .map_err(|e| format!("生成服务器证书参数失败: {e}"))?;
    params
        .distinguished_name
        .push(DnType::CommonName, "Vox Flow Mobile");
    params.key_usages = vec![
        KeyUsagePurpose::DigitalSignature,
        KeyUsagePurpose::KeyEncipherment,
    ];
    params.extended_key_usages = vec![ExtendedKeyUsagePurpose::ServerAuth];
    let now = time::OffsetDateTime::now_utc();
    params.not_before = now - time::Duration::days(1);
    params.not_after = now + time::Duration::days(365);
    let leaf_key = KeyPair::generate().map_err(|e| format!("生成服务器证书密钥失败: {e}"))?;
    let leaf_cert = params
        .signed_by(&leaf_key, &ca_cert, &ca_key)
        .map_err(|e| format!("签发服务器证书失败: {e}"))?;
    Ok((leaf_cert.pem(), leaf_key.serialize_pem()))
}

fn random_token() -> Result<String, String> {
    let mut buf = [0u8; 16];
    getrandom::fill(&mut buf).map_err(|e| format!("生成访问码失败: {e}"))?;
    Ok(buf.iter().map(|b| format!("{b:02x}")).collect())
}

/// 读取或生成持久访问码。扫码只是为了省去手输地址，无需过期；持久化后
/// 服务开关、应用重启都不改变收音链接。
fn ensure_token(dir: &Path) -> Result<String, String> {
    let path = dir.join("token.txt");
    if let Ok(saved) = std::fs::read_to_string(&path) {
        let saved = saved.trim();
        if saved.len() == 32 && saved.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Ok(saved.to_string());
        }
    }
    let token = random_token()?;
    std::fs::write(&path, &token).map_err(|e| format!("保存访问码失败: {e}"))?;
    Ok(token)
}

/// 本机局域网 IPv4 地址（通过 UDP 路由探测，不会真的发包）。
fn local_ip() -> IpAddr {
    for target in ["8.8.8.8:80", "192.168.1.1:80", "10.0.0.1:80"] {
        if let Ok(sock) = UdpSocket::bind("0.0.0.0:0") {
            if sock.connect(target).is_ok() {
                if let Ok(addr) = sock.local_addr() {
                    if !addr.ip().is_loopback() {
                        return addr.ip();
                    }
                }
            }
        }
    }
    IpAddr::V4(Ipv4Addr::LOCALHOST)
}
