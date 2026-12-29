//! Capture the system audio output (what plays through the current output
//! device, including headphones) for building a voice-cloning corpus and for
//! continuous output-device transcription.
//!
//! On macOS 14.2+ this uses a CoreAudio process tap (CATapDescription) with a
//! global mono mixdown, so WeChat voice messages can be recorded even though
//! WeChat does not offer an export function. On Windows it uses WASAPI loopback
//! capture on the default render endpoint. Other platforms return an
//! explanatory error.

use std::sync::mpsc::Sender;
use std::thread::JoinHandle;

pub struct Capture {
    stop_tx: Sender<()>,
    handle: JoinHandle<Result<(Vec<f32>, u32), String>>,
}

impl Capture {
    /// Stop capturing and return mono f32 samples plus their sample rate.
    pub fn stop(self) -> Result<(Vec<f32>, u32), String> {
        let _ = self.stop_tx.send(());
        self.handle
            .join()
            .map_err(|_| "系统音频收录线程异常结束".to_string())?
    }
}

pub fn available() -> bool {
    platform::available()
}

pub fn start() -> Result<Capture, String> {
    platform::start()
}

/// Start capturing output-device audio and forward mono chunks to `on_chunk`.
/// Dropping the returned handle stops the capture thread.
pub fn start_streaming(
    on_chunk: impl FnMut(Vec<f32>, u32) -> bool + Send + 'static,
) -> Result<StreamingCapture, String> {
    platform::start_streaming(on_chunk)
}

pub struct StreamingCapture {
    stop_tx: Sender<()>,
    handle: Option<JoinHandle<()>>,
}

impl StreamingCapture {
    fn new(stop_tx: Sender<()>, handle: JoinHandle<()>) -> Self {
        Self {
            stop_tx,
            handle: Some(handle),
        }
    }
}

impl Drop for StreamingCapture {
    fn drop(&mut self) {
        let _ = self.stop_tx.send(());
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

/// Whether this process runs from a bundled `.app` (as opposed to a bare dev binary).
pub fn is_bundled_app() -> bool {
    std::env::current_exe()
        .map(|p| p.to_string_lossy().contains(".app/Contents/MacOS/"))
        .unwrap_or(false)
}

#[cfg(not(any(target_os = "macos", target_os = "windows")))]
mod platform {
    use super::Capture;

    pub fn available() -> bool {
        false
    }

    pub fn start() -> Result<Capture, String> {
        Err("当前系统暂不支持直接收录输出设备音频（仅 macOS 14.2+ / Windows 支持）".to_string())
    }

    pub fn start_streaming(
        _on_chunk: impl FnMut(Vec<f32>, u32) -> bool + Send + 'static,
    ) -> Result<super::StreamingCapture, String> {
        Err("当前系统暂不支持直接收录输出设备音频（仅 macOS 14.2+ / Windows 支持）".to_string())
    }
}

#[cfg(target_os = "macos")]
mod platform {
    use super::Capture;
    use std::ffi::{c_void, CStr};
    use std::mem::size_of;
    use std::ptr::{null, null_mut, NonNull};
    use std::sync::mpsc;
    use std::sync::Mutex;
    use std::time::{Duration, SystemTime, UNIX_EPOCH};

    use objc2::rc::Retained;
    use objc2::runtime::{AnyObject, ProtocolObject};
    use objc2::AnyThread;
    use objc2_core_audio::{
        kAudioAggregateDeviceIsPrivateKey, kAudioAggregateDeviceIsStackedKey,
        kAudioAggregateDeviceMainSubDeviceKey, kAudioAggregateDeviceNameKey,
        kAudioAggregateDeviceSubDeviceListKey, kAudioAggregateDeviceTapAutoStartKey,
        kAudioAggregateDeviceTapListKey, kAudioAggregateDeviceUIDKey, kAudioDevicePropertyDeviceUID,
        kAudioHardwarePropertyDefaultOutputDevice, kAudioObjectPropertyElementMain,
        kAudioObjectPropertyScopeGlobal, kAudioObjectSystemObject, kAudioSubDeviceUIDKey,
        kAudioSubTapDriftCompensationKey, kAudioSubTapUIDKey, kAudioTapPropertyFormat,
        AudioDeviceCreateIOProcID, AudioDeviceDestroyIOProcID, AudioDeviceIOProcID,
        AudioDeviceStart, AudioDeviceStop, AudioHardwareCreateAggregateDevice,
        AudioHardwareDestroyAggregateDevice, AudioObjectGetPropertyData,
        AudioObjectPropertyAddress, AudioObjectID, CATapDescription, CATapMuteBehavior,
    };
    use objc2_core_audio_types::{
        kAudioFormatFlagIsFloat, kAudioFormatLinearPCM, AudioBufferList, AudioStreamBasicDescription,
        AudioTimeStamp,
    };
    use objc2_core_foundation::{CFDictionary, CFRetained, CFString};
    use objc2_foundation::{
        NSArray, NSMutableDictionary, NSNumber, NSCopying, NSString,
    };

    type CreateProcessTapFn =
        unsafe extern "C-unwind" fn(Option<&CATapDescription>, *mut AudioObjectID) -> i32;
    type DestroyProcessTapFn = unsafe extern "C-unwind" fn(AudioObjectID) -> i32;

    struct TapApi {
        create: CreateProcessTapFn,
        destroy: DestroyProcessTapFn,
    }

    fn load_tap_api() -> Option<TapApi> {
        unsafe {
            let create = libc::dlsym(
                libc::RTLD_DEFAULT,
                c"AudioHardwareCreateProcessTap".as_ptr(),
            );
            let destroy = libc::dlsym(
                libc::RTLD_DEFAULT,
                c"AudioHardwareDestroyProcessTap".as_ptr(),
            );
            if create.is_null() || destroy.is_null() {
                return None;
            }
            Some(TapApi {
                create: std::mem::transmute_copy(&create),
                destroy: std::mem::transmute_copy(&destroy),
            })
        }
    }

    pub fn available() -> bool {
        load_tap_api().is_some()
    }

    struct CaptureShared {
        samples: Mutex<Vec<f32>>,
        stream_tx: Mutex<Option<mpsc::Sender<Vec<f32>>>>,
    }

    unsafe extern "C-unwind" fn io_proc(
        _device: AudioObjectID,
        _now: NonNull<AudioTimeStamp>,
        input_data: NonNull<AudioBufferList>,
        _input_time: NonNull<AudioTimeStamp>,
        _output_data: NonNull<AudioBufferList>,
        _output_time: NonNull<AudioTimeStamp>,
        client_data: *mut c_void,
    ) -> i32 {
        if client_data.is_null() {
            return 0;
        }
        let shared = &*(client_data as *const CaptureShared);
        let abl = input_data.as_ptr();
        let num_bufs = (*abl).mNumberBuffers as usize;
        if num_bufs == 0 {
            return 0;
        }
        let first = (*abl).mBuffers.as_ptr();
        let mut frames = 0usize;
        for i in 0..num_bufs {
            let b = &*first.add(i);
            if b.mData.is_null() {
                continue;
            }
            let ch = (b.mNumberChannels as usize).max(1);
            let fcount = (b.mDataByteSize as usize / 4) / ch;
            if fcount > frames {
                frames = fcount;
            }
        }
        if frames == 0 {
            return 0;
        }
        let mut sums = vec![0f32; frames];
        let mut counts = vec![0u32; frames];
        for i in 0..num_bufs {
            let b = &*first.add(i);
            if b.mData.is_null() {
                continue;
            }
            let ch = (b.mNumberChannels as usize).max(1);
            let len = b.mDataByteSize as usize / 4;
            let fcount = len / ch;
            let data = b.mData as *const f32;
            for f in 0..fcount {
                for c in 0..ch {
                    sums[f] += *data.add(f * ch + c);
                    counts[f] += 1;
                }
            }
        }
        let mut mono = Vec::with_capacity(frames);
        for f in 0..frames {
            if counts[f] > 0 {
                mono.push(sums[f] / counts[f] as f32);
            }
        }
        if let Ok(stream) = shared.stream_tx.lock() {
            if let Some(tx) = stream.as_ref() {
                // A closed receiver means the consumer is stopping; drop the
                // audio rather than blocking the real-time callback.
                let _ = tx.send(mono);
                return 0;
            }
        }
        if let Ok(mut guard) = shared.samples.lock() {
            guard.reserve(mono.len());
            guard.extend(mono);
        }
        0
    }

    fn property_address(selector: u32) -> AudioObjectPropertyAddress {
        AudioObjectPropertyAddress {
            mSelector: selector,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain,
        }
    }

    fn get_output_device_uid() -> Option<String> {
        unsafe {
            let mut addr = property_address(kAudioHardwarePropertyDefaultOutputDevice);
            let mut device_id: AudioObjectID = 0;
            let mut size = size_of::<AudioObjectID>() as u32;
            let status = AudioObjectGetPropertyData(
                kAudioObjectSystemObject as AudioObjectID,
                NonNull::from(&mut addr),
                0,
                null(),
                NonNull::new_unchecked(&mut size),
                NonNull::new_unchecked(&mut device_id as *mut _ as *mut c_void),
            );
            if status != 0 || device_id == 0 {
                return None;
            }

            let mut addr = property_address(kAudioDevicePropertyDeviceUID);
            let mut uid_ptr: *mut CFString = null_mut();
            let mut size = size_of::<*mut CFString>() as u32;
            let status = AudioObjectGetPropertyData(
                device_id,
                NonNull::from(&mut addr),
                0,
                null(),
                NonNull::new_unchecked(&mut size),
                NonNull::new_unchecked(&mut uid_ptr as *mut _ as *mut c_void),
            );
            if status != 0 || uid_ptr.is_null() {
                return None;
            }
            let uid = CFRetained::from_raw(NonNull::new_unchecked(uid_ptr));
            Some(uid.to_string())
        }
    }

    fn get_tap_format(tap_id: AudioObjectID) -> Result<AudioStreamBasicDescription, String> {
        unsafe {
            let mut addr = property_address(kAudioTapPropertyFormat);
            let mut asbd: AudioStreamBasicDescription = std::mem::zeroed();
            let mut size = size_of::<AudioStreamBasicDescription>() as u32;
            let status = AudioObjectGetPropertyData(
                tap_id,
                NonNull::from(&mut addr),
                0,
                null(),
                NonNull::new_unchecked(&mut size),
                NonNull::new_unchecked(&mut asbd as *mut _ as *mut c_void),
            );
            if status != 0 {
                return Err(format!("读取系统音频格式失败（OSStatus {status}）"));
            }
            Ok(asbd)
        }
    }

    fn set_dict_str(dict: &NSMutableDictionary<NSString, AnyObject>, key: &CStr, val: &str) {
        let k = NSString::from_str(key.to_str().unwrap_or(""));
        let v: Retained<AnyObject> = NSString::from_str(val).into();
        unsafe {
            let key_ref: &ProtocolObject<dyn NSCopying> = ProtocolObject::from_ref(&*k);
            dict.setObject_forKey(&v, key_ref);
        }
    }

    fn set_dict_bool(dict: &NSMutableDictionary<NSString, AnyObject>, key: &CStr, val: bool) {
        let k = NSString::from_str(key.to_str().unwrap_or(""));
        let v: Retained<AnyObject> = NSNumber::new_bool(val).into();
        unsafe {
            let key_ref: &ProtocolObject<dyn NSCopying> = ProtocolObject::from_ref(&*k);
            dict.setObject_forKey(&v, key_ref);
        }
    }

    fn set_dict_obj(
        dict: &NSMutableDictionary<NSString, AnyObject>,
        key: &CStr,
        val: Retained<AnyObject>,
    ) {
        let k = NSString::from_str(key.to_str().unwrap_or(""));
        unsafe {
            let key_ref: &ProtocolObject<dyn NSCopying> = ProtocolObject::from_ref(&*k);
            dict.setObject_forKey(&val, key_ref);
        }
    }

    struct TapResources {
        destroy_tap: DestroyProcessTapFn,
        tap_id: AudioObjectID,
        aggregate_id: Option<AudioObjectID>,
        io_proc_id: Option<AudioDeviceIOProcID>,
        started: bool,
    }

    impl Drop for TapResources {
        fn drop(&mut self) {
            unsafe {
                if let (Some(agg), Some(proc_id)) = (self.aggregate_id, self.io_proc_id) {
                    if self.started {
                        AudioDeviceStop(agg, proc_id);
                    }
                    AudioDeviceDestroyIOProcID(agg, proc_id);
                }
                if let Some(agg) = self.aggregate_id {
                    AudioHardwareDestroyAggregateDevice(agg);
                }
                if self.tap_id != 0 {
                    (self.destroy_tap)(self.tap_id);
                }
            }
        }
    }

    fn setup(shared: *mut c_void) -> Result<(TapResources, u32), String> {
        let api = load_tap_api()
            .ok_or_else(|| "需要 macOS 14.2 或更高版本才能直接收录系统输出音频".to_string())?;

        // Global tap of all processes (excluding none), mono mixdown, still audible.
        let desc = unsafe {
            let exclude = NSArray::<NSNumber>::array();
            CATapDescription::initMonoGlobalTapButExcludeProcesses(CATapDescription::alloc(), &exclude)
        };
        unsafe {
            desc.setName(&NSString::from_str("Vox Flow Corpus"));
            desc.setMuteBehavior(CATapMuteBehavior::Unmuted);
            desc.setPrivate(true);
        }
        let tap_uuid = unsafe { desc.UUID() }.UUIDString().to_string();

        let mut tap_id: AudioObjectID = 0;
        let status = unsafe { (api.create)(Some(&desc), &mut tap_id) };
        if status != 0 || tap_id == 0 {
            return Err(format!("创建系统音频捕获失败（OSStatus {status}）"));
        }
        let mut resources = TapResources {
            destroy_tap: api.destroy,
            tap_id,
            aggregate_id: None,
            io_proc_id: None,
            started: false,
        };

        let asbd = get_tap_format(tap_id)?;
        if asbd.mFormatID != kAudioFormatLinearPCM
            || (asbd.mFormatFlags & kAudioFormatFlagIsFloat) == 0
            || asbd.mBitsPerChannel != 32
        {
            return Err(format!(
                "系统音频捕获格式不受支持（format={:#x}, flags={:#x}, bits={}）",
                asbd.mFormatID, asbd.mFormatFlags, asbd.mBitsPerChannel
            ));
        }
        let sample_rate = asbd.mSampleRate.round() as u32;
        if sample_rate == 0 {
            return Err("系统音频采样率无效".to_string());
        }

        // Build the aggregate device dictionary for the tap.
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let agg = NSMutableDictionary::<NSString, AnyObject>::new();
        set_dict_str(&agg, kAudioAggregateDeviceNameKey, "Vox Flow System Audio");
        set_dict_str(
            &agg,
            kAudioAggregateDeviceUIDKey,
            &format!("com.voxflow.systemtap.{stamp}"),
        );
        set_dict_bool(&agg, kAudioAggregateDeviceIsPrivateKey, true);
        set_dict_bool(&agg, kAudioAggregateDeviceIsStackedKey, false);
        set_dict_bool(&agg, kAudioAggregateDeviceTapAutoStartKey, true);
        if let Some(output_uid) = get_output_device_uid() {
            set_dict_str(&agg, kAudioAggregateDeviceMainSubDeviceKey, &output_uid);
            let sub = NSMutableDictionary::<NSString, AnyObject>::new();
            set_dict_str(&sub, kAudioSubDeviceUIDKey, &output_uid);
            let sub_any: Retained<AnyObject> = sub.into();
            let subs = NSArray::<AnyObject>::from_retained_slice(&[sub_any]);
            set_dict_obj(&agg, kAudioAggregateDeviceSubDeviceListKey, subs.into());
        }
        let tap_entry = NSMutableDictionary::<NSString, AnyObject>::new();
        set_dict_str(&tap_entry, kAudioSubTapUIDKey, &tap_uuid);
        set_dict_bool(&tap_entry, kAudioSubTapDriftCompensationKey, true);
        let tap_entry_any: Retained<AnyObject> = tap_entry.into();
        let taps = NSArray::<AnyObject>::from_retained_slice(&[tap_entry_any]);
        set_dict_obj(&agg, kAudioAggregateDeviceTapListKey, taps.into());

        let cf_dict = unsafe {
            &*(Retained::as_ptr(&agg) as *const CFDictionary)
        };
        let mut aggregate_id: AudioObjectID = 0;
        let status = unsafe {
            AudioHardwareCreateAggregateDevice(cf_dict, NonNull::from(&mut aggregate_id))
        };
        if status != 0 || aggregate_id == 0 {
            return Err(format!("创建系统音频聚合设备失败（OSStatus {status}）"));
        }
        resources.aggregate_id = Some(aggregate_id);

        let mut io_proc_id: AudioDeviceIOProcID = None;
        let status = unsafe {
            AudioDeviceCreateIOProcID(
                aggregate_id,
                Some(io_proc),
                shared,
                NonNull::from(&mut io_proc_id),
            )
        };
        if status != 0 {
            return Err(format!("注册系统音频回调失败（OSStatus {status}）"));
        }
        resources.io_proc_id = Some(io_proc_id);

        let status = unsafe { AudioDeviceStart(aggregate_id, io_proc_id) };
        if status != 0 {
            return Err(format!("启动系统音频捕获失败（OSStatus {status}）"));
        }
        resources.started = true;

        Ok((resources, sample_rate))
    }

    pub fn start() -> Result<Capture, String> {
        let (ready_tx, ready_rx) = mpsc::channel::<Result<(), String>>();
        let (stop_tx, stop_rx) = mpsc::channel::<()>();

        let handle = std::thread::spawn(move || -> Result<(Vec<f32>, u32), String> {
            let shared = std::sync::Arc::new(CaptureShared {
                samples: Mutex::new(Vec::new()),
                stream_tx: Mutex::new(None),
            });
            let shared_ptr = std::sync::Arc::as_ptr(&shared) as *mut c_void;
            let (resources, sample_rate) = match setup(shared_ptr) {
                Ok(v) => v,
                Err(e) => {
                    let _ = ready_tx.send(Err(e.clone()));
                    return Err(e);
                }
            };
            let _ = ready_tx.send(Ok(()));

            let _ = stop_rx.recv();
            drop(resources);
            let samples = shared
                .samples
                .lock()
                .map(|g| g.clone())
                .map_err(|_| "读取系统音频缓存失败".to_string())?;
            Ok((samples, sample_rate))
        });

        match ready_rx.recv_timeout(Duration::from_secs(10)) {
            Ok(Ok(())) => Ok(Capture { stop_tx, handle }),
            Ok(Err(e)) => {
                let _ = handle.join();
                Err(e)
            }
            Err(_) => Err("系统音频收录启动超时".to_string()),
        }
    }

    pub fn start_streaming(
        mut on_chunk: impl FnMut(Vec<f32>, u32) -> bool + Send + 'static,
    ) -> Result<super::StreamingCapture, String> {
        let (ready_tx, ready_rx) = mpsc::channel::<Result<(), String>>();
        let (stop_tx, stop_rx) = mpsc::channel::<()>();

        let handle = std::thread::spawn(move || {
            let (chunk_tx, chunk_rx) = mpsc::channel::<Vec<f32>>();
            let shared = std::sync::Arc::new(CaptureShared {
                samples: Mutex::new(Vec::new()),
                stream_tx: Mutex::new(Some(chunk_tx)),
            });
            let shared_ptr = std::sync::Arc::as_ptr(&shared) as *mut c_void;
            let (resources, sample_rate) = match setup(shared_ptr) {
                Ok(v) => v,
                Err(e) => {
                    let _ = ready_tx.send(Err(e));
                    return;
                }
            };
            let _ = ready_tx.send(Ok(()));

            loop {
                if stop_rx.try_recv().is_ok() {
                    break;
                }
                match chunk_rx.recv_timeout(Duration::from_millis(80)) {
                    Ok(chunk) => {
                        if !on_chunk(chunk, sample_rate) {
                            break;
                        }
                    }
                    Err(mpsc::RecvTimeoutError::Timeout) => {}
                    Err(mpsc::RecvTimeoutError::Disconnected) => break,
                }
            }
            drop(resources);
        });

        match ready_rx.recv_timeout(Duration::from_secs(10)) {
            Ok(Ok(())) => Ok(super::StreamingCapture::new(stop_tx, handle)),
            Ok(Err(e)) => {
                let _ = handle.join();
                Err(e)
            }
            Err(_) => Err("系统音频收录启动超时".to_string()),
        }
    }
}

#[cfg(target_os = "windows")]
mod platform {
    use super::Capture;
    use std::sync::mpsc;
    use std::time::Duration;

    use wasapi::{
        DeviceEnumerator, Direction, SampleType, StreamMode, WaveFormat,
    };

    pub fn available() -> bool {
        true
    }

    #[derive(Clone, Copy)]
    enum SampleFormat {
        F32,
        F64,
        I16,
        I24,
        I32,
        U8,
    }

    impl SampleFormat {
        fn detect(format: &WaveFormat) -> Result<Self, String> {
            let bits = format.get_bitspersample() as usize;
            match (format.get_subformat(), bits) {
                (Ok(SampleType::Float), 32) => Ok(Self::F32),
                (Ok(SampleType::Float), 64) => Ok(Self::F64),
                (Ok(SampleType::Int), 8) => Ok(Self::U8),
                (Ok(SampleType::Int), 16) => Ok(Self::I16),
                (Ok(SampleType::Int), 24) => Ok(Self::I24),
                (Ok(SampleType::Int), 32) => Ok(Self::I32),
                (Ok(kind), bits) => Err(format!(
                    "不支持的输出音频采样格式（{kind:?} {bits} 位）"
                )),
                (Err(e), _) => Err(format!("不支持的输出音频格式: {e}")),
            }
        }

        fn bytes_per_sample(self) -> usize {
            match self {
                Self::F32 | Self::I32 => 4,
                Self::F64 => 8,
                Self::I16 => 2,
                Self::I24 => 3,
                Self::U8 => 1,
            }
        }

        fn decode(self, bytes: &[u8]) -> f32 {
            match self {
                Self::F32 => f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
                Self::F64 => f64::from_le_bytes([
                    bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
                ]) as f32,
                Self::I16 => i16::from_le_bytes([bytes[0], bytes[1]]) as f32 / 32768.0,
                Self::I24 => {
                    let v =
                        (bytes[0] as i32) | ((bytes[1] as i32) << 8) | ((bytes[2] as i32) << 16);
                    let v = if v & 0x80_0000 != 0 {
                        v | !0xff_ffff
                    } else {
                        v
                    };
                    v as f32 / 8_388_608.0
                }
                Self::I32 => {
                    i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as f32
                        / 2_147_483_648.0
                }
                Self::U8 => (bytes[0] as f32 - 128.0) / 128.0,
            }
        }
    }

    fn decode_samples(
        buf: &[u8],
        count: usize,
        block_align: usize,
        channels: usize,
        sample_bytes: usize,
        sample_format: SampleFormat,
    ) -> Vec<f32> {
        let mut samples = Vec::with_capacity(count);
        for frame in 0..count {
            let base = frame * block_align;
            let mut sum = 0.0f32;
            for ch in 0..channels {
                let off = base + ch * sample_bytes;
                sum += sample_format.decode(&buf[off..off + sample_bytes]);
            }
            samples.push(sum / channels as f32);
        }
        samples
    }

    fn run_capture(
        ready_tx: mpsc::Sender<Result<(), String>>,
        stop_rx: mpsc::Receiver<()>,
    ) -> Result<(Vec<f32>, u32), String> {
        let mut ready_sent = false;
        let result = (|| -> Result<(Vec<f32>, u32), String> {
            let enumerator = DeviceEnumerator::new()
                .map_err(|e| format!("初始化系统音频设备枚举失败: {e}"))?;
            let device = enumerator
                .get_default_device(Direction::Render)
                .map_err(|e| format!("找不到默认音频输出设备: {e}"))?;
            let mut audio_client = device
                .get_iaudioclient()
                .map_err(|e| format!("打开音频输出设备失败: {e}"))?;

            let format = audio_client
                .get_mixformat()
                .map_err(|e| format!("读取输出音频格式失败: {e}"))?;
            let sample_format = SampleFormat::detect(&format)?;
            let sample_rate = format.get_samplespersec();
            let channels = format.get_nchannels().max(1) as usize;
            let block_align = format.get_blockalign() as usize;
            let sample_bytes = sample_format.bytes_per_sample();
            if sample_rate == 0 || block_align < channels * sample_bytes {
                return Err("输出音频格式无效".to_string());
            }

            let mode = StreamMode::PollingShared {
                autoconvert: false,
                // Generous buffer so polling every 10 ms never falls behind.
                buffer_duration_hns: 2_000_000,
            };
            // The endpoint is a render device; passing Capture selects WASAPI
            // loopback mode so we record what the system is playing.
            audio_client
                .initialize_client(&format, Direction::Capture, mode, None)
                .map_err(|e| format!("初始化系统输出收录失败: {e}"))?;

            let capture_client = audio_client
                .get_audiocaptureclient()
                .map_err(|e| format!("获取系统输出捕获接口失败: {e}"))?;
            let buffer_frames = audio_client
                .get_buffer_size()
                .map_err(|e| format!("读取系统音频缓冲区大小失败: {e}"))?;
            let mut buf = vec![0u8; buffer_frames as usize * block_align];

            audio_client
                .start_stream()
                .map_err(|e| format!("启动系统输出收录失败: {e}"))?;
            let _ = ready_tx.send(Ok(()));
            ready_sent = true;

            let mut samples: Vec<f32> = Vec::new();
            loop {
                loop {
                    let next = capture_client
                        .get_next_packet_size()
                        .map_err(|e| format!("读取系统音频数据包失败: {e}"))?;
                    let Some(frames) = next else { break };
                    if frames == 0 {
                        break;
                    }
                    let (got, _info) = capture_client
                        .read_from_device(&mut buf)
                        .map_err(|e| format!("读取系统音频数据失败: {e}"))?;
                    let count = got as usize;
                    if count == 0 {
                        continue;
                    }
                    samples.extend(decode_samples(
                        &buf,
                        count,
                        block_align,
                        channels,
                        sample_bytes,
                        sample_format,
                    ));
                }
                match stop_rx.recv_timeout(Duration::from_millis(10)) {
                    Ok(()) | Err(mpsc::RecvTimeoutError::Disconnected) => break,
                    Err(mpsc::RecvTimeoutError::Timeout) => {}
                }
            }
            let _ = audio_client.stop_stream();
            Ok((samples, sample_rate))
        })();

        if !ready_sent {
            if let Err(e) = &result {
                let _ = ready_tx.send(Err(e.clone()));
            }
        }
        result
    }

    fn run_streaming(
        ready_tx: mpsc::Sender<Result<(), String>>,
        stop_rx: mpsc::Receiver<()>,
        mut on_chunk: impl FnMut(Vec<f32>, u32) -> bool,
    ) -> Result<(), String> {
        let mut ready_sent = false;
        let result = (|| -> Result<(), String> {
            let enumerator = DeviceEnumerator::new()
                .map_err(|e| format!("初始化系统音频设备枚举失败: {e}"))?;
            let device = enumerator
                .get_default_device(Direction::Render)
                .map_err(|e| format!("找不到默认音频输出设备: {e}"))?;
            let mut audio_client = device
                .get_iaudioclient()
                .map_err(|e| format!("打开音频输出设备失败: {e}"))?;

            let format = audio_client
                .get_mixformat()
                .map_err(|e| format!("读取输出音频格式失败: {e}"))?;
            let sample_format = SampleFormat::detect(&format)?;
            let sample_rate = format.get_samplespersec();
            let channels = format.get_nchannels().max(1) as usize;
            let block_align = format.get_blockalign() as usize;
            let sample_bytes = sample_format.bytes_per_sample();
            if sample_rate == 0 || block_align < channels * sample_bytes {
                return Err("输出音频格式无效".to_string());
            }

            let mode = StreamMode::PollingShared {
                autoconvert: false,
                buffer_duration_hns: 2_000_000,
            };
            audio_client
                .initialize_client(&format, Direction::Capture, mode, None)
                .map_err(|e| format!("初始化系统输出收录失败: {e}"))?;

            let capture_client = audio_client
                .get_audiocaptureclient()
                .map_err(|e| format!("获取系统输出捕获接口失败: {e}"))?;
            let buffer_frames = audio_client
                .get_buffer_size()
                .map_err(|e| format!("读取系统音频缓冲区大小失败: {e}"))?;
            let mut buf = vec![0u8; buffer_frames as usize * block_align];

            audio_client
                .start_stream()
                .map_err(|e| format!("启动系统输出收录失败: {e}"))?;
            let _ = ready_tx.send(Ok(()));
            ready_sent = true;

            let mut stopped = false;
            loop {
                loop {
                    let next = capture_client
                        .get_next_packet_size()
                        .map_err(|e| format!("读取系统音频数据包失败: {e}"))?;
                    let Some(frames) = next else { break };
                    if frames == 0 {
                        break;
                    }
                    let (got, _info) = capture_client
                        .read_from_device(&mut buf)
                        .map_err(|e| format!("读取系统音频数据失败: {e}"))?;
                    let count = got as usize;
                    if count == 0 {
                        continue;
                    }
                    let samples = decode_samples(
                        &buf,
                        count,
                        block_align,
                        channels,
                        sample_bytes,
                        sample_format,
                    );
                    if !on_chunk(samples, sample_rate) {
                        stopped = true;
                        break;
                    }
                }
                if stopped {
                    break;
                }
                match stop_rx.recv_timeout(Duration::from_millis(10)) {
                    Ok(()) | Err(mpsc::RecvTimeoutError::Disconnected) => break,
                    Err(mpsc::RecvTimeoutError::Timeout) => {}
                }
            }
            let _ = audio_client.stop_stream();
            Ok(())
        })();

        if !ready_sent {
            if let Err(e) = &result {
                let _ = ready_tx.send(Err(e.clone()));
            }
        }
        result
    }

    pub fn start() -> Result<Capture, String> {
        let (ready_tx, ready_rx) = mpsc::channel::<Result<(), String>>();
        let (stop_tx, stop_rx) = mpsc::channel::<()>();

        let handle = std::thread::spawn(move || -> Result<(Vec<f32>, u32), String> {
            if let Err(e) = wasapi::initialize_mta().ok() {
                let msg = format!("初始化系统音频 COM 失败: {e}");
                let _ = ready_tx.send(Err(msg.clone()));
                return Err(msg);
            }
            let result = run_capture(ready_tx, stop_rx);
            unsafe {
                wasapi::deinitialize();
            }
            result
        });

        match ready_rx.recv_timeout(Duration::from_secs(10)) {
            Ok(Ok(())) => Ok(Capture { stop_tx, handle }),
            Ok(Err(e)) => {
                let _ = handle.join();
                Err(e)
            }
            Err(_) => Err("系统音频收录启动超时".to_string()),
        }
    }

    pub fn start_streaming(
        on_chunk: impl FnMut(Vec<f32>, u32) -> bool + Send + 'static,
    ) -> Result<super::StreamingCapture, String> {
        let (ready_tx, ready_rx) = mpsc::channel::<Result<(), String>>();
        let (stop_tx, stop_rx) = mpsc::channel::<()>();

        let handle = std::thread::spawn(move || {
            if let Err(e) = wasapi::initialize_mta().ok() {
                let msg = format!("初始化系统音频 COM 失败: {e}");
                let _ = ready_tx.send(Err(msg));
                return;
            }
            let _ = run_streaming(ready_tx, stop_rx, on_chunk);
            unsafe {
                wasapi::deinitialize();
            }
        });

        match ready_rx.recv_timeout(Duration::from_secs(10)) {
            Ok(Ok(())) => Ok(super::StreamingCapture::new(stop_tx, handle)),
            Ok(Err(e)) => {
                let _ = handle.join();
                Err(e)
            }
            Err(_) => Err("系统音频收录启动超时".to_string()),
        }
    }
}
