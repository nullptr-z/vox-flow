// Prevents additional console window on Windows in release, DO NOT REMOVE!!
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod audio_cmds;
mod capture;
mod clone;
mod continuous;
mod corpus;
mod correct;
mod diag;
mod eval_cli;
mod hotwords;
mod itn;
mod loudness;
mod mobile;
mod model_cmds;
mod models;
mod onnx;
mod paraformer;
mod piper;
mod piper_store;
mod player;
mod punctuation;
mod qwen3_asr;
mod qwen3_asr_store;
mod qwen3tts;
mod recent;
mod recorder;
mod resample;
mod sensevoice;
mod settings;
mod state;
mod stt;
mod text_input;
mod tts;
mod ui_cmds;
mod zh_lm;
mod zipvoice;

use tauri::menu::{Menu, MenuItem, PredefinedMenuItem};
use tauri::tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent};
use tauri::{AppHandle, Emitter, Manager, WindowEvent};
use tauri_plugin_global_shortcut::ShortcutState;

use audio_cmds::*;
use model_cmds::*;
use state::AppState;
use text_input::*;
use ui_cmds::*;

fn main() {
    let cli_args: Vec<String> = std::env::args().skip(1).collect();
    if cli_args.iter().any(|a| a == "--eval-correct") {
        std::process::exit(eval_cli::run(&cli_args));
    }

    let app = tauri::Builder::default()
        .plugin(
            tauri_plugin_global_shortcut::Builder::new()
                .with_handler(|app: &AppHandle, shortcut, event| {
                    let state = app.state::<AppState>();
                    let is_send = state
                        .send_shortcut
                        .lock()
                        .map(|g| g.as_ref() == Some(shortcut))
                        .unwrap_or(false);
                    if is_send {
                        if event.state == ShortcutState::Pressed {
                            let _ = app.emit("send-hotkey", ());
                        }
                        return;
                    }
                    let is_record = state
                        .record_shortcut
                        .lock()
                        .map(|g| g.as_ref() == Some(shortcut))
                        .unwrap_or(false);
                    if !is_record {
                        return;
                    }
                    match event.state {
                        ShortcutState::Pressed => {
                            let _ = app.emit("hotkey-down", ());
                        }
                        ShortcutState::Released => {
                            let _ = app.emit("hotkey-up", ());
                        }
                    }
                })
                .build(),
        )
        .manage(AppState::default())
        .setup(|app| {
            let handle = app.handle().clone();
            if let Ok(dir) = handle.path().app_config_dir() {
                diag::init(dir.join("voxflow.log"));
            }
            piper::configure_espeak_data(&handle);
            let loaded = settings::load(&handle);
            {
                let state = app.state::<AppState>();
                if let Ok(mut guard) = state.settings.lock() {
                    *guard = loaded.clone();
                };
            }

            if loaded.mobile_mic {
                if let Err(e) = mobile::start(&handle) {
                    eprintln!("启动手机麦克风服务失败: {e}");
                }
            }

            {
                let state = app.state::<AppState>();
                if let Err(e) = audio_cmds::register_shortcuts(&handle, &state, &loaded, None) {
                    eprintln!("注册全局快捷键失败: {e}");
                }
            }

            let show_item = MenuItem::with_id(app, "show", "显示窗口", true, None::<&str>)?;
            let toggle_item =
                MenuItem::with_id(app, "toggle", "开始 / 停止录音", true, None::<&str>)?;
            let quit_item = MenuItem::with_id(app, "quit", "退出", true, None::<&str>)?;
            let menu = Menu::with_items(
                app,
                &[
                    &show_item,
                    &toggle_item,
                    &PredefinedMenuItem::separator(app)?,
                    &quit_item,
                ],
            )?;

            let icon = app
                .default_window_icon()
                .cloned()
                .expect("missing default window icon");

            TrayIconBuilder::with_id("main-tray")
                .icon(icon)
                .tooltip("Vox Flow")
                .menu(&menu)
                .show_menu_on_left_click(false)
                .on_menu_event(|app, event| match event.id.as_ref() {
                    "show" => show_main_window(app.clone()),
                    "toggle" => {
                        let _ = app.emit("toggle-recording", ());
                    }
                    "quit" => app.exit(0),
                    _ => {}
                })
                .on_tray_icon_event(|tray, event| {
                    if let TrayIconEvent::Click {
                        button: MouseButton::Left,
                        button_state: MouseButtonState::Up,
                        ..
                    } = event
                    {
                        show_main_window(tray.app_handle().clone());
                    }
                })
                .build(app)?;

            if let Some(win) = app.get_webview_window("floating") {
                // Follow the user across macOS Spaces / virtual desktops, without
                // activating the app (which would switch to the main window's Space).
                #[cfg(target_os = "macos")]
                make_floating_nonactivating(&win);
                let _ = win.set_visible_on_all_workspaces(true);
                let _ = win.set_focusable(false);
                let move_app = handle.clone();
                win.on_window_event(move |event| {
                    if matches!(event, WindowEvent::Moved(_)) {
                        schedule_floating_position_save(move_app.clone());
                    }
                });
                if loaded.floating {
                    restore_or_position_floating(&handle);
                    let _ = win.show();
                } else {
                    let _ = win.hide();
                }
            }
            Ok(())
        })
        .on_window_event(|window, event| {
            if let WindowEvent::CloseRequested { api, .. } = event {
                // 后台常驻：关闭窗口只隐藏，退出请用托盘菜单
                api.prevent_close();
                let _ = window.hide();
            }
        })
        .invoke_handler(tauri::generate_handler![
            pick_audio,
            get_settings,
            save_settings,
            clear_recent_hotwords,
            get_status,
            list_output_devices,
            list_input_devices,
            default_input_device_name,
            show_main_window,
            save_floating_position,
            set_settings_window,
            set_correction_window,
            toggle_recording,
            start_recording,
            stop_recording,
            cancel_transcription,
            start_continuous,
            stop_continuous,
            transcribe,
            copy_to_clipboard,
            prepare_text_input,
            type_text_at_cursor,
            synthesize,
            play_audio,
            stop_audio,
            reveal_output,
            list_voices,
            enroll_voice,
            update_voice_reference_text,
            list_clone_voices,
            delete_clone_voice,
            pick_piper_model,
            list_piper_models,
            list_piper_presets,
            install_piper_model,
            download_piper_preset,
            delete_piper_model,
            list_model_files,
            download_model_files,
            system_capture_available,
            start_corpus_recording,
            stop_corpus_recording,
            get_corpus_status,
            list_corpus_files,
            delete_corpus_file,
            enroll_voice_from_corpus,
            preview_reference_text,
            open_corpus_dir,
            open_voices_dir,
            mobile_status,
            mobile_qr
        ])
        .build(tauri::generate_context!())
        .expect("error while building tauri application");

    app.run(|app_handle, event| {
        #[cfg(target_os = "macos")]
        if let tauri::RunEvent::Reopen { .. } = event {
            show_main_window(app_handle.clone());
        }
        #[cfg(not(target_os = "macos"))]
        let _ = (app_handle, event);
    });
}
