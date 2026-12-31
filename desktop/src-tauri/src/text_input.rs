//! Type text into the focused application at the current caret.
//!
//! macOS uses Quartz unicode keyboard events and needs the user's
//! Accessibility permission; Windows uses `SendInput` with unicode key events.

#[derive(Debug, PartialEq)]
enum Piece {
    Text(String),
    Enter,
    Tab,
}

fn pieces(text: &str) -> Vec<Piece> {
    fn flush(buf: &mut String, out: &mut Vec<Piece>) {
        if !buf.is_empty() {
            out.push(Piece::Text(std::mem::take(buf)));
        }
    }

    let mut out = Vec::new();
    let mut buf = String::new();
    for c in text.chars() {
        match c {
            '\r' => {}
            '\n' => {
                flush(&mut buf, &mut out);
                out.push(Piece::Enter);
            }
            '\t' => {
                flush(&mut buf, &mut out);
                out.push(Piece::Tab);
            }
            _ => buf.push(c),
        }
    }
    flush(&mut buf, &mut out);
    out
}

#[cfg(target_os = "macos")]
mod platform {
    use std::time::Duration;

    use core_foundation::base::TCFType;
    use core_foundation::boolean::CFBoolean;
    use core_foundation::dictionary::CFDictionary;
    use core_foundation::string::CFString;
    use core_graphics::event::{CGEvent, CGEventTapLocation};
    use core_graphics::event_source::{CGEventSource, CGEventSourceStateID};

    use super::{pieces, Piece};

    #[link(name = "ApplicationServices", kind = "framework")]
    extern "C" {
        fn AXIsProcessTrusted() -> bool;
        fn AXIsProcessTrustedWithOptions(
            options: core_foundation::dictionary::CFDictionaryRef,
        ) -> bool;
    }

    fn permission_message() -> String {
        let target = if crate::capture::is_bundled_app() {
            "Vox Flow"
        } else {
            "当前运行 Vox Flow 的终端或编辑器"
        };
        format!(
            "需要辅助功能权限才能写入光标：请在「系统设置 → 隐私与安全性 → 辅助功能」中允许{target}"
        )
    }

    /// Show the system Accessibility prompt when permission is still missing.
    pub fn prepare() -> Result<(), String> {
        if unsafe { AXIsProcessTrusted() } {
            return Ok(());
        }
        let key = CFString::new("AXTrustedCheckOptionPrompt");
        let options = CFDictionary::from_CFType_pairs(&[(key, CFBoolean::true_value())]);
        if unsafe { AXIsProcessTrustedWithOptions(options.as_concrete_TypeRef()) } {
            Ok(())
        } else {
            Err(permission_message())
        }
    }

    fn tap_key(source: &CGEventSource, keycode: u16) -> Result<(), String> {
        for key_down in [true, false] {
            let event = CGEvent::new_keyboard_event(source.clone(), keycode, key_down)
                .map_err(|_| "创建键盘事件失败".to_string())?;
            event.post(CGEventTapLocation::HID);
        }
        Ok(())
    }

    fn type_unicode(source: &CGEventSource, text: &str) -> Result<(), String> {
        // Keep each event's payload small and never split a surrogate pair.
        let chars: Vec<char> = text.chars().collect();
        for chunk in chars.chunks(20) {
            let text: String = chunk.iter().collect();
            for key_down in [true, false] {
                let event = CGEvent::new_keyboard_event(source.clone(), 0, key_down)
                    .map_err(|_| "创建键盘事件失败".to_string())?;
                event.set_string(&text);
                event.post(CGEventTapLocation::HID);
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        Ok(())
    }

    pub fn type_text(text: &str) -> Result<(), String> {
        if !unsafe { AXIsProcessTrusted() } {
            return Err(permission_message());
        }
        let source = CGEventSource::new(CGEventSourceStateID::CombinedSessionState)
            .map_err(|_| "创建键盘事件源失败".to_string())?;
        for piece in pieces(text) {
            match piece {
                Piece::Text(text) => type_unicode(&source, &text)?,
                Piece::Enter => tap_key(&source, 36)?,
                Piece::Tab => tap_key(&source, 48)?,
            }
        }
        Ok(())
    }
}

#[cfg(target_os = "windows")]
mod platform {
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
        SendInput, INPUT, INPUT_0, INPUT_KEYBOARD, KEYBDINPUT, KEYEVENTF_KEYUP, KEYEVENTF_UNICODE,
        VK_RETURN, VK_TAB,
    };

    use super::{pieces, Piece};

    /// Windows does not require an extra permission for synthetic input.
    pub fn prepare() -> Result<(), String> {
        Ok(())
    }

    fn key_input(vk: u16, scan: u16, flags: u32) -> INPUT {
        INPUT {
            r#type: INPUT_KEYBOARD,
            Anonymous: INPUT_0 {
                ki: KEYBDINPUT {
                    wVk: vk,
                    wScan: scan,
                    dwFlags: flags,
                    time: 0,
                    dwExtraInfo: 0,
                },
            },
        }
    }

    fn push_unicode_char(inputs: &mut Vec<INPUT>, c: char) {
        let mut buf = [0u16; 2];
        let units = c.encode_utf16(&mut buf);
        for &unit in units.iter() {
            inputs.push(key_input(0, unit, KEYEVENTF_UNICODE));
        }
        for &unit in units.iter().rev() {
            inputs.push(key_input(0, unit, KEYEVENTF_UNICODE | KEYEVENTF_KEYUP));
        }
    }

    fn push_virtual_key(inputs: &mut Vec<INPUT>, vk: u16) {
        inputs.push(key_input(vk, 0, 0));
        inputs.push(key_input(vk, 0, KEYEVENTF_KEYUP));
    }

    pub fn type_text(text: &str) -> Result<(), String> {
        let mut inputs = Vec::new();
        for piece in pieces(text) {
            match piece {
                Piece::Text(text) => {
                    for c in text.chars() {
                        push_unicode_char(&mut inputs, c);
                    }
                }
                Piece::Enter => push_virtual_key(&mut inputs, VK_RETURN),
                Piece::Tab => push_virtual_key(&mut inputs, VK_TAB),
            }
        }
        if inputs.is_empty() {
            return Ok(());
        }
        let sent = unsafe {
            SendInput(
                inputs.len() as u32,
                inputs.as_ptr(),
                std::mem::size_of::<INPUT>() as i32,
            )
        };
        if sent as usize == inputs.len() {
            Ok(())
        } else {
            Err(format!(
                "写入光标失败：系统只接受了 {sent}/{} 个键盘事件",
                inputs.len()
            ))
        }
    }
}

#[cfg(not(any(target_os = "macos", target_os = "windows")))]
mod platform {
    pub fn prepare() -> Result<(), String> {
        Err("当前系统暂不支持写入光标".to_string())
    }

    pub fn type_text(_text: &str) -> Result<(), String> {
        Err("当前系统暂不支持写入光标".to_string())
    }
}

/// Ask for the OS permission needed to type into other applications.
#[tauri::command]
pub fn prepare_text_input() -> Result<(), String> {
    platform::prepare()
}

/// Type `text` into whichever application currently owns the caret.
#[tauri::command(async)]
pub fn type_text_at_cursor(text: String) -> Result<(), String> {
    platform::type_text(&text)
}

#[cfg(test)]
mod tests {
    use super::{pieces, Piece};

    #[test]
    fn splits_lines_and_tabs_without_losing_text() {
        assert_eq!(
            pieces("你好\nworld\t!"),
            vec![
                Piece::Text("你好".to_string()),
                Piece::Enter,
                Piece::Text("world".to_string()),
                Piece::Tab,
                Piece::Text("!".to_string()),
            ]
        );
        assert_eq!(
            pieces("  hello\r\n"),
            vec![Piece::Text("  hello".to_string()), Piece::Enter,]
        );
        assert!(pieces("").is_empty());
    }
}
