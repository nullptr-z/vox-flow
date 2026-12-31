# Vox Flow local patch

Upstream: `sherpa-onnx-sys 2.0.4` from crates.io (Apache-2.0).

`build.rs` omits `onnxruntime` from `SHERPA_ONNX_STATIC_LIBS`. The application
already links ONNX Runtime through `ort-sys`; linking the copy bundled in the
sherpa-onnx archive as well causes duplicate-symbol linker errors on Windows and
symbol interposition on macOS/Linux. All sherpa-onnx-specific static libraries
are still linked from the official prebuilt archive.

Other than that, the only source change is the Windows runtime variant below.

## Windows runtime variant

Windows static builds use sherpa-onnx's `static-MD-Release` archives instead of
the crate's upstream `static-MT-Release` defaults. The rest of the app, including
`whisper-rs-sys`, links the dynamic MSVC runtime (`/MD`); mixing in sherpa's
`/MT` archives causes `LNK2005` and `LNK2038` errors at link time.