#!/usr/bin/env python3
"""Patch whisper-rs-sys' Vulkan shader headers for newer glslc (shaderc).

Run after `cargo fetch` in CI. `rte.glsl` injects an OpExecutionMode
RoundingModeRTE via GL_EXT_spirv_intrinsics when RTE16=1. Several shaders pull
it in twice: copy_to_quant.comp (SET_ROWS + RTE16) includes rte.glsl directly
and via generic_binary_head.glsl, and rope_head.glsl includes it directly and
via rope_params.glsl. Older glslc tolerated the duplicate; glslc in recent
Vulkan SDKs fails with:

  shaderc : internal error : compilation succeeded but failed to optimize:
  RoundingModeRTE execution mode must not be specified multiple times for the
  same entry point and operands

Add an include guard so the intrinsic is emitted once.
"""

import os
import sys
from pathlib import Path

GUARD_BEGIN = "#ifndef VOX_FLOW_RTE_GLSL_INCLUDED\n#define VOX_FLOW_RTE_GLSL_INCLUDED\n"
GUARD_END = "\n#endif // VOX_FLOW_RTE_GLSL_INCLUDED\n"


def find_crate() -> Path:
    cargo_home = Path(os.environ.get("CARGO_HOME") or (Path.home() / ".cargo"))
    src = cargo_home / "registry" / "src"
    matches = sorted(src.glob("*/whisper-rs-sys-0.15.0"))
    if not matches:
        sys.exit(f"whisper-rs-sys-0.15.0 not found under {src}; run `cargo fetch` first")
    return matches[0]


def main() -> None:
    rte = (
        find_crate()
        / "whisper.cpp"
        / "ggml"
        / "src"
        / "ggml-vulkan"
        / "vulkan-shaders"
        / "rte.glsl"
    )
    text = rte.read_text(encoding="utf-8")
    if "VOX_FLOW_RTE_GLSL_INCLUDED" in text:
        print(f"already patched {rte}")
        return
    rte.write_text(GUARD_BEGIN + text + GUARD_END, encoding="utf-8")
    print(f"patched {rte}")


if __name__ == "__main__":
    main()
