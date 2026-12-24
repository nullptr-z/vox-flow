#!/usr/bin/env python3
"""Patch espeak-rs-sys compat headers so MSVC can compile espeak-ng.

Run after `cargo fetch` in CI. MSVC does not define __has_include_next, and its
endian.h branch relies on htons/htonl without including winsock headers.
"""

import os
import sys
from pathlib import Path


def find_crate() -> Path:
    cargo_home = Path(os.environ.get("CARGO_HOME") or (Path.home() / ".cargo"))
    src = cargo_home / "registry" / "src"
    matches = sorted(src.glob("*/espeak-rs-sys-0.2.0"))
    if not matches:
        sys.exit(f"espeak-rs-sys-0.2.0 not found under {src}; run `cargo fetch` first")
    return matches[0]


def patch(path: Path, replacements: list[tuple[str, str]]) -> None:
    text = path.read_text(encoding="utf-8")
    for old, new in replacements:
        if old not in text:
            sys.exit(f"pattern not found in {path}: {old!r}")
        text = text.replace(old, new, 1)
    path.write_text(text, encoding="utf-8")
    print(f"patched {path}")


def main() -> None:
    compat = find_crate() / "espeak-ng" / "src" / "include" / "compat"

    patch(
        compat / "endian.h",
        [
            (
                "#if __has_include_next(<endian.h>)",
                "#if defined(__has_include_next) && __has_include_next(<endian.h>)",
            ),
            (
                "#elif __has_include(<sys/endian.h>)",
                "#elif defined(__has_include) && __has_include(<sys/endian.h>)",
            ),
            (
                "#elif defined(_WIN16) || defined(_WIN32) || defined(_WIN64)",
                """#elif defined(_MSC_VER)
#	include <stdlib.h>
#	define htobe16(x) _byteswap_ushort((unsigned short)(x))
#	define htole16(x) (x)
#	define be16toh(x) _byteswap_ushort((unsigned short)(x))
#	define le16toh(x) (x)
#	define htobe32(x) _byteswap_ulong((unsigned long)(x))
#	define htole32(x) (x)
#	define be32toh(x) _byteswap_ulong((unsigned long)(x))
#	define le32toh(x) (x)
#	define htobe64(x) _byteswap_uint64((unsigned long long)(x))
#	define htole64(x) (x)
#	define be64toh(x) _byteswap_uint64((unsigned long long)(x))
#	define le64toh(x) (x)
#	define __BYTE_ORDER    1234
#	define __BIG_ENDIAN    4321
#	define __LITTLE_ENDIAN 1234
#	define __PDP_ENDIAN    3412
#elif defined(_WIN16) || defined(_WIN32) || defined(_WIN64)""",
            ),
        ],
    )

    patch(
        compat / "unistd.h",
        [
            (
                "#if __has_include_next(<unistd.h>)",
                "#if defined(__has_include_next) && __has_include_next(<unistd.h>)",
            ),
        ],
    )

    patch(
        compat / "getopt.h",
        [
            (
                "#if __has_include_next(<getopt.h>)",
                "#if defined(__has_include_next) && __has_include_next(<getopt.h>)",
            ),
        ],
    )


if __name__ == "__main__":
    main()
