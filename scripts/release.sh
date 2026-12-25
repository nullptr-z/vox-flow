#!/usr/bin/env bash
# 全自动发布脚本：提交当前改动 → 升级版本号 → 打 tag → 推送 GitHub。
# 推送 tag 后，GitHub Actions 会构建 Windows 安装包和 macOS 通用 DMG，并自动创建 Release。
#
# 用法:
#   scripts/release.sh                 # patch 版本 +1（0.1.13 -> 0.1.14）
#   scripts/release.sh 0.2.0           # 指定版本号
#   scripts/release.sh minor           # 升级 minor（0.1.13 -> 0.2.0）
#   scripts/release.sh -m "说明"       # 同时指定未提交改动的 commit 说明
set -euo pipefail

usage() {
  cat <<'EOF'
用法: scripts/release.sh [版本号|patch|minor|major] [选项]

不传版本时自动把 patch 版本 +1（如 0.1.13 -> 0.1.14）。
工作区有未提交改动时会自动提交为一个 commit，再提交版本号升级 commit 并打 tag。

选项:
  -m, --message <说明>   工作区有未提交改动时使用的 commit 说明（默认: Prepare v<版本>）
      --skip-checks      跳过本地检查（node --check、cargo check --tests）
      --dry-run          只打印将要执行的操作，不修改文件、不提交、不推送
      --allow-branch     允许从非 main 分支发布
  -h, --help             显示帮助
EOF
}

VERSION_ARG=""
MESSAGE=""
SKIP_CHECKS=0
DRY_RUN=0
ALLOW_BRANCH=0

while [ $# -gt 0 ]; do
  case "$1" in
    -h|--help)
      usage
      exit 0
      ;;
    -m|--message)
      [ $# -ge 2 ] || { echo "错误: $1 需要一个参数" >&2; exit 1; }
      MESSAGE="$2"
      shift 2
      ;;
    --skip-checks)
      SKIP_CHECKS=1
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --allow-branch)
      ALLOW_BRANCH=1
      shift
      ;;
    -*)
      echo "错误: 未知选项 $1" >&2
      usage >&2
      exit 1
      ;;
    *)
      if [ -n "$VERSION_ARG" ]; then
        echo "错误: 只能指定一个版本号" >&2
        exit 1
      fi
      VERSION_ARG="$1"
      shift
      ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT"

die() { echo "错误: $*" >&2; exit 1; }
step() { echo "• $*"; }
run() {
  if [ "$DRY_RUN" -eq 1 ]; then
    echo "[dry-run] $*"
  else
    "$@"
  fi
}

command -v git >/dev/null 2>&1 || die "找不到 git"
command -v python3 >/dev/null 2>&1 || die "找不到 python3"
git rev-parse --is-inside-work-tree >/dev/null 2>&1 || die "当前目录不是 git 仓库"
git remote get-url origin >/dev/null 2>&1 || die "找不到 origin 远端"

BRANCH="$(git rev-parse --abbrev-ref HEAD)"
if [ "$BRANCH" != "main" ] && [ "$ALLOW_BRANCH" -eq 0 ]; then
  die "当前分支是 ${BRANCH}，请切到 main 后再发布（或加 --allow-branch）"
fi

git fetch origin "$BRANCH" --quiet
if git rev-parse --verify "refs/remotes/origin/$BRANCH" >/dev/null 2>&1; then
  BEHIND="$(git rev-list --count "HEAD..origin/$BRANCH")"
  if [ "$BEHIND" -gt 0 ]; then
    die "本地 $BRANCH 落后 origin/$BRANCH $BEHIND 个提交，请先 git pull --ff-only"
  fi
fi

CURRENT="$(python3 - <<'PY'
import json
print(json.load(open("desktop/src-tauri/tauri.conf.json", encoding="utf-8"))["version"])
PY
)"

NEW="$(python3 - "$CURRENT" "$VERSION_ARG" <<'PY'
import re, sys

current, arg = sys.argv[1], sys.argv[2]
m = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)", current)
if not m:
    sys.exit(f"当前版本号无法解析: {current}")
major, minor, patch = map(int, m.groups())

if arg in ("", "patch"):
    patch += 1
elif arg == "minor":
    minor += 1
    patch = 0
elif arg == "major":
    major += 1
    minor = 0
    patch = 0
elif re.fullmatch(r"\d+\.\d+\.\d+", arg):
    major, minor, patch = map(int, arg.split("."))
else:
    sys.exit(f"无效的版本号/参数: {arg}（应为 x.y.z、patch、minor 或 major）")

print(f"{major}.{minor}.{patch}")
PY
)" || exit 1

[ "$NEW" != "$CURRENT" ] || die "版本号没有变化（当前已是 ${CURRENT}）"
TAG="v$NEW"

if git rev-parse -q --verify "refs/tags/$TAG" >/dev/null; then
  die "本地已存在标签 $TAG"
fi
if git ls-remote --exit-code --tags origin "refs/tags/$TAG" >/dev/null 2>&1; then
  die "远端已存在标签 $TAG"
fi

echo "版本: ${CURRENT} -> ${NEW}（标签 ${TAG}）"

if [ "$SKIP_CHECKS" -eq 0 ] && [ "$DRY_RUN" -eq 0 ]; then
  step "运行本地检查（加 --skip-checks 可跳过）"
  command -v node >/dev/null 2>&1 || die "找不到 node"
  command -v cargo >/dev/null 2>&1 || die "找不到 cargo"
  for f in desktop/ui/core.js desktop/ui/settings.js desktop/ui/app.js; do
    node --check "$f"
  done
  (cd desktop/src-tauri && cargo check --tests --quiet)
  echo "  检查通过"
elif [ "$SKIP_CHECKS" -eq 0 ]; then
  echo "[dry-run] 跳过本地检查"
fi

if [ -n "$(git status --porcelain)" ]; then
  COMMIT_MSG="${MESSAGE:-Prepare $TAG}"
  step "检测到未提交改动，将自动提交为: $COMMIT_MSG"
  git status --short
  if [ "$DRY_RUN" -eq 0 ]; then
    git add -A
    git commit -m "$COMMIT_MSG"
  fi
else
  step "工作区干净，无需额外提交"
fi

step "更新版本号文件为 $NEW"
if [ "$DRY_RUN" -eq 0 ]; then
  python3 - "$CURRENT" "$NEW" <<'PY'
import re, sys
from pathlib import Path

old, new = sys.argv[1], sys.argv[2]

def replace_once(path, pattern, replacement, min_count=1, max_count=1):
    p = Path(path)
    s = p.read_text(encoding="utf-8")
    rx = re.compile(pattern, re.MULTILINE)
    found = len(rx.findall(s))
    if not (min_count <= found <= max_count):
        raise SystemExit(f"{path}: 匹配 {pattern!r} 次数为 {found}，预期 {min_count}..{max_count}")
    return p, rx.sub(replacement, s)

old_esc = re.escape(old)
changes = [
    replace_once("desktop/package.json", rf'^(\s*"version":\s*"){old_esc}(")', rf"\g<1>{new}\g<2>"),
    replace_once("desktop/package-lock.json", rf'^(\s*"version":\s*"){old_esc}(")', rf"\g<1>{new}\g<2>", 2, 2),
    replace_once("desktop/src-tauri/Cargo.toml", rf'^version = "{old_esc}"', f'version = "{new}"'),
    replace_once(
        "desktop/src-tauri/Cargo.lock",
        rf'^(name = "vox-flow-desktop"\nversion = "){old_esc}(")',
        rf"\g<1>{new}\g<2>",
    ),
    replace_once("desktop/src-tauri/tauri.conf.json", rf'^(\s*"version":\s*"){old_esc}(")', rf"\g<1>{new}\g<2>"),
]

# 所有文件校验通过后再统一写入，避免中途失败留下半套版本号。
for p, content in changes:
    p.write_text(content, encoding="utf-8")
PY
else
  echo "[dry-run] 更新 desktop/package.json、desktop/package-lock.json、desktop/src-tauri/Cargo.toml、desktop/src-tauri/Cargo.lock、desktop/src-tauri/tauri.conf.json -> $NEW"
fi

step "提交并打标签 $TAG"
run git add desktop/package.json desktop/package-lock.json desktop/src-tauri/Cargo.toml desktop/src-tauri/Cargo.lock desktop/src-tauri/tauri.conf.json
run git commit -m "Release $TAG"
run git tag "$TAG"

step "推送到 origin"
run git push origin "$BRANCH"
run git push origin "$TAG"

REMOTE_URL="$(git remote get-url origin)"
SLUG="$(printf '%s' "$REMOTE_URL" | sed -E 's#^git@github.com:##; s#^https://github.com/##; s#\.git$##')"
echo
echo "完成！GitHub Actions 会自动构建 Windows 安装包和 macOS DMG 并创建 Release："
echo "  Actions:  https://github.com/$SLUG/actions"
echo "  Release:  https://github.com/$SLUG/releases/tag/$TAG"
