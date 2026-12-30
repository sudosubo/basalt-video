#!/usr/bin/env bash
# Commit gate for basalt-video: enforces branch, weight/size exclusions,
# path/placeholder hygiene, platform boundary, and optional build/test checks.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

fail() {
  echo "HYGIENE FAIL: $*" >&2
  exit 1
}

# 1. Active branch must not be main or master (must be feat/magi2-m1 or non-default feature branch)
BRANCH="$(git rev-parse --abbrev-ref HEAD)"
if [[ "$BRANCH" == "main" || "$BRANCH" == "master" ]]; then
  fail "refusing commit on protected branch '$BRANCH' (expected feat/magi2-m1)"
fi
if [[ "$BRANCH" != "feat/magi2-m1" ]]; then
  fail "unexpected branch '$BRANCH' (expected feat/magi2-m1)"
fi

# 2. Check staged and untracked files for forbidden weight extensions or > 2 MiB size
MAX_BYTES=$((2 * 1024 * 1024))
while IFS= read -r -d "" f; do
  [[ -e "$f" ]] || continue
  case "$f" in
    *.safetensors|*.basalt|*.pth|*.pyt|*.bin|*.gguf)
      fail "forbidden weight/binary file in repo tree: $f"
      ;;
  esac
  sz="$(stat -c %s "$f" 2>/dev/null || wc -c < "$f")"
  if (( sz > MAX_BYTES )); then
    fail "file exceeds 2 MiB limit ($sz bytes): $f"
  fi
done < <(
  {
    git diff --cached --name-only -z --diff-filter=ACMR
    git ls-files --others --exclude-standard -z
  }
)

# 3. Check staged diff (added lines) for hardcoded /home/ or /Users/ paths or TODO/FIXME
ADDED_DIFF="$(git diff --cached -U0 -- . ":(exclude)tools/check_repo_hygiene.sh" | grep -E "^\+" | grep -vE "^\+\+\+" || true)"
if [[ -n "$ADDED_DIFF" ]]; then
  if echo "$ADDED_DIFF" | grep -qE "(/home/|/Users/)"; then
    echo "$ADDED_DIFF" | grep -E "(/home/|/Users/)" >&2
    fail "staged diff contains hardcoded /home/ or /Users/ path"
  fi
  if echo "$ADDED_DIFF" | grep -qE "\b(TODO|FIXME)\b"; then
    echo "$ADDED_DIFF" | grep -E "\b(TODO|FIXME)\b" >&2
    fail "staged diff contains TODO/FIXME placeholder"
  fi
fi

# 4. Upstream platform boundary and repo boundary checks
if [[ -x tools/check_platform_boundary.sh ]]; then
  ./tools/check_platform_boundary.sh
fi
if [[ -x tools/check_cu_includes.sh ]]; then
  ./tools/check_cu_includes.sh
fi
if [[ -x tools/check_stderr_logging.sh ]]; then
  ./tools/check_stderr_logging.sh
fi
if [[ -x tools/check_model_layering.sh ]]; then
  ./tools/check_model_layering.sh
fi

# 5. Check git status --porcelain for stray build artifacts inside tracked/untracked tree
STRAY="$(git status --porcelain | grep -E "\.(o|a|so|obj|dll|exe)$|(^|[[:space:]])(build[^/]*/|CMakeFiles/|CMakeCache\.txt)" || true)"
if [[ -n "$STRAY" ]]; then
  echo "$STRAY" >&2
  fail "stray build artifacts visible in git status"
fi

# 6. If CMake build directory is configured and BASALT_HYGIENE_TEST=1 (or --test passed), verify phase targets
if [[ "${1:-}" == "--test" || "${BASALT_HYGIENE_TEST:-0}" == "1" ]]; then
  BUILD_DIR="${BASALT_BUILD_DIR:-build}"
  if [[ ! -f "$BUILD_DIR/CMakeCache.txt" ]]; then
    fail "CMake build dir '$BUILD_DIR' is not configured"
  fi
  if [[ -n "${BASALT_HYGIENE_TARGETS:-}" ]]; then
    # shellcheck disable=SC2086
    cmake --build "$BUILD_DIR" --target $BASALT_HYGIENE_TARGETS
  fi
  if [[ -n "${BASALT_HYGIENE_CTEST_REGEX:-}" ]]; then
    ctest --test-dir "$BUILD_DIR" --output-on-failure -R "$BASALT_HYGIENE_CTEST_REGEX"
  fi
fi

echo "repo hygiene: ok (branch=$BRANCH)"
