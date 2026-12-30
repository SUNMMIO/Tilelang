#!/usr/bin/env bash
# Run inside the SunMMIO job container.
set -euo pipefail

# Publish a download only after verification. Concurrent jobs can use the same pin.
cached_file() (
    local file=$1 sha256=$2 url=$3
    local cached="/ci-cache/bootstrap/$file" source
    if [[ -f "$cached" ]]; then
        echo "Using cached $file"
        source="$cached"
    else
        echo "Downloading $file"
        mkdir -p /ci-cache/bootstrap
        source=$(mktemp /ci-cache/bootstrap/.download.XXXXXXXX)
        trap 'rm -f "$source"' EXIT
        curl -fsSL --retry 3 --retry-all-errors --connect-timeout 10 \
            --max-time "$UV_HTTP_TIMEOUT" --speed-limit 1024 --speed-time 30 \
            "$url" -o "$source"
    fi
    echo "$sha256  $source" | sha256sum -c -
    if [[ "$source" != "$cached" ]]; then
        chmod 0644 "$source"
        mv -fT "$source" "$cached"
    fi
)

install_uv() {
    local version=0.14.0
    local file="uv-${version}-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl"
    cached_file "$file" db600d1278ae358b79cad74f956e1e147a9d234303dbf67c2749bb9f0446bb66 \
        "https://files.pythonhosted.org/packages/82/2e/71128f4d8235d7d82560f0c9ab305f26880a2122e4402f464dff7aae14f1/$file"
    python3.12 -m zipfile -e "/ci-cache/bootstrap/$file" /tmp/uv-offline
    install -m 0755 "/tmp/uv-offline/uv-${version}.data/scripts/"{uv,uvx} /usr/local/bin/
    uv --version
}

install_tidy_script() {
    # Match the clang-tidy release pinned by requirements-lint.txt.
    local version=21.1.6
    local file="run-clang-tidy-$version.py"
    cached_file "$file" 2b2bacf525daba5ab183f98fdbd0f21df8bb421e15d938b2245180944186fc73 \
        "https://raw.githubusercontent.com/llvm/llvm-project/llvmorg-$version/clang-tools-extra/clang-tidy/tool/run-clang-tidy.py"
    install -m 0644 "/ci-cache/bootstrap/$file" "$RUN_CLANG_TIDY_SCRIPT"
}

install_python_deps() (
    local status=0 log
    log=$(mktemp)
    trap 'rm -f "$log"' EXIT
    uv pip install --offline "$@" 2>&1 | tee "$log" || status=$?
    if (( status != 0 )); then
        # A failed compiler invocation must not trigger a second wheel build.
        if ! grep -Eiq 'network (connectivity )?(is|was) disabled|not found in the cache|offline mode' "$log"; then
            return "$status"
        fi
        echo "Offline dependencies incomplete, retrying with the configured index"
        uv pip install "$@"
    fi
)

case "${1:-}" in
    uv) install_uv ;;
    tidy) install_tidy_script ;;
    pip) shift; install_python_deps "$@" ;;
    *) echo "Usage: $0 uv | tidy | pip INSTALL_ARGS..." >&2; exit 2 ;;
esac
