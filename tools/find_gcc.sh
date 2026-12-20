#!/usr/bin/env bash
# Print a GCC that can build OpenMP code: `gcc` when it is GCC, otherwise the
# newest `gcc-N` on PATH. On macOS `gcc` is Apple clang, so this finds
# Homebrew's versioned GCC instead.
set -euo pipefail
works() {
    "$1" --version 2>/dev/null | head -n 1 | grep -qiE 'clang|apple' && return 1
    printf 'int main(void) { return 0; }\n' |
        "$1" -fopenmp -x c - -o /dev/null >/dev/null 2>&1
}
if command -v gcc >/dev/null 2>&1 && works gcc; then
    echo gcc
    exit 0
fi
best="" best_major=-1
IFS=: read -r -a dirs <<< "${PATH:-}"
for dir in "${dirs[@]}"; do
    for candidate in "$dir"/gcc-[0-9]*; do
        name=$(basename "$candidate")
        [[ -x "$candidate" && "$name" =~ ^gcc-([0-9]+)$ ]] || continue
        major=${BASH_REMATCH[1]}
        (( major > best_major )) && works "$candidate" && { best=$name; best_major=$major; }
    done
done
[[ -n "$best" ]] || { echo "find_gcc.sh: no GCC with OpenMP found; install GCC or set CC" >&2; exit 1; }
echo "$best"
