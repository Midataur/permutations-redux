#!/bin/bash
# bash run_50m.sh [--smoke] [--device cpu]
set -euo pipefail

code="$(cd "$(dirname "$0")" && pwd)"
envdir="$HOME/.venvs/permutations-redux-50m"
if [[ ! -f "$code/train_50m.py" ]]; then
    echo "Cannot locate the trainer in $code." >&2
    exit 1
fi

# Prefer a working environment. Install only in the dedicated 50M environment.
if [[ -n "${PERM_PYTHON:-}" && ! -x "$PERM_PYTHON" ]]; then
    echo "PERM_PYTHON must point to an executable Python interpreter." >&2
    exit 1
fi
python_bin=""
base_python=""
for candidate in "${PERM_PYTHON:-}" "$envdir/bin/python" "${VIRTUAL_ENV:-}/bin/python" \
        "$(command -v python3.12 || true)" "/Library/Frameworks/Python.framework/Versions/3.12/bin/python3.12" \
        /opt/homebrew/bin/python3 "$(command -v python3 || true)"; do
    [[ -x "$candidate" ]] || continue
    if ! "$candidate" -B -c 'import sys; sys.exit(sys.version_info < (3, 10))' >/dev/null 2>&1; then
        if [[ -n "${PERM_PYTHON:-}" ]]; then break; fi
        continue
    fi
    if [[ -z "$base_python" ]]; then base_python="$candidate"; fi
    if "$candidate" -B -c 'import numpy, torch
assert tuple(int(x) for x in torch.__version__.split(".")[:2]) >= (2, 4)
torch.from_numpy(numpy.zeros(1, dtype=numpy.int64))' >/dev/null 2>&1; then
        python_bin="$candidate"
        break
    fi
    if [[ -n "${PERM_PYTHON:-}" ]]; then break; fi
done

if [[ -z "$python_bin" ]]; then
    if [[ -z "$base_python" ]]; then
        echo 'No working Python 3.10+ found. Install Python 3.12 or set PERM_PYTHON to its executable path.' >&2
        exit 1
    fi
    echo "Preparing the isolated training environment in $envdir"
    if [[ ! -x "$envdir/bin/python" ]]; then
        "$base_python" -m venv "$envdir"
    fi
    python_bin="$envdir/bin/python"
    "$python_bin" -m pip install --only-binary=:all: -r "$code/requirements.txt"
fi

echo "Using $python_bin"
# Keep macOS awake until Python exits. The terminal still owns the foreground job.
if [[ -x /usr/bin/caffeinate ]]; then
    /usr/bin/caffeinate -i -w "$$" &
fi
exec "$python_bin" -B -u "$code/train_50m.py" "$@"
