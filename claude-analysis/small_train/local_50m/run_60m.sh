#!/bin/bash
# Continue the 50M checkpoint, retaining its optimiser and training data stream.
set -euo pipefail
root="$(cd "$(dirname "$0")" && pwd)"
exec /bin/bash "$root/run_50m.sh" --continue-50m "$@"
