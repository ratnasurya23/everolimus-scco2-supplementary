#!/usr/bin/env bash
# Runs the ML pipeline. XGBoost and LightGBM need the OpenMP runtime (libomp).
# If Homebrew's libomp is not installed (`brew install libomp`), we borrow the copy
# that ships inside scikit-learn's wheel.
#
# Usage:   PYTHON=/path/to/python ./run.sh            (full run)
#          PYTHON=/path/to/python ./run.sh --fast     (quick smoke test, few tuning trials)
#          PYTHON=/path/to/python ./run.sh --retune   (ignore cached hyperparameters)
set -euo pipefail
PY="${PYTHON:-python3}"
HERE="$(cd "$(dirname "$0")" && pwd)"
if [ ! -f /opt/homebrew/opt/libomp/lib/libomp.dylib ] && [ ! -f /usr/local/opt/libomp/lib/libomp.dylib ]; then
  SKL_DYLIBS="$("$PY" -c 'import sklearn, os; print(os.path.join(os.path.dirname(sklearn.__file__), ".dylibs"))')"
  export DYLD_FALLBACK_LIBRARY_PATH="${SKL_DYLIBS}:${DYLD_FALLBACK_LIBRARY_PATH:-}"
fi
"$PY" "$HERE/run_ml.py" "$@"
