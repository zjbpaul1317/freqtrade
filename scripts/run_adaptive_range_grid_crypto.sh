#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

CONFIG_PATH="${CONFIG_PATH:-${REPO_DIR}/user_data/config_adaptive_range_grid_crypto_binance.json}"
STRATEGY_NAME="${STRATEGY_NAME:-AdaptiveRangeGridCrypto}"
TIMEFRAME="${TIMEFRAME:-4h}"
TIMERANGE="${TIMERANGE:-${1:-20220101-}}"
DATA_FORMAT="${DATA_FORMAT:-feather}"
CACHE_MODE="${CACHE_MODE:-none}"
BREAKDOWN="${BREAKDOWN:-month}"
BACKTEST_EXPORT="${BACKTEST_EXPORT:-trades}"
BACKTEST_DIR="${BACKTEST_DIR:-${REPO_DIR}/user_data/backtest_results}"
DRY_RUN_WALLET="${DRY_RUN_WALLET:-10000}"
DOWNLOAD_EXTRA_ARGS=()

if [[ "${PREPEND:-0}" == "1" ]]; then
    DOWNLOAD_EXTRA_ARGS+=(--prepend)
fi

if [[ ! -f "${CONFIG_PATH}" ]]; then
    echo "Config not found: ${CONFIG_PATH}" >&2
    exit 1
fi

if [[ -x "${REPO_DIR}/.venv/bin/python" ]]; then
    PYTHON_BIN="${REPO_DIR}/.venv/bin/python"
else
    PYTHON_BIN="${PYTHON_BIN:-python3}"
fi

if ! "${PYTHON_BIN}" -c "import rapidjson" >/dev/null 2>&1; then
    echo "Missing Python dependency: python-rapidjson" >&2
    echo "Create a repo-local virtualenv and install freqtrade requirements first:" >&2
    echo "  cd ${REPO_DIR}" >&2
    echo "  python3 -m venv .venv" >&2
    echo "  . .venv/bin/activate" >&2
    echo "  python -m pip install --upgrade pip" >&2
    echo "  python -m pip install -e ." >&2
    exit 1
fi

run_freqtrade() {
    (
        cd "${REPO_DIR}"
        "${PYTHON_BIN}" -m freqtrade "$@"
    )
}

echo "Using python: ${PYTHON_BIN}"
echo "Config: ${CONFIG_PATH}"
echo "Strategy: ${STRATEGY_NAME}"
echo "Timerange: ${TIMERANGE}"
echo "Timeframe: ${TIMEFRAME}"
echo
echo "[1/2] Downloading Binance ${TIMEFRAME} spot data ..."

run_freqtrade download-data \
    --config "${CONFIG_PATH}" \
    --timeframes "${TIMEFRAME}" \
    --timerange "${TIMERANGE}" \
    --data-format-ohlcv "${DATA_FORMAT}" \
    "${DOWNLOAD_EXTRA_ARGS[@]}"

echo
echo "[2/2] Running adaptive range-grid backtest ..."

run_freqtrade backtesting \
    --config "${CONFIG_PATH}" \
    --strategy "${STRATEGY_NAME}" \
    --timeframe "${TIMEFRAME}" \
    --timerange "${TIMERANGE}" \
    --data-format-ohlcv "${DATA_FORMAT}" \
    --dry-run-wallet "${DRY_RUN_WALLET}" \
    --enable-protections \
    --cache "${CACHE_MODE}" \
    --breakdown "${BREAKDOWN}" \
    --export "${BACKTEST_EXPORT}" \
    --backtest-directory "${BACKTEST_DIR}"

echo
echo "Finished. Backtest results are in: ${BACKTEST_DIR}"
