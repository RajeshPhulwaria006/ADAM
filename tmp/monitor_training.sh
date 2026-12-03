#!/usr/bin/env bash
# Run a Python training script while displaying and logging system/process metrics.
# Usage:
#   ./train_monitor.sh train.py [training-script-args...]
#   PYTHON=uv ./train_monitor.sh train.py
#   PYTHON="uv run python" ./train_monitor.sh train.py
set -uo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <training_script.py> [args...]"
  echo "Example: $0 train.py --epochs 10 --batch-size 64"
  exit 2
fi

SCRIPT="$1"
shift

if [[ ! -f "$SCRIPT" ]]; then
  echo "Error: training script not found: $SCRIPT" >&2
  exit 2
fi

PYTHON_CMD="uv run python"
LOG_DIR="${LOG_DIR:-training_logs}"
mkdir -p "$LOG_DIR"
STAMP="$(date +%Y%m%d_%H%M%S)"
CSV="$LOG_DIR/training_metrics_${STAMP}.csv"

# Launch training. PYTHON can be a single executable, or set it to "uv run python"
# for uv projects (that setting is intentionally handled below).
if [[ "$PYTHON_CMD" == "uv run python" ]]; then
  uv run python "$SCRIPT" "$@" &
else
  "$PYTHON_CMD" "$SCRIPT" "$@" &
fi
TRAIN_PID=$!

cleanup() {
  if kill -0 "$TRAIN_PID" 2>/dev/null; then
    kill -TERM "$TRAIN_PID" 2>/dev/null || true
    wait "$TRAIN_PID" 2>/dev/null || true
  fi
}
trap cleanup INT TERM

printf 'timestamp,elapsed_seconds,system_cpu_percent,process_cpu_percent,process_ram_percent,process_rss_mb,system_ram_used_mb,system_ram_available_mb,swap_used_mb\n' > "$CSV"

echo "Training PID: $TRAIN_PID"
echo "Metrics CSV:  $CSV"
echo "Press Ctrl+C to stop monitoring and terminate training."
echo

START_EPOCH=$(date +%s)
# Prime CPU sampling.
PREV_TOTAL=0
PREV_IDLE=0
read_cpu() {
  awk '/^cpu / {idle=$5+$6; total=0; for(i=2;i<=NF;i++) total+=$i; print total, idle; exit}' /proc/stat
}
read -r PREV_TOTAL PREV_IDLE < <(read_cpu)

printf '%-8s %-9s %-9s %-9s %-10s %-10s %-11s %-10s\n' \
  "Elapsed" "SysCPU%" "ProcCPU%" "ProcRAM%" "ProcRSS" "RAM Used" "RAM Avail" "Swap Used"
printf '%-8s %-9s %-9s %-9s %-10s %-10s %-11s %-10s\n' \
  "(s)" "(%)" "(%)" "(%)" "(MB)" "(MB)" "(MB)" "(MB)"

while kill -0 "$TRAIN_PID" 2>/dev/null; do
  sleep 1
  NOW=$(date +%s)
  ELAPSED=$((NOW - START_EPOCH))

  read -r TOTAL IDLE < <(read_cpu)
  DT=$((TOTAL - PREV_TOTAL))
  DI=$((IDLE - PREV_IDLE))
  if (( DT > 0 )); then SYSCPU=$(awk -v dt="$DT" -v di="$DI" 'BEGIN {printf "%.1f", 100*(dt-di)/dt}'); else SYSCPU="0.0"; fi
  PREV_TOTAL=$TOTAL
  PREV_IDLE=$IDLE

  # Main training process metrics. RSS is resident physical memory in KB.
  read -r PCPU PMEM RSS_KB < <(ps -p "$TRAIN_PID" -o %cpu=,%mem=,rss= 2>/dev/null | awk 'NF {print $1, $2, $3}')
  if [[ -z "${RSS_KB:-}" ]]; then PCPU=0; PMEM=0; RSS_KB=0; fi
  RSS_MB=$(awk -v x="$RSS_KB" 'BEGIN {printf "%.1f", x/1024}')

  read -r RAM_USED RAM_AVAIL SWAP_USED < <(awk '
    /^MemTotal:/ {t=$2}
    /^MemAvailable:/ {a=$2}
    /^SwapTotal:/ {st=$2}
    /^SwapFree:/ {sf=$2}
    END {printf "%.1f %.1f %.1f\n", (t-a)/1024, a/1024, (st-sf)/1024}
  ' /proc/meminfo)

  printf '%-8s %-9s %-9s %-9s %-10s %-10s %-11s %-10s\n' \
    "$ELAPSED" "$SYSCPU" "${PCPU:-0}" "${PMEM:-0}" "$RSS_MB" "$RAM_USED" "$RAM_AVAIL" "$SWAP_USED"

  printf '%s,%s,%s,%s,%s,%s,%s,%s,%s\n' \
    "$(date --iso-8601=seconds)" "$ELAPSED" "$SYSCPU" "${PCPU:-0}" "${PMEM:-0}" \
    "$RSS_MB" "$RAM_USED" "$RAM_AVAIL" "$SWAP_USED" >> "$CSV"
done

wait "$TRAIN_PID"
STATUS=$?
trap - INT TERM
echo
echo "Training process exited with status $STATUS."
echo "Metrics saved to: $CSV"
exit "$STATUS"
