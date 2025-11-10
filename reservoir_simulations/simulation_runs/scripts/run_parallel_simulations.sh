#!/bin/bash
################################################################################
# Parallel OPM Flow Simulation Runner
#
# Runs 400 OPM simulations in parallel across available CPU cores
# Designed for multi-node VMs with robust error handling and monitoring
#
# Usage:
#   ./run_parallel_simulations.sh [--n-parallel N] [--start-id START] [--end-id END]
#
# Options:
#   --n-parallel N    Number of parallel simulations (default: CPU count - 2)
#   --start-id START  First scenario ID to run (default: 1)
#   --end-id END      Last scenario ID to run (default: 400)
#   --test            Test run with first 10 scenarios only
#   --resume          Resume from last completed scenario
#
# Author: Generated for Parallel Execution
# Date: 2025-11-09
################################################################################

set -e  # Exit on error
set -u  # Exit on undefined variable

# ============================================================================
# Configuration
# ============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
SIMULATION_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

DECKS_DIR="$SIMULATION_DIR/decks"
RESULTS_DIR="$SIMULATION_DIR/results"
LOGS_DIR="$SIMULATION_DIR/logs"

# OPM Flow executable
FLOW_EXECUTABLE=$(which flow 2>/dev/null || echo "/usr/bin/flow")

# Default values
N_PARALLEL=$(( $(nproc) - 2 ))  # Leave 2 cores for system
START_ID=1
END_ID=400
TEST_MODE=0
RESUME_MODE=0

# ============================================================================
# Parse Arguments
# ============================================================================

while [[ $# -gt 0 ]]; do
    case $1 in
        --n-parallel)
            N_PARALLEL="$2"
            shift 2
            ;;
        --start-id)
            START_ID="$2"
            shift 2
            ;;
        --end-id)
            END_ID="$2"
            shift 2
            ;;
        --test)
            TEST_MODE=1
            END_ID=10
            shift
            ;;
        --resume)
            RESUME_MODE=1
            shift
            ;;
        -h|--help)
            echo "Usage: $0 [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  --n-parallel N    Number of parallel simulations (default: $(nproc)-2)"
            echo "  --start-id START  First scenario to run (default: 1)"
            echo "  --end-id END      Last scenario to run (default: 400)"
            echo "  --test            Run first 10 scenarios only"
            echo "  --resume          Resume from last completed scenario"
            echo "  -h, --help        Show this help message"
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            echo "Use --help for usage information"
            exit 1
            ;;
    esac
done

# ============================================================================
# Validate Environment
# ============================================================================

echo "========================================================================"
echo "PARALLEL OPM FLOW SIMULATION RUNNER"
echo "========================================================================"
echo ""

# Check if OPM Flow is installed
if [ ! -x "$FLOW_EXECUTABLE" ]; then
    echo "ERROR: OPM Flow not found at $FLOW_EXECUTABLE"
    echo "Please install OPM Flow or set correct path"
    exit 1
fi

echo "Configuration:"
echo "  OPM Flow: $FLOW_EXECUTABLE"
echo "  Parallel workers: $N_PARALLEL"
echo "  Scenario range: $START_ID - $END_ID"
echo "  Decks directory: $DECKS_DIR"
echo "  Results directory: $RESULTS_DIR"
echo "  Logs directory: $LOGS_DIR"
echo ""

# Ensure directories exist
mkdir -p "$RESULTS_DIR"
mkdir -p "$LOGS_DIR"

# ============================================================================
# Resume Mode: Find Last Completed Scenario
# ============================================================================

if [ $RESUME_MODE -eq 1 ]; then
    echo "Scanning for completed simulations..."
    LAST_COMPLETED=0

    for i in $(seq $START_ID $END_ID); do
        scenario_id=$(printf "%04d" $i)
        result_dir="$RESULTS_DIR/SCENARIO_$scenario_id"

        # Check if simulation completed successfully
        if [ -f "$result_dir/SCENARIO_$scenario_id.UNSMRY" ]; then
            LAST_COMPLETED=$i
        fi
    done

    START_ID=$(( LAST_COMPLETED + 1 ))
    echo "Last completed scenario: $LAST_COMPLETED"
    echo "Resuming from scenario: $START_ID"
    echo ""
fi

# ============================================================================
# Count Available Decks
# ============================================================================

AVAILABLE_DECKS=0
for i in $(seq $START_ID $END_ID); do
    scenario_id=$(printf "%04d" $i)
    deck_file="$DECKS_DIR/SCENARIO_$scenario_id.DATA"

    if [ -f "$deck_file" ]; then
        AVAILABLE_DECKS=$(( AVAILABLE_DECKS + 1 ))
    fi
done

echo "Found $AVAILABLE_DECKS deck files to simulate"
echo ""

if [ $AVAILABLE_DECKS -eq 0 ]; then
    echo "ERROR: No deck files found in $DECKS_DIR"
    echo "Please generate decks first using generate_all_decks.py"
    exit 1
fi

# ============================================================================
# Function: Run Single Simulation
# ============================================================================

run_single_simulation() {
    local scenario_num=$1
    local scenario_id=$(printf "%04d" $scenario_num)
    local deck_file="$DECKS_DIR/SCENARIO_$scenario_id.DATA"
    local result_dir="$RESULTS_DIR/SCENARIO_$scenario_id"
    local log_file="$LOGS_DIR/SCENARIO_$scenario_id.log"

    # Check if deck exists
    if [ ! -f "$deck_file" ]; then
        echo "WARNING: Deck file not found: $deck_file"
        return 1
    fi

    # Create result directory
    mkdir -p "$result_dir"

    # Run OPM Flow
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Starting SCENARIO_$scenario_id"

    cd "$result_dir"
    $FLOW_EXECUTABLE "$deck_file" \
        --output-dir="$result_dir" \
        --enable-adaptive-time-stepping=true \
        --solver-max-restarts=10 \
        --linear-solver=cpr \
        > "$log_file" 2>&1

    local exit_code=$?

    if [ $exit_code -eq 0 ]; then
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] ✓ SCENARIO_$scenario_id completed successfully"
        return 0
    else
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] ✗ SCENARIO_$scenario_id FAILED (exit code: $exit_code)"
        return 1
    fi
}

export -f run_single_simulation
export FLOW_EXECUTABLE DECKS_DIR RESULTS_DIR LOGS_DIR

# ============================================================================
# Run Simulations in Parallel
# ============================================================================

echo "========================================================================"
echo "STARTING SIMULATIONS"
echo "========================================================================"
echo ""

START_TIME=$(date +%s)

# Create list of scenario IDs to run
SCENARIO_LIST=$(seq $START_ID $END_ID)

# Run in parallel using GNU parallel or xargs
if command -v parallel &> /dev/null; then
    # Use GNU parallel if available (better progress monitoring)
    echo "$SCENARIO_LIST" | parallel -j $N_PARALLEL --bar run_single_simulation {}
else
    # Fallback to xargs
    echo "$SCENARIO_LIST" | xargs -n 1 -P $N_PARALLEL -I {} bash -c 'run_single_simulation {}'
fi

END_TIME=$(date +%s)
ELAPSED_TIME=$(( END_TIME - START_TIME ))
HOURS=$(( ELAPSED_TIME / 3600 ))
MINUTES=$(( (ELAPSED_TIME % 3600) / 60 ))
SECONDS=$(( ELAPSED_TIME % 60 ))

# ============================================================================
# Summary Report
# ============================================================================

echo ""
echo "========================================================================"
echo "SIMULATION SUMMARY"
echo "========================================================================"
echo ""

# Count successes and failures
SUCCESS_COUNT=0
FAILURE_COUNT=0

for i in $(seq $START_ID $END_ID); do
    scenario_id=$(printf "%04d" $i)
    result_dir="$RESULTS_DIR/SCENARIO_$scenario_id"

    if [ -f "$result_dir/SCENARIO_$scenario_id.UNSMRY" ]; then
        SUCCESS_COUNT=$(( SUCCESS_COUNT + 1 ))
    else
        FAILURE_COUNT=$(( FAILURE_COUNT + 1 ))
        echo "  FAILED: SCENARIO_$scenario_id"
    fi
done

echo "Completed: $SUCCESS_COUNT / $(( END_ID - START_ID + 1 ))"
echo "Failed: $FAILURE_COUNT"
echo "Elapsed time: ${HOURS}h ${MINUTES}m ${SECONDS}s"
echo ""

if [ $FAILURE_COUNT -gt 0 ]; then
    echo "Check logs in $LOGS_DIR for failure details"
    exit 1
else
    echo "All simulations completed successfully!"
    exit 0
fi
