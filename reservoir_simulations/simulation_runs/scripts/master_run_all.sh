#!/bin/bash
################################################################################
# Master Script: Generate Decks + Run All Simulations
#
# Complete workflow:
# 1. Generate all 400 OPM .DATA files from scenarios using new static model
# 2. Run all simulations in parallel
# 3. Generate summary report
#
# Usage:
#   ./master_run_all.sh [--test] [--skip-decks] [--n-parallel N]
#
# Options:
#   --test         Test mode: Only 10 scenarios
#   --skip-decks   Skip deck generation (use existing decks)
#   --n-parallel N Number of parallel simulations (default: CPU count - 2)
#
# Author: Generated for Complete Workflow
# Date: 2025-11-09
################################################################################

set -e
set -u

# ============================================================================
# Configuration
# ============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
SIMULATION_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

# Paths
STATIC_MODEL="$PROJECT_ROOT/reservoir_model/results/static_model.npz"
WELL_CONFIG="$PROJECT_ROOT/reservoir_model/config/well_groups_config.yaml"
SCENARIOS_DIR="$PROJECT_ROOT/reservoir_simulations/scenarios/definitions"
DECKS_DIR="$SIMULATION_DIR/decks"
RESULTS_DIR="$SIMULATION_DIR/results"

# Scripts
GENERATE_DECKS_SCRIPT="$SCRIPT_DIR/generate_all_decks.py"
RUN_SIMULATIONS_SCRIPT="$SCRIPT_DIR/run_parallel_simulations.sh"

# Defaults
TEST_MODE=0
SKIP_DECKS=0
N_PARALLEL=$(( $(nproc) - 2 ))

# ============================================================================
# Parse Arguments
# ============================================================================

while [[ $# -gt 0 ]]; do
    case $1 in
        --test)
            TEST_MODE=1
            shift
            ;;
        --skip-decks)
            SKIP_DECKS=1
            shift
            ;;
        --n-parallel)
            N_PARALLEL="$2"
            shift 2
            ;;
        -h|--help)
            echo "Usage: $0 [OPTIONS]"
            echo ""
            echo "Complete workflow: Generate decks + Run simulations"
            echo ""
            echo "Options:"
            echo "  --test         Test mode (10 scenarios only)"
            echo "  --skip-decks   Skip deck generation"
            echo "  --n-parallel N Parallel workers (default: $(nproc)-2)"
            echo "  -h, --help     Show this help"
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done

# ============================================================================
# Validation
# ============================================================================

echo "========================================================================"
echo "MASTER SIMULATION WORKFLOW"
echo "========================================================================"
echo ""

echo "Validating environment..."
echo ""

# Check static model
if [ ! -f "$STATIC_MODEL" ]; then
    echo "ERROR: Static model not found: $STATIC_MODEL"
    exit 1
fi

echo "✓ Static model: $STATIC_MODEL"

# Check config
if [ ! -f "$WELL_CONFIG" ]; then
    echo "ERROR: Well config not found: $WELL_CONFIG"
    exit 1
fi

echo "✓ Well config: $WELL_CONFIG"

# Check scenarios
if [ ! -d "$SCENARIOS_DIR" ]; then
    echo "ERROR: Scenarios directory not found: $SCENARIOS_DIR"
    exit 1
fi

SCENARIO_COUNT=$(find "$SCENARIOS_DIR" -name "scenario_*.json" | wc -l)
echo "✓ Scenarios: $SCENARIO_COUNT files"

# Check Python
if ! command -v python3 &> /dev/null; then
    echo "ERROR: python3 not found"
    exit 1
fi

echo "✓ Python3: $(which python3)"

# Check OPM Flow
if ! command -v flow &> /dev/null; then
    echo "WARNING: OPM Flow not found in PATH"
    echo "  Please ensure 'flow' is installed before running simulations"
else
    echo "✓ OPM Flow: $(which flow)"
fi

echo ""

# ============================================================================
# Step 1: Generate Decks
# ============================================================================

if [ $SKIP_DECKS -eq 0 ]; then
    echo "========================================================================"
    echo "STEP 1: GENERATING OPM DECKS"
    echo "========================================================================"
    echo ""

    cd "$SCRIPT_DIR"

    if [ $TEST_MODE -eq 1 ]; then
        echo "TEST MODE: Generating 10 decks only"
        python3 generate_all_decks.py \
            --static-model "$STATIC_MODEL" \
            --config "$WELL_CONFIG" \
            --scenarios-dir "$SCENARIOS_DIR" \
            --output-dir "$DECKS_DIR" \
            --test-run
    else
        echo "Generating all 400 decks..."
        python3 generate_all_decks.py \
            --static-model "$STATIC_MODEL" \
            --config "$WELL_CONFIG" \
            --scenarios-dir "$SCENARIOS_DIR" \
            --output-dir "$DECKS_DIR"
    fi

    echo ""
    echo "✓ Deck generation complete"
    echo ""

else
    echo "========================================================================"
    echo "STEP 1: SKIPPING DECK GENERATION (--skip-decks)"
    echo "========================================================================"
    echo ""

    DECK_COUNT=$(ls "$DECKS_DIR"/*.DATA 2>/dev/null | wc -l)
    echo "Found $DECK_COUNT existing decks"
    echo ""
fi

# ============================================================================
# Step 2: Run Simulations
# ============================================================================

echo "========================================================================"
echo "STEP 2: RUNNING OPM SIMULATIONS"
echo "========================================================================"
echo ""

if [ $TEST_MODE -eq 1 ]; then
    bash "$RUN_SIMULATIONS_SCRIPT" --test --n-parallel "$N_PARALLEL"
else
    bash "$RUN_SIMULATIONS_SCRIPT" --n-parallel "$N_PARALLEL"
fi

echo ""

# ============================================================================
# Step 3: Summary
# ============================================================================

echo "========================================================================"
echo "WORKFLOW COMPLETE"
echo "========================================================================"
echo ""

COMPLETED_COUNT=$(find "$RESULTS_DIR" -name "*.UNSMRY" | wc -l)
echo "Simulations completed: $COMPLETED_COUNT"
echo "Results directory: $RESULTS_DIR"
echo ""

if [ $COMPLETED_COUNT -gt 0 ]; then
    echo "Next steps:"
    echo "  1. Visualize results: python3 simulation_runs/scripts/visualize_results.py"
    echo "  2. Convert to NPZ for ML: python3 surrogate_modelling/scripts/convert_opm_to_npz.py"
    echo ""
fi

echo "Done!"
