# OPM Simulation Execution

This directory contains all infrastructure for running 400 OPM Flow reservoir simulations with the updated static model featuring anisotropic fractures.

## Directory Structure

```
simulation_runs/
├── README.md           # This file
├── scripts/            # Execution and monitoring scripts
│   ├── master_run_all.sh                 # Complete workflow (decks + simulations)
│   ├── run_parallel_simulations.sh       # Parallel OPM execution
│   ├── monitor_progress.sh               # Real-time monitoring
│   ├── generate_all_decks.py             # Batch deck generation
│   ├── opm_deck_generator_scenarios.py   # Deck generator class
│   ├── opm_simulator_wrapper.py          # OPM wrapper utilities
│   └── visualize_results.py              # Results visualization
├── decks/              # 400 OPM .DATA files (generated)
├── results/            # Simulation outputs (SCENARIO_0001-0400)
└── logs/               # Execution logs
```

## Quick Start

### Option 1: Complete Workflow (Recommended)

Generate decks and run all simulations in one command:

```bash
cd /home/vanlaer_ca/surrogate-modelling-1/reservoir_simulations/simulation_runs
./scripts/master_run_all.sh
```

**Options:**
- `--test`: Test with first 10 scenarios only
- `--skip-decks`: Use existing decks, skip generation
- `--n-parallel N`: Set number of parallel workers (default: CPU count - 2)

**Example - Test run:**
```bash
./scripts/master_run_all.sh --test
```

### Option 2: Step-by-Step

**Step 1: Generate OPM Decks**

```bash
cd scripts
python3 generate_all_decks.py \
    --static-model ../../../reservoir_model/results/static_model.npz \
    --config ../../../reservoir_model/config/well_groups_config.yaml \
    --scenarios-dir ../../scenarios/definitions \
    --output-dir ../decks
```

**Step 2: Run Simulations in Parallel**

```bash
./run_parallel_simulations.sh --n-parallel 16
```

**Step 3: Monitor Progress**

In a separate terminal:
```bash
./monitor_progress.sh --watch
```

## Static Model Details

The simulations use the updated static model with:
- **Location**: `/home/vanlaer_ca/surrogate-modelling-1/reservoir_model/results/static_model.npz`
- **Grid**: 100×100×1 (10,000 cells)
- **Anisotropic fractures**: 2.08% fractured cells
- **Fracture enhancement**: Directional (Kx ≠ Ky in fractured cells)
- **Enhancement formula**:
  ```
  E_x = E_base · (cos²(θ) + 0.1 · sin²(θ))
  E_y = E_base · (sin²(θ) + 0.1 · cos²(θ))
  ```
- **Fracture orientation**: N45°E ± 20°
- **Enhancement factor**: 10-100× matrix permeability

## Scenarios Overview

- **Total scenarios**: 400
- **LHS design**: 32-dimensional control space
- **Stage 1 (Coarse)**: 150 scenarios - broad coverage
- **Stage 2 (Refinement)**: 150 scenarios - densify promising regions
- **Stage 3 (Edge cases)**: 100 scenarios - boundary conditions

**Control parameters:**
- 24 producer BHP controls (4 groups × 4 time periods)
- 6 injector rate controls (2 groups × 4 time periods)
- VRR target: 1.0-1.3

See [`../scenarios/README.md`](../scenarios/README.md) for full scenario methodology.

## Parallel Execution

### Multi-Node VM Setup

The scripts are optimized for multi-core VMs:

**Recommended configuration:**
- Set `--n-parallel` to `CPU_COUNT - 2` (default)
- Leave 2 cores for system operations
- Monitor with `htop` or `top` during execution

**Example for 32-core VM:**
```bash
./scripts/master_run_all.sh --n-parallel 30
```

### GNU Parallel vs Xargs

The scripts automatically detect and use:
1. **GNU parallel** (preferred) - better progress monitoring
2. **xargs** (fallback) - standard Unix utility

Install GNU parallel for better experience:
```bash
sudo apt-get install parallel
```

### Resource Requirements

**Per simulation:**
- CPU: 1 core
- Memory: ~500 MB - 2 GB
- Disk I/O: Moderate
- Time: 10-30 minutes (depending on convergence)

**Total for 400 simulations:**
- Storage: ~6-8 GB (decks + results)
- Walltime: 3-6 hours (with 30 parallel workers)
- Peak memory: 30-60 GB (with 30 parallel workers)

## Monitoring

### Real-time Monitoring

```bash
./scripts/monitor_progress.sh --watch
```

**Displays:**
- Overall progress (completed/running/failed/pending)
- Progress bar
- Recently completed simulations
- Currently running simulations
- Failed simulations with error messages
- Storage usage
- Estimated completion time

**Update frequency**: 10 seconds

### One-time Status Check

```bash
./scripts/monitor_progress.sh
```

### Manual Checks

```bash
# Count completed simulations
find results/ -name "*.UNSMRY" | wc -l

# Check for failures in logs
grep -i "error\|failed" logs/*.log

# Storage usage
du -sh decks/ results/ logs/
```

## Resuming Failed/Interrupted Runs

If simulations are interrupted, resume from the last completed scenario:

```bash
./scripts/run_parallel_simulations.sh --resume --n-parallel 30
```

This will:
1. Scan `results/` directory for completed simulations
2. Determine last successfully completed scenario ID
3. Resume from the next scenario

## OPM Flow Configuration

The simulations use the following OPM Flow settings:

```bash
flow SCENARIO_XXXX.DATA \
    --output-dir=results/SCENARIO_XXXX \
    --enable-adaptive-time-stepping=true \
    --solver-max-restarts=10 \
    --linear-solver=cpr
```

**Key settings:**
- **Adaptive timestepping**: Enabled (handles convergence issues)
- **Linear solver**: CPR (Constrained Pressure Residual - efficient for waterflooding)
- **Max restarts**: 10 (allows solver to recover from convergence failures)

## Output Files

Each simulation produces:

**Results directory: `results/SCENARIO_XXXX/`**
- `SCENARIO_XXXX.UNSMRY`: Summary data (well rates, pressures, cumulative production)
- `SCENARIO_XXXX.UNRST`: Restart data (grid properties at each timestep)
- `SCENARIO_XXXX.EGRID`: Grid geometry
- `SCENARIO_XXXX.INIT`: Initial conditions
- `SCENARIO_XXXX.SMSPEC`: Summary specification
- `SCENARIO_XXXX.PRT`: Print file (detailed output)

**Log directory: `logs/`**
- `SCENARIO_XXXX.log`: Execution log (stdout/stderr from OPM Flow)

## Troubleshooting

### Common Issues

**1. OPM Flow not found**
```
ERROR: OPM Flow not found at /usr/bin/flow
```

**Solution**: Install OPM Flow
```bash
# Check if OPM is installed
which flow

# If not, install OPM (see project docs for installation)
```

**2. Convergence failures**

Check logs for specific scenario:
```bash
tail -100 logs/SCENARIO_XXXX.log
```

Common causes:
- Too aggressive control changes (BHP or injection rates)
- Timestep too large (OPM will auto-reduce with adaptive timestepping)
- Extreme parameter combinations (expected in edge case scenarios)

**3. Out of memory**

Reduce parallel workers:
```bash
./scripts/run_parallel_simulations.sh --n-parallel 10
```

**4. Disk space issues**

Check available space:
```bash
df -h .
```

Clean old results if re-running:
```bash
rm -rf results/* logs/*
```

### Re-running Specific Scenarios

To re-run specific scenario range:

```bash
./scripts/run_parallel_simulations.sh --start-id 50 --end-id 60 --n-parallel 10
```

### Debugging Single Scenario

Run single scenario manually to see detailed output:

```bash
cd results
mkdir -p SCENARIO_0001
cd SCENARIO_0001
flow ../../decks/SCENARIO_0001.DATA
```

## Next Steps After Simulations Complete

### 1. Verify Completion

```bash
# Should show 400
find results/ -name "*.UNSMRY" | wc -l

# Check for failures
./scripts/monitor_progress.sh
```

### 2. Visualize Results

```bash
cd scripts
python3 visualize_results.py --results-dir ../results
```

### 3. Convert to NPZ for Machine Learning

```bash
cd ../../../surrogate_modelling/scripts
python3 convert_opm_to_npz.py \
    --results-dir ../../reservoir_simulations/simulation_runs/results \
    --output-dir ../data/npz_scenarios
```

### 4. Train GNN-LSTM Surrogate Model

See [`../../surrogate_modelling/README.md`](../../surrogate_modelling/README.md) for ML pipeline documentation.

## Performance Benchmarks

Typical performance on different VM configurations:

| VM Type | CPUs | Parallel Workers | Total Time | Time per Scenario |
|---------|------|------------------|------------|-------------------|
| n1-standard-16 | 16 | 14 | ~6 hours | ~15 min |
| n1-standard-32 | 32 | 30 | ~3 hours | ~12 min |
| n1-standard-64 | 64 | 60 | ~2 hours | ~10 min |

*Note: Times vary based on scenario complexity and convergence behavior*

## Script Reference

### master_run_all.sh

Complete workflow script.

**Usage:**
```bash
./master_run_all.sh [OPTIONS]
```

**Options:**
- `--test`: Test mode (10 scenarios)
- `--skip-decks`: Skip deck generation
- `--n-parallel N`: Parallel workers

**What it does:**
1. Validates environment (static model, config, scenarios, OPM)
2. Generates all 400 OPM .DATA files
3. Runs simulations in parallel
4. Reports summary

---

### run_parallel_simulations.sh

Parallel OPM execution engine.

**Usage:**
```bash
./run_parallel_simulations.sh [OPTIONS]
```

**Options:**
- `--n-parallel N`: Number of parallel workers
- `--start-id N`: First scenario to run
- `--end-id N`: Last scenario to run
- `--test`: Run scenarios 1-10 only
- `--resume`: Resume from last completed

**Features:**
- Automatic CPU detection
- Progress tracking
- Error handling and logging
- Resume capability
- GNU parallel support

---

### monitor_progress.sh

Real-time monitoring dashboard.

**Usage:**
```bash
./monitor_progress.sh [--watch]
```

**Displays:**
- Progress bar
- Completed/running/failed counts
- Recently completed scenarios
- Currently running scenarios
- Failed scenarios with errors
- Storage usage
- Estimated completion time

---

### generate_all_decks.py

Batch OPM deck generator.

**Usage:**
```bash
python3 generate_all_decks.py [OPTIONS]
```

**Options:**
- `--static-model PATH`: Path to static_model.npz
- `--config PATH`: Path to well_groups_config.yaml
- `--scenarios-dir PATH`: Scenarios directory
- `--output-dir PATH`: Output directory for .DATA files
- `--n-workers N`: Parallel workers (default: CPU count, max 8)
- `--test-run`: Generate first 10 only

**Features:**
- Parallel deck generation
- Progress reporting
- Error handling
- Size statistics

---

## Technical Notes

### OPM Flow Version

The simulations require OPM Flow 2023.10 or later.

Check version:
```bash
flow --version
```

### ECLIPSE Compatibility

The generated .DATA files are ECLIPSE-compatible and can be run with:
- OPM Flow (open source)
- ECLIPSE 100/300 (commercial, if licensed)

### Adaptive Timestepping

OPM automatically adjusts timesteps based on convergence:
- Initial timestep: 1 day
- Max timestep: 30 days
- Min timestep: 0.1 days

This ensures robust convergence even for difficult scenarios.

### CPR Linear Solver

The CPR (Constrained Pressure Residual) solver is optimized for waterflooding:
- Decouples pressure and saturation equations
- Faster convergence than ILU
- Lower memory usage than AMG

---

**Last updated**: 2025-11-09
**Simulations**: Ready to run with new anisotropic fracture model
**Total scenarios**: 400
**Expected runtime**: 3-6 hours (30 parallel workers)
