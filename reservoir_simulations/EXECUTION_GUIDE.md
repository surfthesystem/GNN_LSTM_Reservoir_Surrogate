# Reservoir Simulations Execution Guide

Complete guide for running all 400 OPM Flow simulations with the new anisotropic fracture model.

## Status: Ready for Execution

**Date prepared**: 2025-11-09
**Static model**: Updated with anisotropic fractures (2.08% fractured cells)
**Scenarios**: 400 LHS scenarios ready
**Infrastructure**: Parallel execution scripts configured

---

## Quick Start (Recommended)

### Run Everything in One Command

```bash
cd /home/vanlaer_ca/surrogate-modelling-1/reservoir_simulations/simulation_runs
./scripts/master_run_all.sh
```

This will:
1. Generate all 400 OPM .DATA files (2-3 minutes)
2. Run simulations in parallel (3-6 hours on 30 workers)
3. Monitor progress automatically
4. Generate completion summary

**For parallel monitoring**, open a second terminal:
```bash
cd /home/vanlaer_ca/surrogate-modelling-1/reservoir_simulations/simulation_runs
./scripts/monitor_progress.sh --watch
```

---

## Step-by-Step Execution

If you prefer more control or want to monitor each stage:

### Step 1: Generate All 400 OPM Decks (~2-3 minutes)

```bash
cd /home/vanlaer_ca/surrogate-modelling-1/reservoir_simulations/simulation_runs/scripts

python3 generate_all_decks.py \
    --static-model ../../../reservoir_model/results/static_model.npz \
    --config ../../../reservoir_model/config/well_groups_config.yaml \
    --scenarios-dir ../../scenarios/definitions \
    --output-dir ../decks \
    --n-workers 8
```

**Expected output:**
```
======================================================================
BATCH OPM DECK GENERATION
======================================================================

Found 400 scenario files

Using 8 parallel workers
Output directory: ../decks

Generating 400 OPM decks...
  Progress: 400/400 (100.0%) | Rate: 102.0 decks/s | Elapsed: 4s | Remaining: 0s

======================================================================
BATCH GENERATION COMPLETE
======================================================================

Generation Summary:
  Total scenarios: 400
  Successful: 400
  Failed: 0
  Total time: 3.9s
  Average time per deck: 0.01s

Output Statistics:
  Directory: ../decks
  Total size: 180.0 MB
  Average deck size: 0.45 MB
```

### Step 2: Run Simulations in Parallel (~3-6 hours)

**Recommended: Use screen or tmux to avoid interruption**

```bash
# Start screen session
screen -S opm_simulations

cd /home/vanlaer_ca/surrogate-modelling-1/reservoir_simulations/simulation_runs/scripts

# Run with 30 parallel workers (adjust based on your VM)
./run_parallel_simulations.sh --n-parallel 30

# Detach from screen: Ctrl+A, then D
# Reattach later: screen -r opm_simulations
```

**Alternative: Run in background with nohup**

```bash
cd scripts
nohup ./run_parallel_simulations.sh --n-parallel 30 > ../simulation_run.log 2>&1 &

# Monitor progress
tail -f ../simulation_run.log
```

### Step 3: Monitor Progress (Separate Terminal)

```bash
cd /home/vanlaer_ca/surrogate-modelling-1/reservoir_simulations/simulation_runs/scripts
./monitor_progress.sh --watch
```

**Monitor displays:**
```
========================================================================
OPM SIMULATION PROGRESS MONITOR
Updated: 2025-11-09 10:45:23
========================================================================

Overall Progress:
  Total scenarios: 400
  Completed:       145 (36%)
  Running:         30
  Failed:          2
  Pending:         223

  [==================>                                ] 36%

Recently Completed (last 10):
  ✓ SCENARIO_0145 at 10:45:18
  ✓ SCENARIO_0142 at 10:45:12
  ...

Currently Running:
  → SCENARIO_0146 (log: 1.2M)
  → SCENARIO_0147 (log: 980K)
  ...

Time Estimates:
  Average per simulation: 12 min
  Estimated completion:   4h 32m
```

---

## Configuration Options

### Adjust Number of Parallel Workers

**Check your VM resources:**
```bash
# Total CPUs
nproc

# Available memory
free -h

# Current system load
htop
```

**Recommended workers:**
- 16-core VM: `--n-parallel 14`
- 32-core VM: `--n-parallel 30`
- 64-core VM: `--n-parallel 60`

**Leave 2-4 cores free for system operations**

### Test Run First (Recommended)

Before running all 400, test with 10 scenarios:

```bash
./scripts/master_run_all.sh --test
```

This will:
- Generate 10 decks
- Run scenarios 1-10
- Verify OPM Flow works correctly
- Check convergence behavior
- Estimate timing (~3-5 minutes total)

### Resume from Interruption

If simulations are interrupted (power loss, network issue, etc.):

```bash
./scripts/run_parallel_simulations.sh --resume --n-parallel 30
```

This will:
- Scan for completed simulations
- Find last successful scenario
- Resume from next scenario
- Skip already-completed work

---

## What to Expect

### Timeline (30 parallel workers)

| Stage | Duration | Description |
|-------|----------|-------------|
| Deck generation | 2-3 min | Generate all 400 .DATA files |
| Simulations | 3-6 hours | Run all OPM Flow simulations |
| **Total** | **~3-6 hours** | Complete workflow |

**Variation factors:**
- VM performance
- Scenario complexity (VRR, control strategy)
- Convergence behavior
- I/O performance

### Expected Results

**Successful completion:**
- 400 result directories in `simulation_runs/results/`
- Each contains `*.UNSMRY` file (summary data)
- Total storage: ~6-8 GB

**Typical failure rate:**
- 0-5% of scenarios may fail to converge
- Edge case scenarios (Stage 3) have higher failure rate
- OPM adaptive timestepping handles most issues

**Common warnings (safe to ignore):**
- "Timestep reduced" - normal adaptive behavior
- "Linear solver iterations high" - expected for complex cases
- "Newton iteration did not converge" (followed by timestep reduction) - OPM recovery mechanism

---

## Monitoring & Troubleshooting

### Real-time Monitoring

**Watch overall progress:**
```bash
./scripts/monitor_progress.sh --watch
```

**Check specific scenario log:**
```bash
tail -f simulation_runs/logs/SCENARIO_0123.log
```

**Check system resources:**
```bash
htop
# OR
top
```

### Common Issues

#### Issue 1: OPM Flow Not Found

```
ERROR: OPM Flow not found at /usr/bin/flow
```

**Solution:**
```bash
# Check if OPM is installed
which flow

# If not found, install OPM Flow
# (See main project documentation for installation instructions)
```

#### Issue 2: Convergence Failures

Some scenarios may fail due to extreme parameter combinations (expected in LHS edge cases).

**Check failure details:**
```bash
grep -i "error\|failed" simulation_runs/logs/SCENARIO_0123.log | tail -20
```

**Common causes:**
- Extreme BHP drawdown
- Very high injection rates
- Timestep too large (OPM will auto-reduce)

**Action:**
- Note which scenarios failed
- Continue with successful scenarios
- Failed scenarios can be re-run individually with adjusted settings if needed

#### Issue 3: Out of Memory

```
Killed
```

**Solution:**
Reduce parallel workers:
```bash
./scripts/run_parallel_simulations.sh --n-parallel 10
```

**Check memory usage:**
```bash
free -h
# Ensure at least 2 GB per worker available
```

#### Issue 4: Disk Space

**Check available space:**
```bash
df -h .
```

**Estimate needed:**
- Decks: ~200 MB
- Results: ~6-8 GB
- Logs: ~400-600 MB
- **Total: ~7-9 GB**

---

## After Simulations Complete

### Verify Completion

```bash
cd /home/vanlaer_ca/surrogate-modelling-1/reservoir_simulations/simulation_runs

# Count completed simulations
find results/ -name "*.UNSMRY" | wc -l
# Expected: 400 (or close to 400)

# Check final status
./scripts/monitor_progress.sh
```

### List Failed Scenarios

```bash
for i in {1..400}; do
    id=$(printf "%04d" $i)
    if [ ! -f "results/SCENARIO_$id/SCENARIO_$id.UNSMRY" ]; then
        echo "Failed: SCENARIO_$id"
    fi
done
```

### Next Steps

1. **Visualize Production Envelopes**
   ```bash
   cd scenarios/scripts
   python3 plot_production_envelopes.py
   python3 plot_rate_envelopes.py
   ```

2. **Convert to NPZ for Machine Learning**
   ```bash
   cd /home/vanlaer_ca/surrogate-modelling-1/surrogate_modelling/scripts
   python3 convert_opm_to_npz.py \
       --results-dir ../../reservoir_simulations/simulation_runs/results \
       --output-dir ../data/npz_scenarios
   ```

3. **Train GNN-LSTM Surrogate Model**
   ```bash
   cd /home/vanlaer_ca/surrogate-modelling-1/surrogate_modelling
   # See surrogate_modelling/README.md for training instructions
   ```

---

## File Locations

```
reservoir_simulations/
├── EXECUTION_GUIDE.md              # This file
├── scenarios/                       # Scenario definitions & analysis
│   ├── README.md                    # Scenario methodology
│   ├── definitions/                 # 400 JSON files
│   └── analysis/                    # LHS coverage plots
└── simulation_runs/                 # OPM execution
    ├── README.md                    # Detailed technical docs
    ├── scripts/                     # Execution scripts
    │   ├── master_run_all.sh        # Complete workflow
    │   ├── run_parallel_simulations.sh  # Parallel runner
    │   ├── monitor_progress.sh      # Monitoring
    │   └── generate_all_decks.py    # Deck generation
    ├── decks/                       # 400 .DATA files (generated)
    ├── results/                     # Simulation outputs
    └── logs/                        # Execution logs
```

---

## Performance Benchmarks

Based on similar carbonate reservoir models:

| Configuration | Decks/sec | Sim time/scenario | Total time |
|---------------|-----------|-------------------|------------|
| 16 cores | 100 | 15 min | ~6 hours |
| 32 cores | 100 | 12 min | ~3 hours |
| 64 cores | 100 | 10 min | ~2 hours |

*Deck generation is I/O-bound (~100 decks/sec regardless of CPU count)*

---

## Command Reference

### Quick Commands

```bash
# Complete workflow (recommended)
./scripts/master_run_all.sh

# Test run (10 scenarios)
./scripts/master_run_all.sh --test

# Generate decks only
./scripts/master_run_all.sh --skip-decks

# Resume interrupted run
./scripts/run_parallel_simulations.sh --resume

# Monitor progress
./scripts/monitor_progress.sh --watch

# Run specific scenario range
./scripts/run_parallel_simulations.sh --start-id 100 --end-id 200

# Check completion
find results/ -name "*.UNSMRY" | wc -l
```

---

## Technical Details

### New Static Model Features

The updated static model includes:

**Anisotropic Fracture Permeability:**
```
E_x = E_base · (cos²(θ) + 0.1 · sin²(θ))
E_y = E_base · (sin²(θ) + 0.1 · cos²(θ))

where:
  θ = fracture orientation (N45°E ± 20°)
  E_base = enhancement factor (10-100×)
```

**Key Properties:**
- Fractured cells: 208 (2.08% of 10,000 cells)
- Matrix permeability: Horizontally isotropic (Kx = Ky)
- Fractured permeability: Anisotropic (Kx ≠ Ky)
- Field average Kx/Ky: ~1.03

**Impact on Flow:**
- Preferential flow along fracture orientation (NE-SW)
- Reduced flow perpendicular to fractures (NW-SE)
- More realistic sweep efficiency
- Better match to field observations

### OPM Flow Settings

```
--enable-adaptive-time-stepping=true
--solver-max-restarts=10
--linear-solver=cpr
```

**Why these settings:**
- **Adaptive timestepping**: Automatically handles convergence issues
- **CPR solver**: Optimized for waterflooding (decouples pressure/saturation)
- **Max restarts**: Allows recovery from difficult timesteps

---

## Support & Documentation

**Full documentation:**
- Scenarios: [`scenarios/README.md`](scenarios/README.md)
- Simulations: [`simulation_runs/README.md`](simulation_runs/README.md)
- Reservoir model: [`../reservoir_model/README.md`](../reservoir_model/README.md)
- Project guide: [`../docs/COMPLETE_PROJECT_GUIDE.md`](../docs/COMPLETE_PROJECT_GUIDE.md)

**Static model verification:**
- Location: `/home/vanlaer_ca/surrogate-modelling-1/reservoir_model/results/static_model.npz`
- Summary: `/home/vanlaer_ca/surrogate-modelling-1/reservoir_model/results/model_summary.txt`
- Plots: `/home/vanlaer_ca/surrogate-modelling-1/reservoir_model/results/figures/`

---

**Ready to run!** 🚀

**Estimated total time**: 3-6 hours (30 parallel workers)

**Recommended next command**:
```bash
cd /home/vanlaer_ca/surrogate-modelling-1/reservoir_simulations/simulation_runs
./scripts/master_run_all.sh
```
