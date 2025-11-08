# Reservoir Simulations

OPM Flow simulation pipeline for generating training data.

## Structure

```
reservoir_simulations/
├── scripts/           # Scenario generation and simulation scripts
├── scenarios/         # 400 LHS scenario definitions (JSON)
├── decks/             # OPM deck files (.DATA, .UNRST)
├── simulation_results/  # Raw OPM outputs (402 directories)
├── logs/              # Simulation logs
└── results/figures/   # Analysis visualizations
```

## Workflow

1. **Generate Scenarios** → `scripts/generate_scenarios.py`
   - Creates 400 Latin Hypercube Sampled scenarios
   - Progressive sampling: coarse (150) + refinement (150) + edge cases (100)

2. **Create OPM Decks** → `scripts/create_opm_deck.py`
   - Generates .DATA files for each scenario
   - Time-varying well controls (4 periods over 5 years)

3. **Run Simulations** → `scripts/run_simulation.py`
   - Executes OPM Flow simulator
   - Generates .UNRST files with production data

4. **Analyze Results** → `scripts/analyze_simulation.py`
   - Extract production rates, BHP, water cut
   - Generate statistics and envelopes

## Key Parameters

- **Simulation time**: 5 years
- **Timesteps**: 31 (quarterly reports)
- **Well controls**: Time-varying BHP (producers) and injection rates (injectors)
- **Parameter ranges**: See `reservoir_model/config/well_groups_config.yaml`
