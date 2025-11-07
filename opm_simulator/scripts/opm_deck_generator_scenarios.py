"""
Enhanced OPM Deck Generator for Time-Varying Controls

Generates OPM Flow .DATA files from scenario JSON files with:
- 20 control periods (3-month timesteps over 5 years)
- Time-varying producer BHP controls
- Time-varying injector rate controls
- Based on geology-optimized static reservoir model

Author: Generated for Scenario Simulation
Date: 2025-10-31
"""

import numpy as np
import json
from pathlib import Path
from datetime import datetime, timedelta


class ScenarioOPMDeckGenerator:
    """
    Generate OPM Flow decks from scenario files with time-varying controls
    """

    def __init__(self, static_model_path: str, config_path: str):
        """
        Initialize deck generator

        Args:
            static_model_path: Path to static_model.npz (geology-optimized)
            config_path: Path to well_groups_config.yaml
        """
        import yaml

        # Load static model
        self.static_data = np.load(static_model_path)
        self.nx = int(self.static_data['nx'])
        self.ny = int(self.static_data['ny'])
        self.nz = int(self.static_data['nz'])
        self.dx = float(self.static_data['dx'])
        self.dy = float(self.static_data['dy'])
        self.dz = float(self.static_data['dz'])

        self.porosity = self.static_data['porosity']
        self.perm_x = self.static_data['perm_x']
        self.perm_y = self.static_data['perm_y']
        self.perm_z = self.static_data['perm_z']

        self.producer_coords = self.static_data['producer_coords']
        self.injector_coords = self.static_data['injector_coords']
        self.n_producers = int(self.static_data['n_producers'])
        self.n_injectors = int(self.static_data['n_injectors'])

        # Load configuration
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)

        # Extract constraints
        self.initial_pressure = self.config['constraints']['initial_reservoir_pressure']
        self.bubble_point = self.config['constraints']['bubble_point_pressure']
        self.max_inj_pressure = self.config['constraints']['max_injection_pressure']

        print(f"Initialized deck generator:")
        print(f"  Grid: {self.nx}×{self.ny}×{self.nz}")
        print(f"  Wells: {self.n_producers} producers + {self.n_injectors} injectors")
        print(f"  Initial P: {self.initial_pressure:.1f} bara")

    def _coords_to_grid(self, x: float, y: float) -> tuple:
        """Convert physical coordinates (m) to grid indices (1-indexed for OPM)"""
        grid_i = max(1, min(int(x / self.dx) + 1, self.nx))
        grid_j = max(1, min(int(y / self.dy) + 1, self.ny))
        return grid_i, grid_j

    def generate_deck_from_scenario(self, scenario_path: str, output_path: str):
        """
        Generate OPM deck from scenario JSON file

        Args:
            scenario_path: Path to scenario JSON file
            output_path: Path to save .DATA file
        """
        # Load scenario
        with open(scenario_path, 'r') as f:
            scenario = json.load(f)

        scenario_id = scenario['scenario_id']
        n_periods = scenario['n_periods']
        injector_rates = np.array(scenario['injector_rates'])  # (n_periods, n_injectors)
        producer_bhps = np.array(scenario['producer_bhps'])    # (n_periods, n_producers)

        print(f"\nGenerating deck for Scenario {scenario_id:04d}...")
        print(f"  Periods: {n_periods}")
        print(f"  VRR: {scenario['vrr']:.2f}")

        # Generate deck sections
        deck_content = []

        deck_content.append(self._generate_runspec(scenario))
        deck_content.append(self._generate_grid())
        deck_content.append(self._generate_props())
        deck_content.append(self._generate_regions())
        deck_content.append(self._generate_solution())
        deck_content.append(self._generate_summary())
        deck_content.append(self._generate_schedule(scenario))

        # Write to file
        with open(output_path, 'w') as f:
            f.write('\n\n'.join(deck_content))

        print(f"  ✓ Deck generated: {output_path}")

    def _generate_runspec(self, scenario: dict) -> str:
        """Generate RUNSPEC section"""
        n_producers = self.n_producers
        n_injectors = self.n_injectors
        n_wells = n_producers + n_injectors

        runspec = f"""-- ================================================================
-- RUNSPEC SECTION
-- Scenario {scenario['scenario_id']:04d} - VRR={scenario['vrr']:.2f}
-- ================================================================

RUNSPEC

TITLE
  SCENARIO_{scenario['scenario_id']:04d} - Carbonate Waterflooding 5-Year Simulation

-- Phases present
OIL
WATER

-- Unit system
METRIC

-- Grid dimensions
DIMENS
  {self.nx}  {self.ny}  {self.nz}  /

-- Start date
START
  1 'JAN' 2024  /

-- Saturation table dimensions
TABDIMS
  1  1  50  50  1  50  /

-- Well dimensions
WELLDIMS
  {n_wells}  {self.nz}  {n_producers}  {n_producers}  /

-- Convergence control
NSTACK
  100  /

UNIFOUT
"""
        return runspec

    def _generate_grid(self) -> str:
        """Generate GRID section with static properties"""
        grid = f"""-- ================================================================
-- GRID SECTION
-- Geometry and rock properties
-- ================================================================

GRID

-- Grid type
GRIDUNIT
  METRES  /

-- Cell dimensions
DXV
  {self.nx}*{self.dx:.2f}  /

DYV
  {self.ny}*{self.dy:.2f}  /

DZ
  {self.nx*self.ny}*{self.dz:.2f}  /

-- Top depth (constant)
TOPS
  {self.nx*self.ny}*2300.0  /

-- Porosity
PORO
{self._format_array(self.porosity.flatten())}

-- Permeability X
PERMX
{self._format_array(self.perm_x.flatten())}

-- Permeability Y
PERMY
{self._format_array(self.perm_y.flatten())}

-- Permeability Z
PERMZ
{self._format_array(self.perm_z.flatten())}
"""
        return grid

    def _generate_props(self) -> str:
        """Generate PROPS section with PVT and relative permeability"""
        props = f"""-- ================================================================
-- PROPS SECTION
-- Fluid and rock properties
-- ================================================================

PROPS

-- Rock compressibility
ROCK
  {self.initial_pressure:.1f}  6.0e-6  /

-- Water PVT (slightly compressible)
PVTW
  {self.initial_pressure:.1f}  1.025  3.5e-6  0.5  0.0  /

-- Dead oil PVT (constant properties above bubble point)
PVCDO
  {self.bubble_point:.1f}  1.30  1.0e-5  2.0  0.0  /

-- Oil-Water relative permeability (mixed-wet carbonate)
SWOF
-- Sw    Krw    Krow   Pc
  0.220  0.000  0.880  5.0
  0.250  0.002  0.850  4.5
  0.300  0.010  0.800  3.5
  0.350  0.022  0.740  2.8
  0.400  0.040  0.670  2.2
  0.450  0.065  0.590  1.7
  0.500  0.095  0.500  1.3
  0.550  0.130  0.405  1.0
  0.600  0.170  0.305  0.7
  0.650  0.215  0.200  0.5
  0.700  0.265  0.100  0.3
  0.740  0.320  0.000  0.0
  1.000  0.320  0.000  0.0  /

-- Density (at surface conditions)
DENSITY
  850.0  1000.0  1.0  /
"""
        return props

    def _generate_regions(self) -> str:
        """Generate REGIONS section"""
        regions = f"""-- ================================================================
-- REGIONS SECTION
-- ================================================================

REGIONS

-- Single saturation region
SATNUM
  {self.nx*self.ny*self.nz}*1  /

-- Single PVT region
PVTNUM
  {self.nx*self.ny*self.nz}*1  /
"""
        return regions

    def _generate_solution(self) -> str:
        """Generate SOLUTION section with initial conditions"""
        owc_depth = 2450.0  # Oil-water contact at 150m below top

        solution = f"""-- ================================================================
-- SOLUTION SECTION
-- Initial conditions
-- ================================================================

SOLUTION

-- Equilibration (datum, pressure, OWC, Pc@OWC, GOC, Pc@GOC)
EQUIL
  2300.0  {self.initial_pressure:.1f}  {owc_depth:.1f}  0.0  2000.0  0.0  1  1  0  /

-- Request initial state output
RPTRST
  BASIC=2  FREQ=1  /
"""
        return solution

    def _generate_summary(self) -> str:
        """Generate SUMMARY section for output requests"""
        summary = """-- ================================================================
-- SUMMARY SECTION
-- Output requests
-- ================================================================

SUMMARY

-- Field totals
FOPR    -- Field oil production rate
FWPR    -- Field water production rate
FWIR    -- Field water injection rate
FOPT    -- Field cumulative oil production
FWPT    -- Field cumulative water production
FWIT    -- Field cumulative water injection
FWCT    -- Field water cut
FPR     -- Field average pressure

-- Well rates
WOPR    -- Well oil production rate
  /
WWPR    -- Well water production rate
  /
WWIR    -- Well water injection rate
  /
WBHP    -- Well bottom-hole pressure
  /

-- Cumulative
WOPT    -- Well cumulative oil
  /
WWPT    -- Well cumulative water
  /
WWIT    -- Well cumulative water injection
  /

-- Well water cut
WWCT
  /
"""
        return summary

    def _generate_schedule(self, scenario: dict) -> str:
        """Generate SCHEDULE section with time-varying controls"""
        injector_rates = np.array(scenario['injector_rates'])  # (n_periods, n_injectors)
        producer_bhps = np.array(scenario['producer_bhps'])    # (n_periods, n_producers)
        n_periods = scenario['n_periods']
        timestep_months = scenario['timestep_months']
        timestep_days = timestep_months * 30.4375  # Average days per month

        schedule = f"""-- ================================================================
-- SCHEDULE SECTION
-- Wells and time-varying controls
-- ================================================================

SCHEDULE

-- Report options
RPTRST
  BASIC=2  /

RPTSCHED
  PRES SWAT SOIL  /

-- ================================================================
-- WELL SPECIFICATIONS
-- ================================================================

WELSPECS
-- Well  Group  I  J  Depth  Phase
"""

        # Producer well specs
        for i in range(self.n_producers):
            grid_i, grid_j = self._coords_to_grid(
                self.producer_coords[i, 0],
                self.producer_coords[i, 1]
            )
            schedule += f"  'PROD{i:02d}'  'PROD'  {grid_i}  {grid_j}  1*  OIL  /\n"

        # Injector well specs
        for i in range(self.n_injectors):
            grid_i, grid_j = self._coords_to_grid(
                self.injector_coords[i, 0],
                self.injector_coords[i, 1]
            )
            schedule += f"  'INJ{i:02d}'   'INJ'   {grid_i}  {grid_j}  1*  WAT  /\n"

        schedule += "/\n\n"

        # Well completions
        schedule += """COMPDAT
-- Well  I  J  K1  K2  Status  SAT  TR  Diam  Kh  Skin  Dfact  Dir
"""

        # Producer completions
        for i in range(self.n_producers):
            grid_i, grid_j = self._coords_to_grid(
                self.producer_coords[i, 0],
                self.producer_coords[i, 1]
            )
            schedule += f"  'PROD{i:02d}'  {grid_i}  {grid_j}  1  1  OPEN  1*  1*  0.2  1*  0.0  /\n"

        # Injector completions
        for i in range(self.n_injectors):
            grid_i, grid_j = self._coords_to_grid(
                self.injector_coords[i, 0],
                self.injector_coords[i, 1]
            )
            schedule += f"  'INJ{i:02d}'   {grid_i}  {grid_j}  1  1  OPEN  1*  1*  0.2  1*  0.0  /\n"

        schedule += "/\n\n"

        # Time-varying controls for each period
        schedule += f"""-- ================================================================
-- TIME-VARYING CONTROLS
-- {n_periods} periods × {timestep_days:.1f} days = {n_periods * timestep_days:.0f} days (5 years)
-- ================================================================

"""

        for period in range(n_periods):
            period_start_months = period * timestep_months
            schedule += f"-- ================================================================\n"
            schedule += f"-- PERIOD {period+1}/{n_periods} (Month {period_start_months})\n"
            schedule += f"-- ================================================================\n\n"

            # Producer controls (BHP)
            schedule += "WCONPROD\n"
            schedule += "-- Well  Status  Ctrl  Orat  Wrat  Grat  Lrat  Resv  BHP\n"

            for i in range(self.n_producers):
                bhp = producer_bhps[period, i]

                # Check for shut-in (BHP > 900 indicates shut-in from edge cases)
                if bhp > 900.0:
                    schedule += f"  'PROD{i:02d}'  SHUT  BHP  5*  {self.initial_pressure:.1f}  /\n"
                else:
                    schedule += f"  'PROD{i:02d}'  OPEN  BHP  5*  {bhp:.2f}  /\n"

            schedule += "/\n\n"

            # Injector controls (RATE)
            schedule += "WCONINJE\n"
            schedule += "-- Well  Fluid  Status  Ctrl  Rate  Resv  BHP\n"

            for i in range(self.n_injectors):
                rate = injector_rates[period, i]
                schedule += f"  'INJ{i:02d}'   WAT  OPEN  RATE  {rate:.2f}  1*  {self.max_inj_pressure:.1f}  /\n"

            schedule += "/\n\n"

            # Timestep
            schedule += f"-- Advance {timestep_days:.1f} days\n"
            schedule += "TSTEP\n"
            schedule += f"  {timestep_days:.2f}  /\n\n"

        schedule += "END\n"

        return schedule

    def _format_array(self, arr: np.ndarray, items_per_line: int = 6) -> str:
        """Format numpy array for OPM deck"""
        output = ""
        for i, val in enumerate(arr):
            output += f"  {val:.6f}"
            if (i + 1) % items_per_line == 0:
                output += "\n"
        if len(arr) % items_per_line != 0:
            output += "\n"
        output += "  /\n"
        return output


def main():
    """Test deck generation for a single scenario"""
    import argparse

    parser = argparse.ArgumentParser(description='Generate OPM deck from scenario')
    parser.add_argument('--static-model', type=str,
                       default='enhanced_carbonate_model_optimized/static_model.npz',
                       help='Path to static model NPZ')
    parser.add_argument('--config', type=str,
                       default='well_groups_config.yaml',
                       help='Path to well groups config')
    parser.add_argument('--scenario', type=str,
                       default='scenarios/stage1_coarse/scenario_0001.json',
                       help='Path to scenario JSON')
    parser.add_argument('--output', type=str,
                       default='test_scenario_0001.DATA',
                       help='Output .DATA file path')

    args = parser.parse_args()

    print(f"\n{'='*70}")
    print("OPM DECK GENERATOR - SINGLE SCENARIO TEST")
    print(f"{'='*70}")

    # Initialize generator
    generator = ScenarioOPMDeckGenerator(args.static_model, args.config)

    # Generate deck
    generator.generate_deck_from_scenario(args.scenario, args.output)

    print(f"\n{'='*70}")
    print("✓ DECK GENERATION COMPLETE")
    print(f"{'='*70}")
    print(f"\nGenerated: {args.output}")
    print(f"File size: {Path(args.output).stat().st_size / 1024:.1f} KB")


if __name__ == "__main__":
    main()
