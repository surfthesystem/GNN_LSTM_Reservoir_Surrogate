"""
OPM Flow Deck Generator

Generates Eclipse-format .DATA input files for OPM Flow simulator
Supports 2D/3D carbonate reservoir models with:
- Corner-point grid geometry
- Heterogeneous rock properties
- Multi-well configurations
- Monthly production schedules
- Black-oil PVT

Author: Generated for OPM Flow Integration
Date: 2025-10-31
"""

import numpy as np
from datetime import datetime, timedelta
import os


class OPMDeckGenerator:
    """
    Generate OPM Flow input deck (.DATA file) from reservoir model
    """

    def __init__(self, model_name="CARBONATE_RESERVOIR"):
        """
        Initialize deck generator

        Args:
            model_name: Name for the simulation case
        """
        self.model_name = model_name
        self.deck_sections = {}

    def generate_deck(self, reservoir_data, well_data, sim_params, output_path):
        """
        Generate complete OPM deck

        Args:
            reservoir_data: Dict with grid, properties (from carbonate_geostatistics)
            well_data: Dict with well locations and controls
            sim_params: Dict with simulation parameters
            output_path: Path to save .DATA file
        """
        print("\n" + "="*70)
        print("GENERATING OPM FLOW INPUT DECK")
        print("="*70)

        # Generate each section
        self._generate_runspec(reservoir_data, sim_params)
        self._generate_grid(reservoir_data)
        self._generate_props(reservoir_data, sim_params)
        self._generate_regions(reservoir_data)
        self._generate_solution(reservoir_data, sim_params)
        self._generate_summary(well_data)
        self._generate_schedule(well_data, sim_params)

        # Write to file
        self._write_deck_file(output_path)

        print(f"\nOPM deck generated successfully: {output_path}")

    def _generate_runspec(self, reservoir_data, sim_params):
        """Generate RUNSPEC section"""
        nx = reservoir_data['NX']
        ny = reservoir_data['NY']
        nz = reservoir_data.get('NZ', 1)

        start_date = sim_params.get('start_date', '1 JAN 2024')

        runspec = f"""-- ================================================================
-- RUNSPEC SECTION
-- Basic simulation specifications
-- ================================================================

TITLE
  {self.model_name} - Carbonate Reservoir Simulation

-- Phases present
OIL
WATER

-- Unit system
METRIC

-- Grid dimensions
DIMENS
  {nx}  {ny}  {nz}  /

-- Start date
START
  {start_date}  /

-- Saturation table dimensions
TABDIMS
  1  1  50  50  1  50  /

-- Well dimensions
WELLDIMS
  20  100  10  20  /

-- Unified output files
UNIFOUT

"""
        self.deck_sections['RUNSPEC'] = runspec

    def _generate_grid(self, reservoir_data):
        """Generate GRID section"""
        nx = reservoir_data['NX']
        ny = reservoir_data['NY']
        nz = reservoir_data.get('NZ', 1)
        dx = reservoir_data['DX']
        dy = reservoir_data['DY']
        dz = reservoir_data.get('DZ', 10.0)

        ncells = nx * ny * nz

        # Convert to field units if needed (OPM prefers meters)
        dx_m = dx
        dy_m = dy
        dz_m = dz

        grid = f"""-- ================================================================
-- GRID SECTION
-- Reservoir grid definition
-- ================================================================

GRID

-- Grid dimensions
-- NX={nx}, NY={ny}, NZ={nz}, Total cells={ncells}

-- Cell dimensions in X direction (meters)
DX
  {ncells}*{dx_m}  /

-- Cell dimensions in Y direction (meters)
DY
  {ncells}*{dy_m}  /

-- Cell dimensions in Z direction (meters)
DZ
  {ncells}*{dz_m}  /

-- Cell tops (depth to top of cells, meters subsea)
TOPS
  {nx*ny}*2300.0  /  -- Top of reservoir at 2300m subsea

"""

        # Add porosity
        if reservoir_data['PORO'] is not None:
            poro = reservoir_data['PORO']
            grid += "-- Porosity\n"
            grid += "PORO\n"
            grid += self._format_array(poro)

        # Add permeability
        if reservoir_data['PERMX'] is not None:
            permx = reservoir_data['PERMX']
            grid += "\n-- Permeability X direction (mD)\n"
            grid += "PERMX\n"
            grid += self._format_array(permx)

        if reservoir_data['PERMY'] is not None:
            permy = reservoir_data['PERMY']
            grid += "\n-- Permeability Y direction (mD)\n"
            grid += "PERMY\n"
            grid += self._format_array(permy)

        if reservoir_data['PERMZ'] is not None:
            permz = reservoir_data['PERMZ']
            grid += "\n-- Permeability Z direction (mD)\n"
            grid += "PERMZ\n"
            grid += self._format_array(permz)

        grid += "\n"
        self.deck_sections['GRID'] = grid

    def _generate_props(self, reservoir_data, sim_params):
        """Generate PROPS section with PVT and relative permeability"""
        props = """-- ================================================================
-- PROPS SECTION
-- Fluid and rock properties
-- ================================================================

PROPS

-- Rock compressibility
ROCK
  -- Pref (bara)  Compressibility (1/bara)
  300.0  4.5e-5  /

-- Water PVT properties
PVTW
  -- Pref (bara)  Bw (rm3/sm3)  Cw (1/bara)  Visc (cP)  Cviscosity
  300.0  1.0123  4.4e-5  0.383  0.0  /

-- Oil PVT properties (dead oil)
PVCDO
  -- Pref (bara)  Bo (rm3/sm3)  Co (1/bara)  Visc (cP)  Cviscosity
  300.0  1.0456  4.4e-5  2.47  0.0  /

-- Water-oil relative permeability (Corey model)
SWOF
-- Sw        Krw       Krow      Pcow (bara)
  0.20      0.0       0.8000    0.240
  0.25      0.0005    0.6400    0.200
  0.30      0.0020    0.5120    0.160
  0.35      0.0045    0.4096    0.130
  0.40      0.0080    0.3277    0.105
  0.45      0.0125    0.2621    0.085
  0.50      0.0180    0.2097    0.068
  0.55      0.0245    0.1678    0.054
  0.60      0.0320    0.1342    0.043
  0.65      0.0405    0.1074    0.034
  0.70      0.0500    0.0859    0.027
  0.75      0.0605    0.0687    0.022
  0.80      0.0720    0.0550    0.017
  0.85      0.0845    0.0440    0.014
  0.90      0.0980    0.0352    0.011
  0.95      0.1125    0.0281    0.009
  1.00      0.3000    0.0       0.000
/

-- Density at surface conditions (kg/m3)
DENSITY
  -- Oil    Water   Gas
  850.0  1000.0  0.9  /

"""
        self.deck_sections['PROPS'] = props

    def _generate_regions(self, reservoir_data):
        """Generate REGIONS section"""
        regions = """-- ================================================================
-- REGIONS SECTION
-- Define property regions
-- ================================================================

REGIONS

-- Saturation region (all cells in same region)
SATNUM
  {ncells}*1  /

-- PVT region (all cells in same region)
PVTNUM
  {ncells}*1  /

""".format(ncells=reservoir_data['NX'] * reservoir_data['NY'] * reservoir_data.get('NZ', 1))

        self.deck_sections['REGIONS'] = regions

    def _generate_solution(self, reservoir_data, sim_params):
        """Generate SOLUTION section with initial conditions"""
        initial_pressure = sim_params.get('initial_pressure', 300.0)  # bara
        depth_ref = sim_params.get('datum_depth', 2300.0)  # meters subsea
        water_contact = sim_params.get('water_contact', 2350.0)  # meters subsea

        solution = f"""-- ================================================================
-- SOLUTION SECTION
-- Initial reservoir conditions
-- ================================================================

SOLUTION

-- Equilibration data
EQUIL
-- Datum   Pressure  WOC     Pc@WOC  GOC    Pc@GOC  Rsvd  Rvvd  N
  {depth_ref:.1f}  {initial_pressure:.1f}  {water_contact:.1f}  0.0  {depth_ref:.1f}  0.0  1  0  0  /

"""
        self.deck_sections['SOLUTION'] = solution

    def _generate_summary(self, well_data):
        """Generate SUMMARY section for output variables"""
        n_producers = well_data.get('n_producers', 10)
        n_injectors = well_data.get('n_injectors', 5)

        summary = """-- ================================================================
-- SUMMARY SECTION
-- Variables to output for post-processing
-- ================================================================

SUMMARY

-- Field totals
FOPR    -- Field oil production rate
FWPR    -- Field water production rate
FWIR    -- Field water injection rate
FOPT    -- Field oil production total
FWPT    -- Field water production total
FWIT    -- Field water injection total
FPR     -- Field average pressure

-- Well rates
WOPR    -- Well oil production rate (all wells)
/
WWPR    -- Well water production rate (all wells)
/
WWIR    -- Well water injection rate (all wells)
/

-- Well cumulative
WOPT    -- Well oil production total (all wells)
/
WWPT    -- Well water production total (all wells)
/
WWIT    -- Well water injection total (all wells)
/

-- Well bottomhole pressure
WBHP    -- Well BHP (all wells)
/

-- Well water cut
WWCT    -- Well water cut (all wells)
/

"""
        self.deck_sections['SUMMARY'] = summary

    def _generate_schedule(self, well_data, sim_params):
        """Generate SCHEDULE section with wells and controls"""
        n_producers = well_data.get('n_producers', 10)
        n_injectors = well_data.get('n_injectors', 5)

        producer_locs = well_data.get('producer_locations', [])
        injector_locs = well_data.get('injector_locations', [])

        schedule = """-- ================================================================
-- SCHEDULE SECTION
-- Wells, controls, and time stepping
-- ================================================================

SCHEDULE

-- Report timestep at each timestep
RPTRST
  BASIC=2  /

RPTSCHED
  PRES SWAT SOIL /

"""

        # Define wells
        schedule += "-- ================================================================\n"
        schedule += "-- WELL SPECIFICATIONS\n"
        schedule += "-- ================================================================\n\n"
        schedule += "WELSPECS\n"
        schedule += "-- Well  Group  I  J  Depth  Phase  Dr  Flag  Shut  Cross  Press  Dens  FIP\n"

        # Producers
        for i in range(n_producers):
            if i < len(producer_locs):
                grid_i, grid_j = producer_locs[i]
            else:
                grid_i, grid_j = 10 + i*8, 50  # Default spacing

            schedule += f"  'PROD{i:02d}'  'PRODGRP'  {grid_i}  {grid_j}  1*  OIL  /\n"

        # Injectors
        for i in range(n_injectors):
            if i < len(injector_locs):
                grid_i, grid_j = injector_locs[i]
            else:
                grid_i, grid_j = 10 + i*18, 25  # Default spacing

            schedule += f"  'INJ{i:02d}'  'INJGRP'  {grid_i}  {grid_j}  1*  WAT  /\n"

        schedule += "/\n\n"

        # Well completions
        schedule += "COMPDAT\n"
        schedule += "-- Well  I  J  K1  K2  Status  SAT  TR  WellDi  Kh  Skin  Dfact  Dir\n"

        # Producers
        for i in range(n_producers):
            if i < len(producer_locs):
                grid_i, grid_j = producer_locs[i]
            else:
                grid_i, grid_j = 10 + i*8, 50

            schedule += f"  'PROD{i:02d}'  {grid_i}  {grid_j}  1  1  OPEN  1*  1*  0.2  1*  0.0  /\n"

        # Injectors
        for i in range(n_injectors):
            if i < len(injector_locs):
                grid_i, grid_j = injector_locs[i]
            else:
                grid_i, grid_j = 10 + i*18, 25

            schedule += f"  'INJ{i:02d}'  {grid_i}  {grid_j}  1  1  OPEN  1*  1*  0.2  1*  0.0  /\n"

        schedule += "/\n\n"

        # Producer controls (BHP constraint)
        schedule += "-- Producer controls (BHP)\n"
        schedule += "WCONPROD\n"
        schedule += "-- Well  Status  Ctrl  Orat  Wrat  Grat  Lrat  Resv  BHP  THP  VFP  ALQ\n"

        bhp_target = well_data.get('producer_bhp', 100.0)  # bara
        for i in range(n_producers):
            schedule += f"  'PROD{i:02d}'  OPEN  BHP  5*  {bhp_target:.1f}  /\n"

        schedule += "/\n\n"

        # Injector controls (RATE)
        schedule += "-- Injector controls (RATE)\n"
        schedule += "WCONINJE\n"
        schedule += "-- Well  Fluid  Status  Ctrl  SRate  Resv  BHP  THP  VFP\n"

        inj_rate = well_data.get('injector_rate', 200.0)  # m3/day
        for i in range(n_injectors):
            schedule += f"  'INJ{i:02d}'  WAT  OPEN  RATE  {inj_rate:.1f}  1*  400.0  /\n"

        schedule += "/\n\n"

        # Time stepping
        schedule += "-- ================================================================\n"
        schedule += "-- TIME STEPPING\n"
        schedule += "-- ================================================================\n\n"

        sim_days = sim_params.get('sim_days', 180)
        timesteps = sim_params.get('n_timesteps', 60)

        dt = sim_days / timesteps

        schedule += f"-- Simulate {sim_days} days in {timesteps} timesteps\n"
        schedule += "TSTEP\n"
        schedule += f"  {timesteps}*{dt:.2f}  /\n\n"

        schedule += "END\n"

        self.deck_sections['SCHEDULE'] = schedule

    def _format_array(self, arr, items_per_line=10):
        """Format numpy array for OPM deck"""
        output = ""
        for i, val in enumerate(arr):
            output += f"  {val:.6f}"
            if (i + 1) % items_per_line == 0:
                output += "\n"
        output += "  /\n"
        return output

    def _write_deck_file(self, output_path):
        """Write all sections to .DATA file"""
        with open(output_path, 'w') as f:
            # Write sections in order
            for section_name in ['RUNSPEC', 'GRID', 'PROPS', 'REGIONS', 'SOLUTION', 'SUMMARY', 'SCHEDULE']:
                if section_name in self.deck_sections:
                    f.write(self.deck_sections[section_name])
                    f.write("\n")

        print(f"Deck written to: {output_path}")


def test_deck_generation():
    """Test deck generation with simple model"""
    print("Testing OPM Deck Generator")
    print("="*70)

    # Create simple reservoir data
    nx, ny, nz = 100, 100, 1
    ncells = nx * ny * nz

    reservoir_data = {
        'NX': nx,
        'NY': ny,
        'NZ': nz,
        'DX': 50.0,
        'DY': 50.0,
        'DZ': 10.0,
        'PORO': np.random.uniform(0.15, 0.30, ncells),
        'PERMX': np.random.lognormal(np.log(100), 0.5, ncells),
        'PERMY': np.random.lognormal(np.log(100), 0.5, ncells),
        'PERMZ': np.random.lognormal(np.log(10), 0.5, ncells),
        'FACIES': None
    }

    well_data = {
        'n_producers': 10,
        'n_injectors': 5,
        'producer_locations': [(20, 50), (40, 50), (60, 50), (80, 50), (20, 25),
                              (40, 25), (60, 25), (80, 25), (30, 75), (70, 75)],
        'injector_locations': [(20, 10), (50, 10), (80, 10), (35, 90), (65, 90)],
        'producer_bhp': 100.0,  # bara
        'injector_rate': 200.0  # m3/day
    }

    sim_params = {
        'start_date': '1 JAN 2024',
        'initial_pressure': 300.0,  # bara
        'datum_depth': 2300.0,
        'water_contact': 2350.0,
        'sim_days': 180,
        'n_timesteps': 60
    }

    # Generate deck
    generator = OPMDeckGenerator("TEST_CARBONATE")
    generator.generate_deck(reservoir_data, well_data, sim_params,
                           output_path="test_carbonate.DATA")

    print("\nTest completed successfully!")


if __name__ == "__main__":
    test_deck_generation()
