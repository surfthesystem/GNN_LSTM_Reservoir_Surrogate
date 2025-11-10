#!/usr/bin/env python3
"""
OPM Simulation Results Visualization

Generates comprehensive plots for each simulation:
1. Saturation and pressure maps at 10 timesteps (2x5 grid)
2. Cumulative oil production per well
3. Cumulative water production per well
4. Cumulative water injection per injector well
5. Field-level cumulative oil and water production

Author: Generated for OPM Simulation Pipeline
Date: 2025-10-31
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import os
from pathlib import Path
import sys

# Try to import OPM I/O libraries
try:
    from ecl.summary import EclSum
    from ecl.grid import EclGrid
    from ecl.eclfile import EclFile
    HAS_ECL = True
except ImportError:
    HAS_ECL = False
    print("Warning: ecl (OPM Python) library not available. Trying resdata...")

try:
    from resdata.summary import Summary
    from resdata.grid import Grid
    from resdata.resfile import ResdataFile
    HAS_RESDATA = True
except ImportError:
    HAS_RESDATA = False
    print("Warning: resdata library not available. Trying opm.io...")

try:
    import opm.io
    HAS_OPM_IO = True
except ImportError:
    HAS_OPM_IO = False

if not (HAS_ECL or HAS_RESDATA or HAS_OPM_IO):
    print("ERROR: No OPM I/O library available. Please install one of:")
    print("  - pip install ecl")
    print("  - pip install resdata")
    print("  - pip install opm")
    sys.exit(1)


class OPMResultsVisualizer:
    """Visualize OPM simulation results"""

    def __init__(self, scenario_path: str, output_dir: str = None):
        """
        Initialize visualizer

        Args:
            scenario_path: Path to scenario results directory
            output_dir: Directory to save plots (default: scenario_path/plots)
        """
        self.scenario_path = Path(scenario_path)
        self.scenario_name = self.scenario_path.name

        if output_dir is None:
            self.output_dir = self.scenario_path / "plots"
        else:
            self.output_dir = Path(output_dir)

        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Find result files
        self.base_name = self.scenario_name
        self.unsmry_file = self.scenario_path / f"{self.base_name}.UNSMRY"
        self.unrst_file = self.scenario_path / f"{self.base_name}.UNRST"
        self.egrid_file = self.scenario_path / f"{self.base_name}.EGRID"
        self.data_file = self.scenario_path.parent.parent / "opm_decks" / f"{self.base_name}.DATA"

        # Load data
        self._load_summary()
        self._load_grid()
        self._load_restart()
        self._load_well_locations()

    def _load_summary(self):
        """Load summary data (well time-series)"""
        if not self.unsmry_file.exists():
            raise FileNotFoundError(f"Summary file not found: {self.unsmry_file}")

        if HAS_RESDATA:
            self.summary = Summary(str(self.unsmry_file))
        elif HAS_ECL:
            self.summary = EclSum(str(self.unsmry_file))
        else:
            raise RuntimeError("No suitable library for reading summary files")

        # Get time information
        self.times = self.summary.numpy_dates if hasattr(self.summary, 'numpy_dates') else self.summary.get_dates()
        self.num_timesteps = len(self.times)

        print(f"Loaded summary data: {self.num_timesteps} timesteps")

    def _load_grid(self):
        """Load grid geometry"""
        if not self.egrid_file.exists():
            print(f"Warning: Grid file not found: {self.egrid_file}")
            self.grid = None
            return

        if HAS_RESDATA:
            self.grid = Grid(str(self.egrid_file))
        elif HAS_ECL:
            self.grid = EclGrid(str(self.egrid_file))
        else:
            self.grid = None

        if self.grid:
            self.nx = self.grid.getNX()
            self.ny = self.grid.getNY()
            self.nz = self.grid.getNZ()
            print(f"Loaded grid: {self.nx} x {self.ny} x {self.nz}")
        else:
            # Default for our case
            self.nx, self.ny, self.nz = 100, 100, 1
            print(f"Using default grid: {self.nx} x {self.ny} x {self.nz}")

    def _load_restart(self):
        """Load restart data (grid properties at different times)"""
        if not self.unrst_file.exists():
            print(f"Warning: Restart file not found: {self.unrst_file}")
            self.restart = None
            return

        if HAS_RESDATA:
            self.restart = ResdataFile(str(self.unrst_file))
        elif HAS_ECL:
            self.restart = EclFile(str(self.unrst_file))
        else:
            self.restart = None

        if self.restart:
            print(f"Loaded restart data")

    def _load_well_locations(self):
        """Parse well locations from DATA file"""
        self.producer_locs = {}
        self.injector_locs = {}

        if not self.data_file.exists():
            print(f"Warning: DATA file not found: {self.data_file}")
            return

        try:
            with open(self.data_file, 'r') as f:
                in_welspecs = False
                for line in f:
                    line = line.strip()

                    # Check if we're entering WELSPECS section
                    if line.startswith('WELSPECS'):
                        in_welspecs = True
                        continue

                    # Check if we're leaving WELSPECS section
                    if in_welspecs and (line.startswith('/') and not "'" in line):
                        break

                    # Parse well specifications
                    if in_welspecs and "'" in line:
                        # Parse line like: 'PROD00'  'PROD'  62  46  1*  OIL  /
                        parts = line.split()
                        if len(parts) >= 4:
                            well_name = parts[0].strip("'")
                            i_coord = int(parts[2])  # I coordinate (1-based)
                            j_coord = int(parts[3])  # J coordinate (1-based)

                            # Store location (convert to 0-based indexing)
                            if well_name.startswith('PROD'):
                                self.producer_locs[well_name] = (i_coord - 1, j_coord - 1)
                            elif well_name.startswith('INJ'):
                                self.injector_locs[well_name] = (i_coord - 1, j_coord - 1)

            print(f"Loaded {len(self.producer_locs)} producers and {len(self.injector_locs)} injectors")

        except Exception as e:
            print(f"Warning: Could not parse well locations: {e}")

    def get_well_names(self, well_type='PROD'):
        """Get list of well names"""
        # Get all keys
        if hasattr(self.summary, 'keys'):
            keys = self.summary.keys()
        else:
            keys = self.summary.keys()

        # Find well names from WOPR or WWIR keys
        wells = set()
        prefix = 'WOPR:' if well_type == 'PROD' else 'WWIR:'

        for key in keys:
            if key.startswith(prefix):
                well_name = key.split(':')[1]
                wells.add(well_name)

        return sorted(list(wells))

    def get_summary_vector(self, key: str):
        """Get summary vector data"""
        if hasattr(self.summary, 'numpy_vector'):
            return self.summary.numpy_vector(key)
        else:
            return np.array(self.summary.get_values(key))

    def visualize_maps(self):
        """Generate separate saturation and pressure maps at 10 timesteps"""
        if self.restart is None:
            print("Skipping maps - no restart data available")
            return

        # Get number of report steps from restart file
        if hasattr(self.restart, 'num_report_steps'):
            num_restart_steps = self.restart.num_report_steps()
        else:
            # Count SWAT keywords
            swat_list = self.restart.iget_kw('SWAT', 0)
            num_restart_steps = len(swat_list) if isinstance(swat_list, list) else 1

        # Get simulation times for labeling
        times = self.summary.numpy_dates
        # Convert numpy datetime64 to days
        time_deltas = times - times[0]
        time_days = time_deltas / np.timedelta64(1, 'D')  # Convert to float days
        time_months = time_days / 30.44  # Convert to months

        # Select 10 timesteps evenly spaced (10% to 100%)
        # Use indices 1 to num_restart_steps-1 to get 10%, 20%, ..., 100%
        timestep_indices = np.linspace(int(num_restart_steps*0.1), num_restart_steps-1, 10, dtype=int)

        # Grid spacing (meters)
        dx = 50.0  # 50m per cell
        dy = 50.0
        extent = [0, self.nx * dx, 0, self.ny * dy]  # [xmin, xmax, ymin, ymax] in meters

        # Convert well locations to meters
        # NOTE: Eclipse stores data in column-major order, so after reshape(nx, ny, nz),
        # the array is indexed as [j, i, k]. After transpose .T, it becomes [i, j].
        # imshow(array.T, origin='lower') plots array.T[i, j] at position (j, i) in plot coordinates.
        # Therefore, Eclipse (I, J) maps to plot (X, Y) as: X = J*dx, Y = I*dy (SWAPPED!)
        producer_coords_m = [(j * dx, i * dy) for i, j in self.producer_locs.values()]
        injector_coords_m = [(j * dx, i * dy) for i, j in self.injector_locs.values()]

        # First pass: Calculate global min/max for saturation colorbars
        swat_values = []
        for ts_idx in timestep_indices:
            try:
                swat_list = self.restart.iget_kw('SWAT', 0)

                if isinstance(swat_list, list):
                    swat_kw = swat_list[ts_idx]
                else:
                    swat_kw = swat_list

                if hasattr(swat_kw, 'numpy_view'):
                    swat_arr = swat_kw.numpy_view()
                elif hasattr(swat_kw, 'numpy_copy'):
                    swat_arr = swat_kw.numpy_copy()
                else:
                    swat_arr = np.array([swat_kw[i] for i in range(len(swat_kw))])

                swat_2d = swat_arr.reshape(self.nx, self.ny, self.nz)[:, :, 0]
                swat_values.append(swat_2d.min())
                swat_values.append(swat_2d.max())
            except Exception as e:
                print(f"    Warning: Could not read SWAT at timestep {ts_idx}: {e}")
                continue

        if swat_values:
            swat_min_raw = min(swat_values)
            swat_max_raw = max(swat_values)

            # Add small buffer to avoid edge effects
            swat_range = swat_max_raw - swat_min_raw
            swat_min = max(0.0, swat_min_raw - 0.02 * swat_range)
            swat_max = min(1.0, swat_max_raw + 0.02 * swat_range)

            print(f"  Saturation actual range: [{swat_min_raw:.3f}, {swat_max_raw:.3f}], colorbar: [{swat_min:.3f}, {swat_max:.3f}]")
        else:
            # Fallback defaults
            swat_min, swat_max = 0.2, 0.8
            print(f"  Saturation: Using fallback range [{swat_min:.3f}, {swat_max:.3f}] (no data found)")

        # ========== SATURATION MAPS ==========
        fig_sat, axes_sat = plt.subplots(2, 5, figsize=(24, 10))
        fig_sat.suptitle(f'{self.scenario_name} - Water Saturation Evolution\n'
                        f'Total Duration: {time_months[-1]:.1f} months',
                        fontsize=16, fontweight='bold')

        for idx, ts_idx in enumerate(timestep_indices):
            row = idx // 5
            col = idx % 5
            ax = axes_sat[row, col]

            # Get data at this timestep
            try:
                if HAS_RESDATA or HAS_ECL:
                    swat_list = self.restart.iget_kw('SWAT', 0)

                    if isinstance(swat_list, list):
                        swat_kw = swat_list[ts_idx]
                    else:
                        swat_kw = swat_list

                    if hasattr(swat_kw, 'numpy_view'):
                        swat_arr = swat_kw.numpy_view()
                    elif hasattr(swat_kw, 'numpy_copy'):
                        swat_arr = swat_kw.numpy_copy()
                    else:
                        swat_arr = np.array([swat_kw[i] for i in range(len(swat_kw))])

                    # Reshape to grid
                    swat_2d = swat_arr.reshape(self.nx, self.ny, self.nz)[:, :, 0]
                else:
                    continue

                # Plot saturation with extent in meters and dynamic colorbar
                im = ax.imshow(swat_2d.T, origin='lower', cmap='Blues',
                              vmin=swat_min, vmax=swat_max, extent=extent, aspect='equal')

                # Calculate percentage and time
                pct = (idx + 1) * 10
                time_mo = time_months[min(ts_idx, len(time_months)-1)]

                ax.set_title(f'{pct}% ({time_mo:.1f} months)', fontsize=12, fontweight='bold')
                ax.set_xlabel('X (m)', fontsize=10)
                ax.set_ylabel('Y (m)', fontsize=10)
                ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)

                # Overlay well locations
                if producer_coords_m:
                    prod_x = [coord[0] for coord in producer_coords_m]
                    prod_y = [coord[1] for coord in producer_coords_m]
                    ax.scatter(prod_x, prod_y, c='green', marker='o', s=80,
                             edgecolors='black', linewidths=1.5, label='Producers', zorder=5)

                if injector_coords_m:
                    inj_x = [coord[0] for coord in injector_coords_m]
                    inj_y = [coord[1] for coord in injector_coords_m]
                    ax.scatter(inj_x, inj_y, c='red', marker='^', s=120,
                             edgecolors='black', linewidths=1.5, label='Injectors', zorder=5)

                # Add legend on first subplot only
                if idx == 0:
                    ax.legend(loc='upper left', fontsize=8, framealpha=0.9)

                # Add colorbar
                if col == 4:
                    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
                    cbar.set_label('Water Saturation', fontsize=10)

            except Exception as e:
                print(f"Warning: Could not plot saturation timestep {ts_idx}: {e}")
                continue

        plt.tight_layout()
        output_file = self.output_dir / f"{self.scenario_name}_saturation_maps.png"
        plt.savefig(output_file, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved saturation maps: {output_file}")

        # First pass: Calculate global min/max for pressure colorbars
        pres_values = []
        for ts_idx in timestep_indices:
            try:
                pressure_list = self.restart.iget_kw('PRESSURE', 0)

                if isinstance(pressure_list, list):
                    pressure_kw = pressure_list[ts_idx]
                else:
                    pressure_kw = pressure_list

                if hasattr(pressure_kw, 'numpy_view'):
                    pres_arr = pressure_kw.numpy_view()
                elif hasattr(pressure_kw, 'numpy_copy'):
                    pres_arr = pressure_kw.numpy_copy()
                else:
                    pres_arr = np.array([pressure_kw[i] for i in range(len(pressure_kw))])

                pres_2d = pres_arr.reshape(self.nx, self.ny, self.nz)[:, :, 0]
                pres_values.append(pres_2d.min())
                pres_values.append(pres_2d.max())
            except Exception as e:
                print(f"    Warning: Could not read PRESSURE at timestep {ts_idx}: {e}")
                continue

        if pres_values:
            pres_min_raw = min(pres_values)
            pres_max_raw = max(pres_values)

            # Add small buffer to avoid edge effects
            pres_range = pres_max_raw - pres_min_raw
            pres_min = max(0.0, pres_min_raw - 0.02 * pres_range)
            pres_max = pres_max_raw + 0.02 * pres_range

            print(f"  Pressure actual range: [{pres_min_raw:.1f}, {pres_max_raw:.1f}] bara, colorbar: [{pres_min:.1f}, {pres_max:.1f}] bara")
        else:
            # Fallback defaults
            pres_min, pres_max = 150.0, 280.0
            print(f"  Pressure: Using fallback range [{pres_min:.1f}, {pres_max:.1f}] bara (no data found)")

        # ========== PRESSURE MAPS ==========
        fig_pres, axes_pres = plt.subplots(2, 5, figsize=(24, 10))
        fig_pres.suptitle(f'{self.scenario_name} - Pressure Evolution\n'
                         f'Total Duration: {time_months[-1]:.1f} months',
                         fontsize=16, fontweight='bold')

        for idx, ts_idx in enumerate(timestep_indices):
            row = idx // 5
            col = idx % 5
            ax = axes_pres[row, col]

            # Get data at this timestep
            try:
                if HAS_RESDATA or HAS_ECL:
                    pressure_list = self.restart.iget_kw('PRESSURE', 0)

                    if isinstance(pressure_list, list):
                        pressure_kw = pressure_list[ts_idx]
                    else:
                        pressure_kw = pressure_list

                    if hasattr(pressure_kw, 'numpy_view'):
                        pres_arr = pressure_kw.numpy_view()
                    elif hasattr(pressure_kw, 'numpy_copy'):
                        pres_arr = pressure_kw.numpy_copy()
                    else:
                        pres_arr = np.array([pressure_kw[i] for i in range(len(pressure_kw))])

                    # Reshape to grid
                    pres_2d = pres_arr.reshape(self.nx, self.ny, self.nz)[:, :, 0]
                else:
                    continue

                # Plot pressure with extent in meters and dynamic colorbar
                im = ax.imshow(pres_2d.T, origin='lower', cmap='RdYlBu_r',
                              vmin=pres_min, vmax=pres_max, extent=extent, aspect='equal')

                # Calculate percentage and time
                pct = (idx + 1) * 10
                time_mo = time_months[min(ts_idx, len(time_months)-1)]

                ax.set_title(f'{pct}% ({time_mo:.1f} months)', fontsize=12, fontweight='bold')
                ax.set_xlabel('X (m)', fontsize=10)
                ax.set_ylabel('Y (m)', fontsize=10)
                ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)

                # Overlay well locations
                if producer_coords_m:
                    prod_x = [coord[0] for coord in producer_coords_m]
                    prod_y = [coord[1] for coord in producer_coords_m]
                    ax.scatter(prod_x, prod_y, c='green', marker='o', s=80,
                             edgecolors='black', linewidths=1.5, label='Producers', zorder=5)

                if injector_coords_m:
                    inj_x = [coord[0] for coord in injector_coords_m]
                    inj_y = [coord[1] for coord in injector_coords_m]
                    ax.scatter(inj_x, inj_y, c='red', marker='^', s=120,
                             edgecolors='black', linewidths=1.5, label='Injectors', zorder=5)

                # Add legend on first subplot only
                if idx == 0:
                    ax.legend(loc='upper left', fontsize=8, framealpha=0.9)

                # Add colorbar
                if col == 4:
                    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
                    cbar.set_label('Pressure (bar)', fontsize=10)

            except Exception as e:
                print(f"Warning: Could not plot pressure timestep {ts_idx}: {e}")
                continue

        plt.tight_layout()
        output_file = self.output_dir / f"{self.scenario_name}_pressure_maps.png"
        plt.savefig(output_file, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved pressure maps: {output_file}")

    def visualize_well_production(self):
        """Generate cumulative production charts per well (oil and water)"""
        producers = self.get_well_names('PROD')

        if not producers:
            print("No producers found")
            return

        # Create figure with 2 subplots
        fig, axes = plt.subplots(2, 1, figsize=(14, 10))
        fig.suptitle(f'{self.scenario_name} - Well Production', fontsize=14, fontweight='bold')

        # Time in days
        time_days = np.arange(len(self.times)) * (365.25 * 5 / len(self.times))  # Approximate

        # Oil production
        ax_oil = axes[0]
        for well in producers:
            key = f'WOPT:{well}'
            try:
                data = self.get_summary_vector(key)
                ax_oil.plot(time_days, data/1000, label=well, linewidth=1.5)  # Convert to thousand sm3
            except:
                pass

        ax_oil.set_xlabel('Time (days)', fontsize=11)
        ax_oil.set_ylabel('Cumulative Oil Production (Ksm³)', fontsize=11)
        ax_oil.set_title('Cumulative Oil Production by Well', fontsize=12)
        ax_oil.grid(True, alpha=0.3)
        ax_oil.legend(ncol=4, fontsize=8, loc='upper left')

        # Water production
        ax_wat = axes[1]
        for well in producers:
            key = f'WWPT:{well}'
            try:
                data = self.get_summary_vector(key)
                ax_wat.plot(time_days, data/1000, label=well, linewidth=1.5)  # Convert to thousand sm3
            except:
                pass

        ax_wat.set_xlabel('Time (days)', fontsize=11)
        ax_wat.set_ylabel('Cumulative Water Production (Ksm³)', fontsize=11)
        ax_wat.set_title('Cumulative Water Production by Well', fontsize=12)
        ax_wat.grid(True, alpha=0.3)
        ax_wat.legend(ncol=4, fontsize=8, loc='upper left')

        # Save figure
        output_file = self.output_dir / f"{self.scenario_name}_well_production.png"
        plt.savefig(output_file, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved well production: {output_file}")

    def visualize_well_injection(self):
        """Generate cumulative injection chart per injector well"""
        injectors = self.get_well_names('INJ')

        if not injectors:
            print("No injectors found")
            return

        # Create figure
        fig, ax = plt.subplots(1, 1, figsize=(14, 6))
        fig.suptitle(f'{self.scenario_name} - Well Injection', fontsize=14, fontweight='bold')

        # Time in days
        time_days = np.arange(len(self.times)) * (365.25 * 5 / len(self.times))

        for well in injectors:
            key = f'WWIT:{well}'
            try:
                data = self.get_summary_vector(key)
                ax.plot(time_days, data/1000, label=well, linewidth=2)  # Convert to thousand sm3
            except:
                pass

        ax.set_xlabel('Time (days)', fontsize=11)
        ax.set_ylabel('Cumulative Water Injection (Ksm³)', fontsize=11)
        ax.set_title('Cumulative Water Injection by Well', fontsize=12)
        ax.grid(True, alpha=0.3)
        ax.legend(ncol=3, fontsize=10, loc='upper left')

        # Save figure
        output_file = self.output_dir / f"{self.scenario_name}_well_injection.png"
        plt.savefig(output_file, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved well injection: {output_file}")

    def visualize_injection_rates(self):
        """Generate injection rate chart for all injectors (rates, not cumulative)"""
        injectors = self.get_well_names('INJ')

        if not injectors:
            print("No injectors found")
            return

        # Create figure
        fig, ax = plt.subplots(1, 1, figsize=(14, 6))
        fig.suptitle(f'{self.scenario_name} - Injection Rates', fontsize=14, fontweight='bold')

        # Time in days
        time_days = np.arange(len(self.times)) * (365.25 * 5 / len(self.times))

        for well in injectors:
            key = f'WWIR:{well}'  # Water injection rate (not total)
            try:
                data = self.get_summary_vector(key)
                ax.plot(time_days, data, label=well, linewidth=2)  # m3/day
            except:
                print(f"Warning: Could not get injection rate for {well}")

        ax.set_xlabel('Time (days)', fontsize=12)
        ax.set_ylabel('Injection Rate (m³/day)', fontsize=12)
        ax.set_title('Water Injection Rates by Well', fontsize=12)
        ax.grid(True, alpha=0.3)
        ax.legend(ncol=2, fontsize=10, loc='upper right')

        # Save figure
        output_file = self.output_dir / f"{self.scenario_name}_injection_rates.png"
        plt.savefig(output_file, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved injection rates: {output_file}")

    def visualize_field_totals(self):
        """Generate field-level cumulative production chart"""
        fig, ax = plt.subplots(1, 1, figsize=(14, 6))
        fig.suptitle(f'{self.scenario_name} - Field Totals', fontsize=14, fontweight='bold')

        # Time in days
        time_days = np.arange(len(self.times)) * (365.25 * 5 / len(self.times))

        # Field oil production
        try:
            fopt = self.get_summary_vector('FOPT')
            ax.plot(time_days, fopt/1000, label='Cumulative Oil Production', linewidth=2.5, color='green')
        except:
            print("Warning: FOPT not found")

        # Field water production
        try:
            fwpt = self.get_summary_vector('FWPT')
            ax.plot(time_days, fwpt/1000, label='Cumulative Water Production', linewidth=2.5, color='blue')
        except:
            print("Warning: FWPT not found")

        # Field water injection
        try:
            fwit = self.get_summary_vector('FWIT')
            ax.plot(time_days, fwit/1000, label='Cumulative Water Injection', linewidth=2.5, color='red', linestyle='--')
        except:
            print("Warning: FWIT not found")

        ax.set_xlabel('Time (days)', fontsize=12)
        ax.set_ylabel('Cumulative Volume (Ksm³)', fontsize=12)
        ax.set_title('Field-Level Cumulative Production and Injection', fontsize=13, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=11, loc='upper left')

        # Save figure
        output_file = self.output_dir / f"{self.scenario_name}_field_totals.png"
        plt.savefig(output_file, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved field totals: {output_file}")

    def generate_all_plots(self):
        """Generate all visualization plots"""
        print(f"\nGenerating plots for {self.scenario_name}...")

        try:
            self.visualize_maps()
        except Exception as e:
            print(f"Error generating maps: {e}")

        try:
            self.visualize_well_production()
        except Exception as e:
            print(f"Error generating well production: {e}")

        try:
            self.visualize_well_injection()
        except Exception as e:
            print(f"Error generating well injection: {e}")

        try:
            self.visualize_injection_rates()
        except Exception as e:
            print(f"Error generating injection rates: {e}")

        try:
            self.visualize_field_totals()
        except Exception as e:
            print(f"Error generating field totals: {e}")

        print(f"Completed plots for {self.scenario_name}")


def main():
    """Main function to process all scenarios"""
    import argparse

    parser = argparse.ArgumentParser(description='Visualize OPM simulation results')
    parser.add_argument('--scenario', type=str, help='Single scenario directory to process')
    parser.add_argument('--all', action='store_true', help='Process all scenarios')
    parser.add_argument('--results-dir', type=str, default='simulation_results',
                       help='Base directory containing simulation results')
    parser.add_argument('--output-dir', type=str, default=None,
                       help='Output directory for plots (default: scenario_path/plots)')

    args = parser.parse_args()

    if args.scenario:
        # Process single scenario
        visualizer = OPMResultsVisualizer(args.scenario, args.output_dir)
        visualizer.generate_all_plots()

    elif args.all:
        # Process all scenarios
        results_dir = Path(args.results_dir)
        scenarios = sorted([d for d in results_dir.iterdir() if d.is_dir() and d.name.startswith('SCENARIO_')])

        print(f"Found {len(scenarios)} scenarios to process")

        for i, scenario_dir in enumerate(scenarios, 1):
            print(f"\n[{i}/{len(scenarios)}] Processing {scenario_dir.name}...")
            try:
                visualizer = OPMResultsVisualizer(scenario_dir, args.output_dir)
                visualizer.generate_all_plots()
            except Exception as e:
                print(f"ERROR processing {scenario_dir.name}: {e}")
                continue

        print(f"\nCompleted visualization for {len(scenarios)} scenarios")

    else:
        parser.print_help()


if __name__ == '__main__':
    main()
