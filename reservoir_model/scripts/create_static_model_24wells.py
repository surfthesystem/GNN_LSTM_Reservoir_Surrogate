"""
Enhanced Static Model Generator with Optimal Well Placement (24P/6I)

Generates comprehensive static reservoir models with:
- Two well placement patterns: symmetric and geology-optimized
- Advanced carbonate geostatistics
- Smaller well markers in visualizations
- Complete property characterization

Author: Generated for OPM Flow Integration
Date: 2025-10-31
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import sys
import yaml
import argparse

# Add parent directory to path
sys.path.append(str(Path(__file__).parent))

from carbonate_geostatistics import CarbonateGeostatistics, CarbonateRockType
from optimal_well_placement import OptimalWellPlacement


class EnhancedStaticModel:
    """
    Generate enhanced static reservoir model with optimal well placement
    """

    def __init__(self, config_path: str, pattern_type: str = 'symmetric', seed: int = 42):
        """
        Initialize model generator

        Args:
            config_path: Path to YAML configuration file
            pattern_type: 'symmetric' or 'optimized'
            seed: Random seed for reproducibility
        """
        self.pattern_type = pattern_type
        self.seed = seed

        # Load configuration
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)

        # Extract parameters
        grid_config = self.config['reservoir']['grid']
        self.nx = grid_config['nx']
        self.ny = grid_config['ny']
        self.nz = grid_config['nz']
        self.dx = grid_config['dx']
        self.dy = grid_config['dy']
        self.dz = grid_config['dz']

        well_config = self.config['wells']
        self.n_producers = well_config['producers']['count']
        self.n_injectors = well_config['injectors']['count']
        self.min_spacing = well_config['producers']['min_spacing']

        print(f"\n{'='*70}")
        print("ENHANCED STATIC MODEL GENERATOR")
        print(f"{'='*70}")
        print(f"Pattern type: {pattern_type.upper()}")
        print(f"Grid: {self.nx} × {self.ny} × {self.nz}")
        print(f"Domain: {self.nx*self.dx:.0f}m × {self.ny*self.dy:.0f}m × {self.nz*self.dz:.0f}m")
        print(f"Wells: {self.n_producers} producers + {self.n_injectors} injectors")
        print(f"Random seed: {seed}")

        # Initialize components
        self.geo_model = None
        self.well_placer = None
        self.properties = {}
        self.wells = {}

    def generate(self, output_dir: str):
        """
        Generate complete static model

        Args:
            output_dir: Output directory for results
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        # Step 1: Initialize geostatistics model
        print(f"\n{'='*70}")
        print("STEP 1: INITIALIZE GEOSTATISTICS MODEL")
        print(f"{'='*70}")

        self.geo_model = CarbonateGeostatistics(
            nx=self.nx,
            ny=self.ny,
            dx=self.dx,
            dy=self.dy,
            seed=self.seed
        )

        # Step 2: Generate initial geological properties (without well conditioning)
        print(f"\n{'='*70}")
        print("STEP 2: GENERATE INITIAL GEOLOGICAL PROPERTIES")
        print(f"{'='*70}")

        # Get geostatistics parameters from config
        geo_params = self.config['reservoir']['geostatistics']
        facies_config = self.config['reservoir']['facies']

        facies_proportions = {
            'grainstone': facies_config['grainstone'],
            'packstone': facies_config['packstone'],
            'wackestone': facies_config['wackestone'],
            'mudstone': facies_config['mudstone']
        }

        # Generate facies
        print("\nGenerating facies field...")
        self.properties['facies'] = self.geo_model.generate_facies_field(
            facies_proportions=facies_proportions,
            correlation_length=geo_params['facies_correlation_length']
        )

        # Generate porosity (facies-dependent)
        print("Generating porosity field...")
        self.properties['porosity'] = self.geo_model.generate_porosity_field(
            use_facies=True,
            correlation_length=geo_params['porosity_correlation_length']
        )

        # Generate permeability (facies-dependent)
        print("Generating permeability field...")
        perm_x, perm_y, perm_z = self.geo_model.generate_permeability_field(
            anisotropy_ratio=geo_params['anisotropy_ratio'],
            correlation_length=geo_params['permeability_correlation_length']
        )
        self.properties['perm_x'] = perm_x
        self.properties['perm_y'] = perm_y
        self.properties['perm_z'] = perm_z

        # Generate fracture network
        print("Generating fracture network...")
        frac_intensity, frac_enhancement_x, frac_enhancement_y = self.geo_model.generate_fracture_network(
            fracture_density=geo_params['fracture_density'],
            orientation_mean=geo_params['fracture_orientation_mean'],
            orientation_std=geo_params['fracture_orientation_std']
        )
        self.properties['fracture_intensity'] = frac_intensity
        self.properties['fracture_enhancement_x'] = frac_enhancement_x
        self.properties['fracture_enhancement_y'] = frac_enhancement_y

        # Apply fracture enhancement to permeability fields
        self.properties['perm_x'] = perm_x * frac_enhancement_x
        self.properties['perm_y'] = perm_y * frac_enhancement_y

        # Step 3: Generate well locations
        print(f"\n{'='*70}")
        print("STEP 3: GENERATE WELL LOCATIONS")
        print(f"{'='*70}")

        self.well_placer = OptimalWellPlacement(
            nx=self.nx,
            ny=self.ny,
            dx=self.dx,
            dy=self.dy,
            seed=self.seed
        )

        if self.pattern_type == 'symmetric':
            prod_coords, inj_coords, prod_grid, inj_grid = self.well_placer.symmetric_pattern(
                n_producers=self.n_producers,
                n_injectors=self.n_injectors,
                min_spacing=self.min_spacing
            )
        elif self.pattern_type == 'optimized':
            prod_coords, inj_coords, prod_grid, inj_grid = self.well_placer.geology_optimized_pattern(
                n_producers=self.n_producers,
                n_injectors=self.n_injectors,
                facies_field=self.properties['facies'],
                porosity_field=self.properties['porosity'],
                permeability_field=self.properties['perm_x'],
                min_spacing=self.min_spacing
            )
        else:
            raise ValueError(f"Unknown pattern type: {self.pattern_type}")

        # Store well data
        self.wells = {
            'producer_coords': prod_coords,
            'injector_coords': inj_coords,
            'producer_grid': prod_grid,
            'injector_grid': inj_grid,
            'n_producers': self.n_producers,
            'n_injectors': self.n_injectors
        }

        # Step 4: Extract properties at well locations
        print(f"\n{'='*70}")
        print("STEP 4: EXTRACT PROPERTIES AT WELL LOCATIONS")
        print(f"{'='*70}")

        all_well_coords = np.vstack([prod_coords, inj_coords])
        n_wells = len(all_well_coords)

        well_properties = {
            'facies': np.zeros(n_wells, dtype=int),
            'porosity': np.zeros(n_wells),
            'perm_x': np.zeros(n_wells),
            'perm_y': np.zeros(n_wells),
            'perm_z': np.zeros(n_wells)
        }

        for w, (x, y) in enumerate(all_well_coords):
            # Convert to grid indices
            i = min(int(x / self.dx), self.nx - 1)
            j = min(int(y / self.dy), self.ny - 1)

            well_properties['facies'][w] = self.properties['facies'][i, j]
            well_properties['porosity'][w] = self.properties['porosity'][i, j]
            well_properties['perm_x'][w] = self.properties['perm_x'][i, j]
            well_properties['perm_y'][w] = self.properties['perm_y'][i, j]
            well_properties['perm_z'][w] = self.properties['perm_z'][i, j]

            facies_name, _ = CarbonateRockType.get_facies_properties(well_properties['facies'][w])
            well_type = "PROD" if w < self.n_producers else "INJ"
            well_idx = w if w < self.n_producers else w - self.n_producers

            print(f"  {well_type}{well_idx:02d}: {facies_name:12s} | "
                  f"φ={well_properties['porosity'][w]:.3f} | "
                  f"K_x={well_properties['perm_x'][w]:.1f} mD")

        self.wells['properties'] = well_properties

        # Step 5: Create visualizations
        print(f"\n{'='*70}")
        print("STEP 5: CREATE VISUALIZATIONS")
        print(f"{'='*70}")

        self._create_comprehensive_visualizations(output_path)

        # Step 6: Save data
        print(f"\n{'='*70}")
        print("STEP 6: SAVE DATA")
        print(f"{'='*70}")

        self._save_data(output_path)

        print(f"\n{'='*70}")
        print("STATIC MODEL GENERATION COMPLETE")
        print(f"{'='*70}")
        print(f"\nOutput directory: {output_path}")
        print(f"Pattern: {self.pattern_type}")
        print(f"Files:")
        print(f"  - comprehensive_static_properties.png (visualization)")
        print(f"  - static_model.npz (data)")
        print(f"  - model_summary.txt (statistics)")

    def _create_comprehensive_visualizations(self, output_path: Path):
        """
        Create 9-panel comprehensive visualization with SMALLER well markers
        """
        fig = plt.figure(figsize=(20, 12))

        # Smaller marker sizes (reduced from previous values)
        producer_marker_size = 25  # Reduced from ~100
        injector_marker_size = 35  # Reduced from ~150
        marker_linewidth = 0.8     # Reduced from 1.5

        # Panel 1: Facies
        ax1 = plt.subplot(3, 3, 1)
        facies_plot = ax1.imshow(self.properties['facies'].T, origin='lower',
                                cmap='tab10', vmin=1, vmax=4, aspect='auto')
        ax1.scatter(self.wells['producer_coords'][:, 0] / self.dx,
                   self.wells['producer_coords'][:, 1] / self.dy,
                   c='white', s=producer_marker_size, marker='o', edgecolors='black',
                   linewidths=marker_linewidth, alpha=0.9, label='Producers')
        ax1.scatter(self.wells['injector_coords'][:, 0] / self.dx,
                   self.wells['injector_coords'][:, 1] / self.dy,
                   c='red', s=injector_marker_size, marker='s', edgecolors='black',
                   linewidths=marker_linewidth, alpha=0.9, label='Injectors')
        ax1.set_title('Carbonate Facies', fontweight='bold', fontsize=11)
        ax1.set_xlabel('X (cells)', fontsize=9)
        ax1.set_ylabel('Y (cells)', fontsize=9)
        cbar1 = plt.colorbar(facies_plot, ax=ax1, ticks=[1, 2, 3, 4])
        cbar1.ax.set_yticklabels(['Grainstone', 'Packstone', 'Wackestone', 'Mudstone'], fontsize=8)
        ax1.legend(fontsize=7, loc='upper right')

        # Panel 2: Porosity
        ax2 = plt.subplot(3, 3, 2)
        por_plot = ax2.imshow(self.properties['porosity'].T, origin='lower',
                             cmap='viridis', aspect='auto')
        ax2.scatter(self.wells['producer_coords'][:, 0] / self.dx,
                   self.wells['producer_coords'][:, 1] / self.dy,
                   c='white', s=producer_marker_size, marker='o', edgecolors='black',
                   linewidths=marker_linewidth, alpha=0.9)
        ax2.scatter(self.wells['injector_coords'][:, 0] / self.dx,
                   self.wells['injector_coords'][:, 1] / self.dy,
                   c='red', s=injector_marker_size, marker='s', edgecolors='black',
                   linewidths=marker_linewidth, alpha=0.9)
        ax2.set_title('Porosity', fontweight='bold', fontsize=11)
        ax2.set_xlabel('X (cells)', fontsize=9)
        ax2.set_ylabel('Y (cells)', fontsize=9)
        plt.colorbar(por_plot, ax=ax2, label='Fraction')

        # Panel 3: Permeability X (log scale)
        ax3 = plt.subplot(3, 3, 3)
        perm_plot = ax3.imshow(np.log10(self.properties['perm_x'] + 1e-3).T, origin='lower',
                              cmap='jet', aspect='auto')
        ax3.scatter(self.wells['producer_coords'][:, 0] / self.dx,
                   self.wells['producer_coords'][:, 1] / self.dy,
                   c='white', s=producer_marker_size, marker='o', edgecolors='black',
                   linewidths=marker_linewidth, alpha=0.9)
        ax3.scatter(self.wells['injector_coords'][:, 0] / self.dx,
                   self.wells['injector_coords'][:, 1] / self.dy,
                   c='white', s=injector_marker_size, marker='s', edgecolors='black',
                   linewidths=marker_linewidth, alpha=0.9)
        ax3.set_title('Permeability X (log10)', fontweight='bold', fontsize=11)
        ax3.set_xlabel('X (cells)', fontsize=9)
        ax3.set_ylabel('Y (cells)', fontsize=9)
        cbar3 = plt.colorbar(perm_plot, ax=ax3, label='log10(mD)')

        # Panel 4: Permeability Y (log scale)
        ax4 = plt.subplot(3, 3, 4)
        perm_y_plot = ax4.imshow(np.log10(self.properties['perm_y'] + 1e-3).T, origin='lower',
                                cmap='jet', aspect='auto')
        ax4.scatter(self.wells['producer_coords'][:, 0] / self.dx,
                   self.wells['producer_coords'][:, 1] / self.dy,
                   c='white', s=producer_marker_size, marker='o', edgecolors='black',
                   linewidths=marker_linewidth, alpha=0.9)
        ax4.scatter(self.wells['injector_coords'][:, 0] / self.dx,
                   self.wells['injector_coords'][:, 1] / self.dy,
                   c='white', s=injector_marker_size, marker='s', edgecolors='black',
                   linewidths=marker_linewidth, alpha=0.9)
        ax4.set_title('Permeability Y (log10)', fontweight='bold', fontsize=11)
        ax4.set_xlabel('X (cells)', fontsize=9)
        ax4.set_ylabel('Y (cells)', fontsize=9)
        plt.colorbar(perm_y_plot, ax=ax4, label='log10(mD)')

        # Panel 5: Permeability Z (log scale)
        ax5 = plt.subplot(3, 3, 5)
        perm_z_plot = ax5.imshow(np.log10(self.properties['perm_z'] + 1e-3).T, origin='lower',
                                cmap='jet', aspect='auto')
        ax5.scatter(self.wells['producer_coords'][:, 0] / self.dx,
                   self.wells['producer_coords'][:, 1] / self.dy,
                   c='white', s=producer_marker_size, marker='o', edgecolors='black',
                   linewidths=marker_linewidth, alpha=0.9)
        ax5.scatter(self.wells['injector_coords'][:, 0] / self.dx,
                   self.wells['injector_coords'][:, 1] / self.dy,
                   c='white', s=injector_marker_size, marker='s', edgecolors='black',
                   linewidths=marker_linewidth, alpha=0.9)
        ax5.set_title('Permeability Z (log10)', fontweight='bold', fontsize=11)
        ax5.set_xlabel('X (cells)', fontsize=9)
        ax5.set_ylabel('Y (cells)', fontsize=9)
        plt.colorbar(perm_z_plot, ax=ax5, label='log10(mD)')

        # Panel 6: Fracture Intensity
        ax6 = plt.subplot(3, 3, 6)
        frac_plot = ax6.imshow(self.properties['fracture_intensity'].T, origin='lower',
                              cmap='Reds', aspect='auto')
        ax6.scatter(self.wells['producer_coords'][:, 0] / self.dx,
                   self.wells['producer_coords'][:, 1] / self.dy,
                   c='blue', s=producer_marker_size, marker='o', edgecolors='black',
                   linewidths=marker_linewidth, alpha=0.9)
        ax6.scatter(self.wells['injector_coords'][:, 0] / self.dx,
                   self.wells['injector_coords'][:, 1] / self.dy,
                   c='blue', s=injector_marker_size, marker='s', edgecolors='black',
                   linewidths=marker_linewidth, alpha=0.9)
        ax6.set_title('Fracture Intensity', fontweight='bold', fontsize=11)
        ax6.set_xlabel('X (cells)', fontsize=9)
        ax6.set_ylabel('Y (cells)', fontsize=9)
        plt.colorbar(frac_plot, ax=ax6, label='Intensity')

        # Panel 7: Property Statistics
        ax7 = plt.subplot(3, 3, 7)
        ax7.axis('off')

        stats_text = f"""RESERVOIR STATISTICS

Facies Distribution:
  Grainstone: {np.sum(self.properties['facies']==1)/self.nx/self.ny*100:.1f}%
  Packstone:  {np.sum(self.properties['facies']==2)/self.nx/self.ny*100:.1f}%
  Wackestone: {np.sum(self.properties['facies']==3)/self.nx/self.ny*100:.1f}%
  Mudstone:   {np.sum(self.properties['facies']==4)/self.nx/self.ny*100:.1f}%

Porosity:
  Mean: {np.mean(self.properties['porosity']):.3f}
  Std:  {np.std(self.properties['porosity']):.3f}
  Range: [{np.min(self.properties['porosity']):.3f}, {np.max(self.properties['porosity']):.3f}]

Permeability X (mD):
  Mean: {np.mean(self.properties['perm_x']):.1f}
  Std:  {np.std(self.properties['perm_x']):.1f}
  P10:  {np.percentile(self.properties['perm_x'], 10):.1f}
  P50:  {np.percentile(self.properties['perm_x'], 50):.1f}
  P90:  {np.percentile(self.properties['perm_x'], 90):.1f}

Anisotropy (Kz/Kx):
  Mean: {np.mean(self.properties['perm_z']/self.properties['perm_x']):.3f}

Fractures:
  Fractured cells: {np.sum(self.properties['fracture_intensity']>0)} ({np.sum(self.properties['fracture_intensity']>0)/self.nx/self.ny*100:.1f}%)
"""
        ax7.text(0.05, 0.95, stats_text, transform=ax7.transAxes,
                fontfamily='monospace', fontsize=8, verticalalignment='top')

        # Panel 8: Well Information
        ax8 = plt.subplot(3, 3, 8)
        ax8.axis('off')

        well_text = f"""WELL CONFIGURATION

Pattern: {self.pattern_type.upper()}

Wells:
  Producers:  {self.n_producers}
  Injectors:  {self.n_injectors}
  P/I Ratio:  {self.n_producers/self.n_injectors:.1f}:1

Spacing:
  Minimum:    {self.min_spacing:.0f} m

Domain:
  Size: {self.nx*self.dx:.0f}m × {self.ny*self.dy:.0f}m
  Area: {self.nx*self.dx*self.ny*self.dy/1e6:.2f} km²

Drainage per Producer:
  Area: {self.nx*self.dx*self.ny*self.dy/1e6/self.n_producers:.3f} km²
  Radius: {np.sqrt(self.nx*self.dx*self.ny*self.dy/self.n_producers/np.pi):.0f} m

Well Density:
  {(self.n_producers+self.n_injectors)/(self.nx*self.dx*self.ny*self.dy/1e6):.2f} wells/km²
"""
        ax8.text(0.05, 0.95, well_text, transform=ax8.transAxes,
                fontfamily='monospace', fontsize=8, verticalalignment='top')

        # Panel 9: Well Map (detailed)
        ax9 = plt.subplot(3, 3, 9)
        ax9.scatter(self.wells['producer_coords'][:, 0],
                   self.wells['producer_coords'][:, 1],
                   c='green', s=80, marker='o', edgecolors='black',
                   linewidths=1.5, alpha=0.7, label='Producers')
        ax9.scatter(self.wells['injector_coords'][:, 0],
                   self.wells['injector_coords'][:, 1],
                   c='blue', s=120, marker='s', edgecolors='black',
                   linewidths=1.5, alpha=0.7, label='Injectors')

        # Add well labels
        for i in range(self.n_producers):
            ax9.text(self.wells['producer_coords'][i, 0],
                    self.wells['producer_coords'][i, 1],
                    f'P{i+1}', fontsize=6, ha='center', va='center', color='white', weight='bold')

        for i in range(self.n_injectors):
            ax9.text(self.wells['injector_coords'][i, 0],
                    self.wells['injector_coords'][i, 1],
                    f'I{i+1}', fontsize=6, ha='center', va='center', color='white', weight='bold')

        ax9.set_xlim(0, self.nx * self.dx)
        ax9.set_ylim(0, self.ny * self.dy)
        ax9.set_xlabel('X (m)', fontsize=9)
        ax9.set_ylabel('Y (m)', fontsize=9)
        ax9.set_title('Well Map', fontweight='bold', fontsize=11)
        ax9.legend(fontsize=8)
        ax9.grid(True, alpha=0.3)
        ax9.set_aspect('equal')

        plt.suptitle(f'Enhanced Carbonate Reservoir Model - {self.pattern_type.upper()} Pattern',
                    fontsize=16, fontweight='bold', y=0.995)

        plt.tight_layout()
        plt.savefig(output_path / 'comprehensive_static_properties.png',
                   dpi=300, bbox_inches='tight')
        plt.close()

        print(f"  Saved: comprehensive_static_properties.png")

    def _save_data(self, output_path: Path):
        """
        Save all data to NPZ file
        """
        save_dict = {
            # Grid
            'nx': self.nx,
            'ny': self.ny,
            'nz': self.nz,
            'dx': self.dx,
            'dy': self.dy,
            'dz': self.dz,

            # Properties
            'facies': self.properties['facies'],
            'porosity': self.properties['porosity'],
            'perm_x': self.properties['perm_x'],
            'perm_y': self.properties['perm_y'],
            'perm_z': self.properties['perm_z'],
            'fracture_intensity': self.properties['fracture_intensity'],
            'fracture_enhancement_x': self.properties['fracture_enhancement_x'],
            'fracture_enhancement_y': self.properties['fracture_enhancement_y'],

            # Wells
            'n_producers': self.n_producers,
            'n_injectors': self.n_injectors,
            'producer_coords': self.wells['producer_coords'],
            'injector_coords': self.wells['injector_coords'],

            # Metadata
            'pattern_type': self.pattern_type,
            'seed': self.seed
        }

        np.savez_compressed(output_path / 'static_model.npz', **save_dict)
        print(f"  Saved: static_model.npz ({(output_path / 'static_model.npz').stat().st_size / 1024:.1f} KB)")

        # Save summary text
        summary_text = f"""ENHANCED CARBONATE RESERVOIR MODEL
{'='*70}

Configuration:
  Pattern type: {self.pattern_type}
  Random seed: {self.seed}

Grid:
  Dimensions: {self.nx} × {self.ny} × {self.nz}
  Cell size: {self.dx}m × {self.dy}m × {self.dz}m
  Domain: {self.nx*self.dx:.0f}m × {self.ny*self.dy:.0f}m × {self.nz*self.dz:.0f}m
  Area: {self.nx*self.dx*self.ny*self.dy/1e6:.2f} km²

Wells:
  Producers: {self.n_producers}
  Injectors: {self.n_injectors}
  P/I Ratio: {self.n_producers/self.n_injectors:.1f}:1
  Well density: {(self.n_producers+self.n_injectors)/(self.nx*self.dx*self.ny*self.dy/1e6):.2f} wells/km²

Reservoir Statistics:
  Porosity:
    Mean: {np.mean(self.properties['porosity']):.3f}
    Std: {np.std(self.properties['porosity']):.3f}
    Range: [{np.min(self.properties['porosity']):.3f}, {np.max(self.properties['porosity']):.3f}]

  Permeability X (mD):
    Mean: {np.mean(self.properties['perm_x']):.1f}
    Std: {np.std(self.properties['perm_x']):.1f}
    P10: {np.percentile(self.properties['perm_x'], 10):.1f}
    P50: {np.percentile(self.properties['perm_x'], 50):.1f}
    P90: {np.percentile(self.properties['perm_x'], 90):.1f}

  Anisotropy (Kz/Kx):
    Mean: {np.mean(self.properties['perm_z']/self.properties['perm_x']):.3f}

  Facies Distribution:
    Grainstone: {np.sum(self.properties['facies']==1)/self.nx/self.ny*100:.1f}%
    Packstone: {np.sum(self.properties['facies']==2)/self.nx/self.ny*100:.1f}%
    Wackestone: {np.sum(self.properties['facies']==3)/self.nx/self.ny*100:.1f}%
    Mudstone: {np.sum(self.properties['facies']==4)/self.nx/self.ny*100:.1f}%

  Fractures:
    Fractured cells: {np.sum(self.properties['fracture_intensity']>0)} ({np.sum(self.properties['fracture_intensity']>0)/self.nx/self.ny*100:.1f}%)
    Enhancement range X: [{np.min(self.properties['fracture_enhancement_x'][self.properties['fracture_intensity']>0]):.1f}, {np.max(self.properties['fracture_enhancement_x'][self.properties['fracture_intensity']>0]):.1f}]×
    Enhancement range Y: [{np.min(self.properties['fracture_enhancement_y'][self.properties['fracture_intensity']>0]):.1f}, {np.max(self.properties['fracture_enhancement_y'][self.properties['fracture_intensity']>0]):.1f}]×
    Anisotropy ratio (Kx/Ky): {np.mean(self.properties['perm_x']) / np.mean(self.properties['perm_y']):.2f}

    Explanation:
      Natural fractures dramatically increase permeability in carbonate reservoirs.
      In this model:
      • Fractures occur in oriented corridors (N45°E ± 20°)
      • Enhancement factor: 10-100× increase over matrix permeability
      • Anisotropic enhancement: Higher permeability parallel to fractures (NE-SW)
      • Lower permeability perpendicular to fractures (NW-SE)
      • Example: Matrix perm = 50 mD → Fractured = 500-5000 mD
      • Fractures control fluid flow pathways and well productivity
      • Critical for accurate production forecasting

Generated: {output_path}
{'='*70}
"""

        with open(output_path / 'model_summary.txt', 'w') as f:
            f.write(summary_text)

        print(f"  Saved: model_summary.txt")


def main():
    """Main execution"""
    parser = argparse.ArgumentParser(description='Generate enhanced static reservoir model')
    parser.add_argument('--config', type=str,
                       default='enhanced_reservoir_config.yaml',
                       help='Path to configuration file')
    parser.add_argument('--pattern', type=str, choices=['symmetric', 'optimized'],
                       default='symmetric',
                       help='Well placement pattern')
    parser.add_argument('--output', type=str,
                       default=None,
                       help='Output directory (default: auto-generated)')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed for reproducibility')

    args = parser.parse_args()

    # Auto-generate output directory name if not provided
    if args.output is None:
        args.output = f'enhanced_carbonate_model_{args.pattern}'

    print(f"\n{'='*70}")
    print("ENHANCED CARBONATE RESERVOIR MODEL GENERATOR")
    print(f"{'='*70}")
    print(f"Configuration: {args.config}")
    print(f"Pattern: {args.pattern}")
    print(f"Output: {args.output}")
    print(f"Seed: {args.seed}")

    # Generate model
    model = EnhancedStaticModel(
        config_path=args.config,
        pattern_type=args.pattern,
        seed=args.seed
    )

    model.generate(output_dir=args.output)

    print(f"\n{'='*70}")
    print("✓ MODEL GENERATION COMPLETE")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
