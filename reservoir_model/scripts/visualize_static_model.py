"""
Static Reservoir Model Visualization Script

Creates publication-quality visualizations of the static reservoir model properties.

Generates:
- 9-panel comprehensive overview (same as create_static_model_24wells.py)
- Individual figures for each property
- Cross-sections through wells
- Statistical summaries

Usage:
    python visualize_static_model.py [--npz PATH] [--output DIR]

Author: Generated for surrogate-modelling-1 project
Date: 2025-11-08
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
import argparse
from typing import Tuple, Optional


def load_static_model(npz_path: str) -> dict:
    """
    Load static model from NPZ file.

    Args:
        npz_path: Path to static_model.npz file

    Returns:
        data: Dict with all model properties
    """
    data = dict(np.load(npz_path))
    print(f"Loaded static model from: {npz_path}")
    print(f"Keys: {list(data.keys())}")
    return data


def create_property_maps(data: dict, output_path: Optional[str] = None):
    """
    Create 6-panel property maps visualization with better contrast.

    Panels (2x3 grid):
    1. Facies with well locations
    2. Porosity
    3. Permeability X
    4. Permeability Y
    5. Fracture intensity
    6. Well locations with permeability background

    Args:
        data: Static model data dict
        output_path: Optional path to save figure
    """
    print("Creating 6-panel property maps plot...")

    fig = plt.figure(figsize=(20, 13))

    # Extract data
    nx, ny = int(data['nx']), int(data['ny'])
    dx, dy = float(data['dx']), float(data['dy'])
    facies = data['facies']
    porosity = data['porosity']
    perm_x = data['perm_x']
    perm_y = data['perm_y']
    frac_intensity = data['fracture_intensity']

    # Well coordinates
    if 'producer_coords' in data and 'injector_coords' in data:
        prod_coords = data['producer_coords']
        inj_coords = data['injector_coords']
    else:
        prod_coords = None
        inj_coords = None

    # Create extent for plots (in meters)
    extent = [0, nx * dx, 0, ny * dy]

    # Facies names for legend
    facies_names = {1: 'Grainstone', 2: 'Packstone', 3: 'Wackestone', 4: 'Mudstone'}
    facies_colors = {1: '#FFD700', 2: '#FFA500', 3: '#FF6347', 4: '#8B4513'}

    # Panel 1: Facies with wells
    ax1 = plt.subplot(2, 3, 1)
    facies_rgba = np.zeros((nx, ny, 3))
    for code, color in facies_colors.items():
        mask = facies == code
        facies_rgba[mask] = np.array(plt.matplotlib.colors.to_rgb(color))
    ax1.imshow(facies_rgba.transpose(1, 0, 2), origin='lower', extent=extent, aspect='auto')
    if prod_coords is not None:
        ax1.scatter(prod_coords[:, 0], prod_coords[:, 1], c='blue', s=80, marker='o',
                   edgecolors='white', linewidths=2, label='Producers', zorder=10)
    if inj_coords is not None:
        ax1.scatter(inj_coords[:, 0], inj_coords[:, 1], c='red', s=120, marker='s',
                   edgecolors='white', linewidths=2, label='Injectors', zorder=10)
    ax1.set_title('Carbonate Facies (Dunham Classification)', fontsize=14, fontweight='bold')
    ax1.set_xlabel('X (m)', fontsize=12)
    ax1.set_ylabel('Y (m)', fontsize=12)
    # Add facies legend
    patches = [mpatches.Patch(color=facies_colors[i], label=facies_names[i]) for i in [1, 2, 3, 4]]
    ax1.legend(handles=patches, loc='lower left', fontsize=10, framealpha=0.9)

    # Panel 2: Porosity (better contrast with plasma_r)
    ax2 = plt.subplot(2, 3, 2)
    im2 = ax2.imshow(porosity.T, origin='lower', extent=extent, cmap='plasma',
                     vmin=0.08, vmax=0.28, aspect='auto')
    ax2.set_title(f'Porosity (mean={porosity.mean():.3f})', fontsize=14, fontweight='bold')
    ax2.set_xlabel('X (m)', fontsize=12)
    ax2.set_ylabel('Y (m)', fontsize=12)
    plt.colorbar(im2, ax=ax2, label='Porosity (fraction)', shrink=0.9)

    # Panel 3: Permeability X (better contrast with turbo)
    ax3 = plt.subplot(2, 3, 3)
    # Use tighter vmin/vmax for better contrast
    log_perm = np.log10(perm_x + 0.1)
    im3 = ax3.imshow(log_perm.T, origin='lower', extent=extent, cmap='turbo',
                     vmin=0, vmax=3.5, aspect='auto')
    ax3.set_title(f'Permeability X (mean={perm_x.mean():.1f} mD)', fontsize=14, fontweight='bold')
    ax3.set_xlabel('X (m)', fontsize=12)
    ax3.set_ylabel('Y (m)', fontsize=12)
    cb3 = plt.colorbar(im3, ax=ax3, label='log₁₀(Kx) [mD]', shrink=0.9)

    # Panel 4: Permeability Y (better contrast with turbo)
    ax4 = plt.subplot(2, 3, 4)
    log_perm_y = np.log10(perm_y + 0.1)
    im4 = ax4.imshow(log_perm_y.T, origin='lower', extent=extent, cmap='turbo',
                     vmin=0, vmax=3.5, aspect='auto')
    ax4.set_title(f'Permeability Y (mean={perm_y.mean():.1f} mD)', fontsize=14, fontweight='bold')
    ax4.set_xlabel('X (m)', fontsize=12)
    ax4.set_ylabel('Y (m)', fontsize=12)
    cb4 = plt.colorbar(im4, ax=ax4, label='log₁₀(Ky) [mD]', shrink=0.9)

    # Panel 5: Fracture Intensity (YlOrRd colormap for better visibility)
    ax5 = plt.subplot(2, 3, 5)
    im5 = ax5.imshow(frac_intensity.T, origin='lower', extent=extent, cmap='YlOrRd',
                     vmin=0, vmax=frac_intensity.max() * 1.2, aspect='auto')
    fractured_pct = (frac_intensity > 0).sum() / (nx * ny) * 100
    ax5.set_title(f'Fracture Intensity ({fractured_pct:.1f}% cells)', fontsize=14, fontweight='bold')
    ax5.set_xlabel('X (m)', fontsize=12)
    ax5.set_ylabel('Y (m)', fontsize=12)
    plt.colorbar(im5, ax=ax5, label='Intensity', shrink=0.9)

    # Panel 6: Well Quality Map (permeability background)
    ax6 = plt.subplot(2, 3, 6)
    # Show permeability as background with better contrast
    log_perm_bg = np.log10(perm_x + 0.1)
    im6 = ax6.imshow(log_perm_bg.T, origin='lower', extent=extent, cmap='gray_r',
                     vmin=0, vmax=3.5, alpha=0.7, aspect='auto')
    if prod_coords is not None:
        # Color producers by local permeability
        prod_i = (prod_coords[:, 0] / dx).astype(int)
        prod_j = (prod_coords[:, 1] / dy).astype(int)
        prod_i = np.clip(prod_i, 0, nx - 1)
        prod_j = np.clip(prod_j, 0, ny - 1)
        prod_perm = perm_x[prod_i, prod_j]

        scatter = ax6.scatter(prod_coords[:, 0], prod_coords[:, 1],
                            c=np.log10(prod_perm + 0.1), s=150, marker='o',
                            cmap='turbo', edgecolors='white', linewidths=2.5, zorder=10,
                            vmin=0, vmax=3.5)
        plt.colorbar(scatter, ax=ax6, label='log₁₀(Kx at producer) [mD]', shrink=0.9)

    if inj_coords is not None:
        ax6.scatter(inj_coords[:, 0], inj_coords[:, 1], c='red', s=200, marker='s',
                   edgecolors='white', linewidths=2.5, label='Injectors', zorder=10)

    ax6.set_title('Well Locations & Local Permeability', fontsize=14, fontweight='bold')
    ax6.set_xlabel('X (m)', fontsize=12)
    ax6.set_ylabel('Y (m)', fontsize=12)

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Saved property maps to: {output_path}")
    else:
        plt.show()

    plt.close()


def create_description_plot(data: dict, output_path: Optional[str] = None):
    """
    Create property descriptions and statistics plot.

    Contains:
    - Reservoir statistics
    - Fracture properties explanation
    - Model metadata

    Args:
        data: Static model data dict
        output_path: Optional path to save figure
    """
    print("Creating property descriptions plot...")

    fig = plt.figure(figsize=(16, 10))

    # Extract data for statistics
    nx, ny = int(data['nx']), int(data['ny'])
    dx, dy = float(data['dx']), float(data['dy'])
    facies = data['facies']
    porosity = data['porosity']
    perm_x = data['perm_x']
    perm_y = data['perm_y']
    perm_z = data['perm_z']
    frac_intensity = data['fracture_intensity']

    # Handle both old and new fracture enhancement formats
    if 'fracture_enhancement' in data:
        frac_enhancement = data['fracture_enhancement']
    elif 'fracture_enhancement_x' in data:
        frac_enhancement_x = data['fracture_enhancement_x']
        frac_enhancement_y = data['fracture_enhancement_y']
        # Use average for display purposes
        frac_enhancement = (frac_enhancement_x + frac_enhancement_y) / 2
    else:
        raise KeyError("No fracture enhancement data found")

    # Panel 1: Reservoir Statistics (left half)
    ax1 = plt.subplot(1, 2, 1)
    ax1.axis('off')

    fractured_pct = (frac_intensity > 0).sum() / (nx * ny) * 100

    stats_text = f"""
╔══════════════════════════════════════════════════════════╗
║          RESERVOIR MODEL STATISTICS                      ║
╚══════════════════════════════════════════════════════════╝

GRID DIMENSIONS
  Grid: {nx} × {ny} × {int(data['nz'])} cells
  Cell Size: {dx:.1f} × {dy:.1f} × {float(data['dz']):.1f} m
  Domain: {nx*dx:.0f} × {ny*dy:.0f} × {int(data['nz'])*float(data['dz']):.0f} m
  Total Volume: {nx*dx*ny*dy*int(data['nz'])*float(data['dz'])/1e9:.2f} km³

FACIES DISTRIBUTION (Dunham Classification)
  Grainstone:  {(facies==1).sum():5,} cells ({(facies==1).sum()/(nx*ny)*100:4.1f}%)
               High energy, excellent reservoir quality
  Packstone:   {(facies==2).sum():5,} cells ({(facies==2).sum()/(nx*ny)*100:4.1f}%)
               Moderate energy, good reservoir quality
  Wackestone:  {(facies==3).sum():5,} cells ({(facies==3).sum()/(nx*ny)*100:4.1f}%)
               Low energy, moderate reservoir quality
  Mudstone:    {(facies==4).sum():5,} cells ({(facies==4).sum()/(nx*ny)*100:4.1f}%)
               Very low energy, poor reservoir quality

POROSITY DISTRIBUTION
  Mean:        {porosity.mean():.3f}  ({porosity.mean()*100:.1f}%)
  Std Dev:     {porosity.std():.3f}
  Range:       [{porosity.min():.3f}, {porosity.max():.3f}]
  CV:          {porosity.std()/porosity.mean():.2f}

PERMEABILITY DISTRIBUTION (mD)
  Arithmetic Mean:  {perm_x.mean():.1f} mD
  Geometric Mean:   {np.exp(np.mean(np.log(perm_x + 0.1))):.1f} mD
  Median (P50):     {np.median(perm_x):.1f} mD
  Std Dev:          {perm_x.std():.1f} mD
  Range:            [{perm_x.min():.1f}, {perm_x.max():.1f}] mD
  P10 (low):        {np.percentile(perm_x, 10):.1f} mD
  P90 (high):       {np.percentile(perm_x, 90):.1f} mD

ANISOTROPY
  Kx/Ky Mean:  {(perm_x.mean()/perm_y.mean()):.4f}
  Kz/Kx Mean:  {(perm_z.mean()/perm_x.mean()):.4f}
  (Horizontal anisotropy from fractures, vertical from layering)

FRACTURES
  Fractured cells: {(frac_intensity>0).sum():,} ({fractured_pct:.1f}%)
  Enhancement:     {frac_enhancement[frac_intensity>0].min():.1f}-{frac_enhancement[frac_intensity>0].max():.1f}×
  Pattern:         Oriented corridors (N45°E ± 20°)
  Anisotropic flow: Higher perm parallel to fractures
"""

    if 'n_producers' in data and 'n_injectors' in data:
        stats_text += f"""
WELL CONFIGURATION
  Producers:   {int(data['n_producers'])} wells
  Injectors:   {int(data['n_injectors'])} wells
  P/I Ratio:   {int(data['n_producers'])/int(data['n_injectors']):.1f}:1
  Pattern:     {data['pattern_type']} (optimized)
"""

    if 'seed' in data:
        stats_text += f"""
METADATA
  Random Seed: {int(data['seed'])} (reproducible)
  Model Type:  Carbonate platform reservoir
  Geostat:     SGS + TGS + DFN
"""

    ax1.text(0.05, 0.95, stats_text, transform=ax1.transAxes,
            fontsize=11, verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.3, pad=1.0))

    # Panel 2: Fracture Properties (right half)
    ax2 = plt.subplot(1, 2, 2)
    ax2.axis('off')

    # Get fracture statistics
    frac_cells = frac_intensity > 0
    n_frac = frac_cells.sum()
    frac_pct = n_frac / (nx * ny) * 100

    if n_frac > 0:
        enh_min = frac_enhancement[frac_cells].min()
        enh_max = frac_enhancement[frac_cells].max()
        enh_mean = frac_enhancement[frac_cells].mean()

        # Calculate permeability increase examples
        matrix_perm_examples = [20, 50, 100, 200]

        fracture_text = f"""
╔══════════════════════════════════════════════════════════╗
║          FRACTURE PROPERTIES & IMPACT                    ║
╚══════════════════════════════════════════════════════════╝

OVERVIEW
  Natural fractures in carbonate reservoirs dramatically
  increase permeability and control fluid flow pathways.

DISTRIBUTION
  Fractured cells:  {n_frac:,} ({frac_pct:.1f}% of total)
  Pattern:          Oriented corridors (swarms)
  Orientation:      N45°E ± 20° (tectonic stress)
  Clustering:       Highly clustered (not random)

ENHANCEMENT FACTORS
  Minimum:  {enh_min:.1f}×
  Mean:     {enh_mean:.1f}×
  Maximum:  {enh_max:.1f}×

PERMEABILITY MULTIPLIER EXAMPLES

  Matrix K (mD)  →  Fractured K Range (mD)
  ──────────────────────────────────────────
"""
        for k_mat in matrix_perm_examples:
            k_frac_min = k_mat * enh_min
            k_frac_max = k_mat * enh_max
            fracture_text += f"       {k_mat:3.0f}       →    {k_frac_min:6.0f} - {k_frac_max:6.0f}\n"

        fracture_text += f"""
IMPACT ON RESERVOIR PERFORMANCE

  ✓ Creates preferential high-flow pathways
  ✓ Controls sweep efficiency patterns
  ✓ Affects water breakthrough timing
  ✓ Determines well productivity variation
  ✓ Critical for accurate production forecasts
  ✓ Increases reservoir connectivity

MODELING APPROACH
  Method:  Discrete Fracture Network (DFN) simplified
  Type:    Permeability multipliers (not explicit geometry)
  Spatial: Geostatistically generated corridors
  Seed:    {int(data['seed'])} (reproducible)
"""
    else:
        fracture_text = "\n\nFRACTURE PROPERTIES\n\nNo fractures in this model"

    ax2.text(0.05, 0.95, fracture_text, transform=ax2.transAxes,
            fontsize=11, verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3, pad=1.0))

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Saved description plot to: {output_path}")
    else:
        plt.show()

    plt.close()


def create_individual_plots(data: dict, output_dir: str):
    """
    Create individual plots for each property.

    Args:
        data: Static model data dict
        output_dir: Directory to save individual figures
    """
    print(f"Creating individual property plots in: {output_dir}")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    nx, ny = int(data['nx']), int(data['ny'])
    dx, dy = float(data['dx']), float(data['dy'])
    extent = [0, nx * dx, 0, ny * dy]

    # Facies plot
    fig, ax = plt.subplots(figsize=(10, 8))
    facies = data['facies']
    facies_colors = {1: '#FFD700', 2: '#FFA500', 3: '#FF6347', 4: '#8B4513'}
    facies_rgba = np.zeros((nx, ny, 3))
    for code, color in facies_colors.items():
        mask = facies == code
        facies_rgba[mask] = np.array(plt.matplotlib.colors.to_rgb(color))
    ax.imshow(facies_rgba.transpose(1, 0, 2), origin='lower', extent=extent, aspect='auto')
    ax.set_title('Carbonate Facies Distribution', fontsize=14, fontweight='bold')
    ax.set_xlabel('X (m)', fontsize=12)
    ax.set_ylabel('Y (m)', fontsize=12)
    plt.tight_layout()
    plt.savefig(output_dir / 'facies_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()

    # Porosity plot
    fig, ax = plt.subplots(figsize=(10, 8))
    porosity = data['porosity']
    im = ax.imshow(porosity.T, origin='lower', extent=extent, cmap='YlOrRd', aspect='auto')
    ax.set_title(f'Porosity Distribution (mean={porosity.mean():.3f})', fontsize=14, fontweight='bold')
    ax.set_xlabel('X (m)', fontsize=12)
    ax.set_ylabel('Y (m)', fontsize=12)
    plt.colorbar(im, ax=ax, label='Porosity (fraction)')
    plt.tight_layout()
    plt.savefig(output_dir / 'porosity_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()

    # Permeability X plot
    fig, ax = plt.subplots(figsize=(10, 8))
    perm_x = data['perm_x']
    im = ax.imshow(np.log10(perm_x + 0.1).T, origin='lower', extent=extent, cmap='viridis', aspect='auto')
    ax.set_title(f'Permeability X (mean={perm_x.mean():.1f} mD)', fontsize=14, fontweight='bold')
    ax.set_xlabel('X (m)', fontsize=12)
    ax.set_ylabel('Y (m)', fontsize=12)
    plt.colorbar(im, ax=ax, label='log₁₀(Kx) [mD]')
    plt.tight_layout()
    plt.savefig(output_dir / 'permeability_x.png', dpi=300, bbox_inches='tight')
    plt.close()

    # Fracture intensity plot
    fig, ax = plt.subplots(figsize=(10, 8))
    frac_intensity = data['fracture_intensity']
    fractured_pct = (frac_intensity > 0).sum() / (nx * ny) * 100
    im = ax.imshow(frac_intensity.T, origin='lower', extent=extent, cmap='Reds', aspect='auto')
    ax.set_title(f'Fracture Intensity ({fractured_pct:.1f}% cells fractured)', fontsize=14, fontweight='bold')
    ax.set_xlabel('X (m)', fontsize=12)
    ax.set_ylabel('Y (m)', fontsize=12)
    plt.colorbar(im, ax=ax, label='Fracture Intensity')
    plt.tight_layout()
    plt.savefig(output_dir / 'fracture_intensity.png', dpi=300, bbox_inches='tight')
    plt.close()

    print(f"  Created 4 individual property plots")


def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(description='Visualize static reservoir model')
    parser.add_argument('--npz', type=str,
                       default='reservoir_model/data/enhanced_carbonate_model_optimized/static_model.npz',
                       help='Path to static_model.npz file')
    parser.add_argument('--output', type=str,
                       default='reservoir_model/results/figures/',
                       help='Output directory for figures')
    parser.add_argument('--individual', action='store_true',
                       help='Create individual property plots')

    args = parser.parse_args()

    # Load data
    data = load_static_model(args.npz)

    # Create output directory
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Create property maps plot
    maps_path = output_dir / 'property_maps.png'
    create_property_maps(data, str(maps_path))

    # Create description plot
    description_path = output_dir / 'model_description.png'
    create_description_plot(data, str(description_path))

    # Create individual plots if requested
    if args.individual:
        individual_dir = output_dir / 'individual'
        create_individual_plots(data, str(individual_dir))

    print("\n" + "=" * 80)
    print("VISUALIZATION COMPLETE")
    print("=" * 80)
    print(f"Property maps: {maps_path}")
    print(f"Model description: {description_path}")
    if args.individual:
        print(f"Individual plots: {individual_dir}/")

    plt.show()


if __name__ == "__main__":
    main()
