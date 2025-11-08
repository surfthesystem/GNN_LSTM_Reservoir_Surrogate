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


def create_comprehensive_plot(data: dict, output_path: Optional[str] = None):
    """
    Create 9-panel comprehensive visualization.

    Panels:
    1. Facies with well locations
    2. Porosity
    3. Permeability X
    4. Permeability Y
    5. Permeability Z
    6. Fracture intensity
    7. Fracture properties explanation (with perm examples)
    8. Reservoir statistics
    9. Well map with property background

    Args:
        data: Static model data dict
        output_path: Optional path to save figure
    """
    print("Creating comprehensive 9-panel plot...")

    fig = plt.figure(figsize=(18, 12))

    # Extract data
    nx, ny = int(data['nx']), int(data['ny'])
    dx, dy = float(data['dx']), float(data['dy'])
    facies = data['facies']
    porosity = data['porosity']
    perm_x = data['perm_x']
    perm_y = data['perm_y']
    perm_z = data['perm_z']
    frac_intensity = data['fracture_intensity']
    frac_enhancement = data['fracture_enhancement']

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
    ax1 = plt.subplot(3, 3, 1)
    facies_rgba = np.zeros((nx, ny, 3))
    for code, color in facies_colors.items():
        mask = facies == code
        facies_rgba[mask] = np.array(plt.matplotlib.colors.to_rgb(color))
    ax1.imshow(facies_rgba.transpose(1, 0, 2), origin='lower', extent=extent, aspect='auto')
    if prod_coords is not None:
        ax1.scatter(prod_coords[:, 0], prod_coords[:, 1], c='blue', s=50, marker='o',
                   edgecolors='white', linewidths=1.5, label='Producers', zorder=10)
    if inj_coords is not None:
        ax1.scatter(inj_coords[:, 0], inj_coords[:, 1], c='red', s=100, marker='s',
                   edgecolors='white', linewidths=1.5, label='Injectors', zorder=10)
    ax1.set_title('Carbonate Facies (Dunham)', fontsize=12, fontweight='bold')
    ax1.set_xlabel('X (m)')
    ax1.set_ylabel('Y (m)')
    if prod_coords is not None or inj_coords is not None:
        ax1.legend(loc='upper right', fontsize=8)
    # Add facies legend
    patches = [mpatches.Patch(color=facies_colors[i], label=facies_names[i]) for i in [1, 2, 3, 4]]
    ax1.legend(handles=patches, loc='lower left', fontsize=8, framealpha=0.9)

    # Panel 2: Porosity
    ax2 = plt.subplot(3, 3, 2)
    im2 = ax2.imshow(porosity.T, origin='lower', extent=extent, cmap='YlOrRd', vmin=0.05, vmax=0.30, aspect='auto')
    ax2.set_title(f'Porosity (mean={porosity.mean():.3f})', fontsize=12, fontweight='bold')
    ax2.set_xlabel('X (m)')
    ax2.set_ylabel('Y (m)')
    plt.colorbar(im2, ax=ax2, label='Porosity (fraction)', shrink=0.8)

    # Panel 3: Permeability X
    ax3 = plt.subplot(3, 3, 3)
    im3 = ax3.imshow(np.log10(perm_x + 0.1).T, origin='lower', extent=extent, cmap='viridis', aspect='auto')
    ax3.set_title(f'Permeability X (mean={perm_x.mean():.1f} mD)', fontsize=12, fontweight='bold')
    ax3.set_xlabel('X (m)')
    ax3.set_ylabel('Y (m)')
    cb3 = plt.colorbar(im3, ax=ax3, label='log₁₀(Kx) [mD]', shrink=0.8)

    # Panel 4: Permeability Y
    ax4 = plt.subplot(3, 3, 4)
    im4 = ax4.imshow(np.log10(perm_y + 0.1).T, origin='lower', extent=extent, cmap='viridis', aspect='auto')
    ax4.set_title(f'Permeability Y (mean={perm_y.mean():.1f} mD)', fontsize=12, fontweight='bold')
    ax4.set_xlabel('X (m)')
    ax4.set_ylabel('Y (m)')
    cb4 = plt.colorbar(im4, ax=ax4, label='log₁₀(Ky) [mD]', shrink=0.8)

    # Panel 5: Permeability Z
    ax5 = plt.subplot(3, 3, 5)
    im5 = ax5.imshow(np.log10(perm_z + 0.01).T, origin='lower', extent=extent, cmap='plasma', aspect='auto')
    ax5.set_title(f'Permeability Z (mean={perm_z.mean():.1f} mD)', fontsize=12, fontweight='bold')
    ax5.set_xlabel('X (m)')
    ax5.set_ylabel('Y (m)')
    anisotropy = perm_z.mean() / perm_x.mean()
    cb5 = plt.colorbar(im5, ax=ax5, label=f'log₁₀(Kz) [mD], Kz/Kx={anisotropy:.3f}', shrink=0.8)

    # Panel 6: Fracture Intensity
    ax6 = plt.subplot(3, 3, 6)
    im6 = ax6.imshow(frac_intensity.T, origin='lower', extent=extent, cmap='Reds', aspect='auto')
    fractured_pct = (frac_intensity > 0).sum() / (nx * ny) * 100
    ax6.set_title(f'Fracture Intensity ({fractured_pct:.1f}% cells)', fontsize=12, fontweight='bold')
    ax6.set_xlabel('X (m)')
    ax6.set_ylabel('Y (m)')
    plt.colorbar(im6, ax=ax6, label='Intensity', shrink=0.8)

    # Panel 7: Fracture Properties Explanation
    ax7 = plt.subplot(3, 3, 7)
    ax7.axis('off')

    # Get fracture statistics
    frac_cells = frac_intensity > 0
    n_frac = frac_cells.sum()
    frac_pct = n_frac / (nx * ny) * 100

    if n_frac > 0:
        enh_min = frac_enhancement[frac_cells].min()
        enh_max = frac_enhancement[frac_cells].max()
        enh_mean = frac_enhancement[frac_cells].mean()

        # Calculate permeability increase examples
        matrix_perm_low = 50   # mD
        matrix_perm_high = 200  # mD
        frac_perm_low_min = matrix_perm_low * enh_min
        frac_perm_low_max = matrix_perm_low * enh_max
        frac_perm_high_min = matrix_perm_high * enh_min
        frac_perm_high_max = matrix_perm_high * enh_max

        fracture_text = f"""
FRACTURE PROPERTIES

Natural fractures dramatically increase
permeability in carbonate reservoirs.

Distribution:
  Fractured cells: {n_frac:,} ({frac_pct:.1f}%)
  Pattern: Oriented corridors
  Orientation: N45°E ± 20°

Enhancement Factor:
  Range: {enh_min:.1f}× to {enh_max:.1f}×
  Mean:  {enh_mean:.1f}×

Permeability Examples:

  Matrix → Fractured
  ────────────────────
  {matrix_perm_low:3.0f} mD → {frac_perm_low_min:5.0f}-{frac_perm_low_max:5.0f} mD
  {matrix_perm_high:3.0f} mD → {frac_perm_high_min:5.0f}-{frac_perm_high_max:5.0f} mD

Impact on Flow:
  • Creates preferential flow paths
  • Controls sweep efficiency
  • Affects breakthrough timing
  • Critical for production forecasts
"""
    else:
        fracture_text = "\nFRACTURE PROPERTIES\n\nNo fractures in this model"

    ax7.text(0.05, 0.95, fracture_text, transform=ax7.transAxes,
            fontsize=9, verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    # Panel 8: Statistics
    ax8 = plt.subplot(3, 3, 8)
    ax8.axis('off')

    stats_text = f"""
RESERVOIR STATISTICS

Grid: {nx} × {ny} × {int(data['nz'])} cells
Cell Size: {dx:.1f} × {dy:.1f} × {float(data['dz']):.1f} m
Domain: {nx*dx:.0f} × {ny*dy:.0f} × {int(data['nz'])*float(data['dz']):.0f} m

Facies Distribution:
  Grainstone:  {(facies==1).sum():5,} cells ({(facies==1).sum()/(nx*ny)*100:4.1f}%)
  Packstone:   {(facies==2).sum():5,} cells ({(facies==2).sum()/(nx*ny)*100:4.1f}%)
  Wackestone:  {(facies==3).sum():5,} cells ({(facies==3).sum()/(nx*ny)*100:4.1f}%)
  Mudstone:    {(facies==4).sum():5,} cells ({(facies==4).sum()/(nx*ny)*100:4.1f}%)

Porosity:
  Mean:   {porosity.mean():.3f}
  Std:    {porosity.std():.3f}
  Range:  [{porosity.min():.3f}, {porosity.max():.3f}]

Permeability X (mD):
  Mean:   {perm_x.mean():.1f}
  Median: {np.median(perm_x):.1f}
  Std:    {perm_x.std():.1f}
  Range:  [{perm_x.min():.1f}, {perm_x.max():.1f}]

Anisotropy (Kz/Kx):
  Mean: {(perm_z.mean()/perm_x.mean()):.4f}

Fractures:
  Fractured cells: {(frac_intensity>0).sum():,} ({fractured_pct:.1f}%)
  Enhancement range: [{frac_enhancement[frac_intensity>0].min():.1f}, {frac_enhancement[frac_intensity>0].max():.1f}]×
  (See panel 7 for detailed fracture properties)
"""

    if 'n_producers' in data and 'n_injectors' in data:
        stats_text += f"""
Wells:
  Producers: {int(data['n_producers'])}
  Injectors: {int(data['n_injectors'])}
  P/I Ratio: {int(data['n_producers'])/int(data['n_injectors']):.1f}:1
  Pattern:   {data['pattern_type']}
"""

    if 'seed' in data:
        stats_text += f"""
Metadata:
  Random Seed: {int(data['seed'])}
"""

    ax8.text(0.05, 0.95, stats_text, transform=ax8.transAxes,
            fontsize=9, verticalalignment='top', fontfamily='monospace')

    # Panel 9: Well Quality Map
    ax9 = plt.subplot(3, 3, 9)
    # Show permeability as background
    im9 = ax9.imshow(np.log10(perm_x + 0.1).T, origin='lower', extent=extent, cmap='gray', alpha=0.5, aspect='auto')
    if prod_coords is not None:
        # Color producers by local permeability
        prod_i = (prod_coords[:, 0] / dx).astype(int)
        prod_j = (prod_coords[:, 1] / dy).astype(int)
        prod_i = np.clip(prod_i, 0, nx - 1)
        prod_j = np.clip(prod_j, 0, ny - 1)
        prod_perm = perm_x[prod_i, prod_j]

        scatter = ax9.scatter(prod_coords[:, 0], prod_coords[:, 1],
                            c=np.log10(prod_perm + 0.1), s=100, marker='o',
                            cmap='viridis', edgecolors='white', linewidths=2, zorder=10,
                            vmin=np.log10(perm_x.min() + 0.1), vmax=np.log10(perm_x.max() + 0.1))
        plt.colorbar(scatter, ax=ax9, label='log₁₀(Kx at producer) [mD]', shrink=0.8)

    if inj_coords is not None:
        ax9.scatter(inj_coords[:, 0], inj_coords[:, 1], c='red', s=150, marker='s',
                   edgecolors='white', linewidths=2, label='Injectors', zorder=10)

    ax9.set_title('Well Quality Map', fontsize=12, fontweight='bold')
    ax9.set_xlabel('X (m)')
    ax9.set_ylabel('Y (m)')

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Saved comprehensive plot to: {output_path}")

    return fig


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

    # Create comprehensive plot
    comprehensive_path = output_dir / 'static_model_comprehensive.png'
    create_comprehensive_plot(data, str(comprehensive_path))

    # Create individual plots if requested
    if args.individual:
        individual_dir = output_dir / 'individual'
        create_individual_plots(data, str(individual_dir))

    print("\n" + "=" * 80)
    print("VISUALIZATION COMPLETE")
    print("=" * 80)
    print(f"Comprehensive plot: {comprehensive_path}")
    if args.individual:
        print(f"Individual plots: {individual_dir}/")

    plt.show()


if __name__ == "__main__":
    main()
