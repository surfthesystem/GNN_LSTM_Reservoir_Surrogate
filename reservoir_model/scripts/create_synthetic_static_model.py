"""
Create synthetic static reservoir model for edge feature engineering.

Generates realistic carbonate reservoir properties with:
- Anisotropic permeability (k_x, k_y, k_z)
- Porosity field with spatial correlation
- Fracture intensity and enhancement
- Facies distribution
"""

import numpy as np
from pathlib import Path
from scipy.ndimage import gaussian_filter


def create_correlated_field(nx, ny, mean, std, correlation_length):
    """
    Create spatially correlated random field using Gaussian filter.

    Args:
        nx, ny: Grid dimensions
        mean: Mean value
        std: Standard deviation
        correlation_length: Correlation length in grid cells

    Returns:
        2D array of shape (nx, ny)
    """
    # Generate white noise
    field = np.random.randn(nx, ny)

    # Apply Gaussian filter for spatial correlation
    sigma = correlation_length / 2.355  # Convert FWHM to sigma
    field = gaussian_filter(field, sigma=sigma, mode='wrap')

    # Normalize to mean=0, std=1
    field = (field - field.mean()) / field.std()

    # Scale to desired mean and std
    field = mean + field * std

    return field


def create_fracture_zones(nx, ny, num_zones=5):
    """
    Create fracture intensity field with localized high-fracture zones.

    Args:
        nx, ny: Grid dimensions
        num_zones: Number of high-fracture zones

    Returns:
        fracture_intensity: Values 0-1, shape (nx, ny)
        fracture_enhancement: Permeability multiplier 1-30, shape (nx, ny)
    """
    # Base fracture intensity (low background)
    fracture_intensity = np.random.uniform(0.05, 0.15, size=(nx, ny))

    # Add localized high-fracture zones
    x_grid = np.arange(nx)
    y_grid = np.arange(ny)
    X, Y = np.meshgrid(x_grid, y_grid, indexing='ij')

    for _ in range(num_zones):
        # Random zone center
        cx = np.random.uniform(nx * 0.2, nx * 0.8)
        cy = np.random.uniform(ny * 0.2, ny * 0.8)

        # Random zone size
        radius = np.random.uniform(5, 15)

        # Gaussian-shaped fracture zone
        dist = np.sqrt((X - cx)**2 + (Y - cy)**2)
        intensity = 0.8 * np.exp(-dist**2 / (2 * radius**2))

        fracture_intensity = np.maximum(fracture_intensity, intensity)

    # Smooth fracture field
    fracture_intensity = gaussian_filter(fracture_intensity, sigma=2.0)

    # Clip to [0, 1]
    fracture_intensity = np.clip(fracture_intensity, 0, 1)

    # Fracture enhancement: higher intensity = higher permeability multiplier
    # Range: 1.0 (no fractures) to 30.0 (highly fractured)
    fracture_enhancement = 1.0 + fracture_intensity**2 * 29.0

    return fracture_intensity, fracture_enhancement


def create_anisotropic_permeability(nx, ny, mean_perm, anisotropy_ratio, correlation_length):
    """
    Create anisotropic permeability fields (k_x, k_y, k_z).

    Args:
        nx, ny: Grid dimensions
        mean_perm: Mean permeability in mD
        anisotropy_ratio: k_x / k_y ratio (e.g., 2.0 = k_x is 2x k_y)
        correlation_length: Spatial correlation in grid cells

    Returns:
        perm_x, perm_y, perm_z: Permeability arrays, shape (nx, ny)
    """
    # Create base permeability field (log-normal)
    log_perm = create_correlated_field(nx, ny, mean=np.log(mean_perm), std=0.6, correlation_length=correlation_length)
    perm_base = np.exp(log_perm)

    # Apply anisotropy
    # k_x is higher (primary flow direction)
    perm_x = perm_base * anisotropy_ratio**0.5

    # k_y is lower (secondary flow direction)
    perm_y = perm_base / anisotropy_ratio**0.5

    # k_z is typically much lower (vertical)
    perm_z = perm_base * 0.1

    # Ensure positive values
    perm_x = np.maximum(perm_x, 0.1)
    perm_y = np.maximum(perm_y, 0.1)
    perm_z = np.maximum(perm_z, 0.01)

    return perm_x, perm_y, perm_z


def create_porosity_field(nx, ny, mean_poro, std_poro, correlation_length):
    """
    Create porosity field with spatial correlation.

    Args:
        nx, ny: Grid dimensions
        mean_poro: Mean porosity (fraction)
        std_poro: Standard deviation
        correlation_length: Spatial correlation in grid cells

    Returns:
        porosity: Array of shape (nx, ny)
    """
    porosity = create_correlated_field(nx, ny, mean=mean_poro, std=std_poro, correlation_length=correlation_length)

    # Clip to valid porosity range [0.05, 0.35] for carbonates
    porosity = np.clip(porosity, 0.05, 0.35)

    return porosity


def create_facies_field(nx, ny, num_facies=4):
    """
    Create facies field (rock types).

    Args:
        nx, ny: Grid dimensions
        num_facies: Number of distinct facies

    Returns:
        facies: Integer array 1 to num_facies, shape (nx, ny)
    """
    # Use Voronoi-like approach: random centers, assign nearest facies
    num_centers = num_facies * 8
    centers_x = np.random.uniform(0, nx, num_centers)
    centers_y = np.random.uniform(0, ny, num_centers)
    facies_id = np.random.randint(1, num_facies + 1, num_centers)

    x_grid = np.arange(nx)
    y_grid = np.arange(ny)
    X, Y = np.meshgrid(x_grid, y_grid, indexing='ij')

    facies = np.zeros((nx, ny), dtype=int)

    for i in range(nx):
        for j in range(ny):
            # Find nearest center
            dist = np.sqrt((centers_x - i)**2 + (centers_y - j)**2)
            nearest = np.argmin(dist)
            facies[i, j] = facies_id[nearest]

    # Smooth facies boundaries
    # (Simple smoothing - majority filter)
    from scipy.ndimage import generic_filter
    facies = generic_filter(facies, lambda x: np.bincount(x.astype(int)).argmax(), size=3)

    return facies


def create_static_model(output_path, nx=100, ny=100, seed=42):
    """
    Create complete static reservoir model.

    Args:
        output_path: Path to save NPZ file
        nx, ny: Grid dimensions
        seed: Random seed for reproducibility
    """
    np.random.seed(seed)

    print("Creating synthetic static reservoir model...")
    print(f"  Grid: {nx} × {ny}")

    # === Permeability (anisotropic) ===
    print("  Generating permeability fields...")
    perm_x, perm_y, perm_z = create_anisotropic_permeability(
        nx, ny,
        mean_perm=100.0,  # mD
        anisotropy_ratio=2.0,  # k_x / k_y = 2
        correlation_length=10.0  # cells
    )

    # === Porosity ===
    print("  Generating porosity field...")
    porosity = create_porosity_field(
        nx, ny,
        mean_poro=0.20,  # 20% average
        std_poro=0.05,
        correlation_length=8.0
    )

    # === Fractures ===
    print("  Generating fracture zones...")
    fracture_intensity, fracture_enhancement = create_fracture_zones(nx, ny, num_zones=6)

    # === Facies ===
    print("  Generating facies distribution...")
    facies = create_facies_field(nx, ny, num_facies=4)

    # === Save to NPZ ===
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        output_path,
        perm_x=perm_x,
        perm_y=perm_y,
        perm_z=perm_z,
        porosity=porosity,
        fracture_intensity=fracture_intensity,
        fracture_enhancement=fracture_enhancement,
        facies=facies,
        # Grid metadata
        nx=nx,
        ny=ny,
        dx=50.0,  # meters
        dy=50.0,  # meters
        domain_x=5000.0,  # meters
        domain_y=5000.0,  # meters
    )

    print(f"\n✓ Static model saved to: {output_path}")
    print("\nField Statistics:")
    print(f"  Perm X: {perm_x.min():.1f} - {perm_x.max():.1f} mD (mean: {perm_x.mean():.1f})")
    print(f"  Perm Y: {perm_y.min():.1f} - {perm_y.max():.1f} mD (mean: {perm_y.mean():.1f})")
    print(f"  Perm Z: {perm_z.min():.2f} - {perm_z.max():.2f} mD (mean: {perm_z.mean():.2f})")
    print(f"  Porosity: {porosity.min():.3f} - {porosity.max():.3f} (mean: {porosity.mean():.3f})")
    print(f"  Fracture intensity: {fracture_intensity.min():.3f} - {fracture_intensity.max():.3f}")
    print(f"  Fracture enhancement: {fracture_enhancement.min():.2f} - {fracture_enhancement.max():.2f}x")
    print(f"  Facies: {np.unique(facies)} (counts: {[np.sum(facies == f) for f in np.unique(facies)]})")

    return output_path


if __name__ == "__main__":
    # Create static model
    output_path = Path(__file__).parent.parent.parent / "ml/data/static_model.npz"
    create_static_model(output_path, nx=100, ny=100, seed=42)

    # Visualize (optional)
    import matplotlib.pyplot as plt

    data = np.load(output_path)
    perm_x = data['perm_x']
    perm_y = data['perm_y']
    porosity = data['porosity']
    fracture_intensity = data['fracture_intensity']
    fracture_enhancement = data['fracture_enhancement']
    facies = data['facies']

    fig, axes = plt.subplots(2, 3, figsize=(18, 12))

    # Perm X
    im0 = axes[0, 0].imshow(perm_x.T, origin='lower', cmap='viridis', aspect='auto')
    axes[0, 0].set_title('Permeability X (mD)', fontsize=14, fontweight='bold')
    axes[0, 0].set_xlabel('X (cells)')
    axes[0, 0].set_ylabel('Y (cells)')
    plt.colorbar(im0, ax=axes[0, 0])

    # Perm Y
    im1 = axes[0, 1].imshow(perm_y.T, origin='lower', cmap='viridis', aspect='auto')
    axes[0, 1].set_title('Permeability Y (mD)', fontsize=14, fontweight='bold')
    axes[0, 1].set_xlabel('X (cells)')
    axes[0, 1].set_ylabel('Y (cells)')
    plt.colorbar(im1, ax=axes[0, 1])

    # Anisotropy ratio
    aniso_ratio = np.log10(perm_x / perm_y)
    im2 = axes[0, 2].imshow(aniso_ratio.T, origin='lower', cmap='RdBu_r', aspect='auto', vmin=-0.5, vmax=0.5)
    axes[0, 2].set_title('Log10(k_x / k_y)', fontsize=14, fontweight='bold')
    axes[0, 2].set_xlabel('X (cells)')
    axes[0, 2].set_ylabel('Y (cells)')
    plt.colorbar(im2, ax=axes[0, 2])

    # Porosity
    im3 = axes[1, 0].imshow(porosity.T, origin='lower', cmap='plasma', aspect='auto')
    axes[1, 0].set_title('Porosity', fontsize=14, fontweight='bold')
    axes[1, 0].set_xlabel('X (cells)')
    axes[1, 0].set_ylabel('Y (cells)')
    plt.colorbar(im3, ax=axes[1, 0])

    # Fracture intensity
    im4 = axes[1, 1].imshow(fracture_intensity.T, origin='lower', cmap='hot', aspect='auto')
    axes[1, 1].set_title('Fracture Intensity', fontsize=14, fontweight='bold')
    axes[1, 1].set_xlabel('X (cells)')
    axes[1, 1].set_ylabel('Y (cells)')
    plt.colorbar(im4, ax=axes[1, 1])

    # Fracture enhancement
    im5 = axes[1, 2].imshow(fracture_enhancement.T, origin='lower', cmap='YlOrRd', aspect='auto')
    axes[1, 2].set_title('Fracture Enhancement (×)', fontsize=14, fontweight='bold')
    axes[1, 2].set_xlabel('X (cells)')
    axes[1, 2].set_ylabel('Y (cells)')
    plt.colorbar(im5, ax=axes[1, 2])

    plt.tight_layout()
    viz_path = output_path.parent / "static_model_visualization.png"
    plt.savefig(viz_path, dpi=150, bbox_inches='tight')
    print(f"\n✓ Visualization saved to: {viz_path}")
    plt.close()
