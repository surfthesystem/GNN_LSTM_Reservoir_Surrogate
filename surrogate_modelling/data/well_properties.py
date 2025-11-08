"""
Extract well-specific reservoir properties from static model.
"""

import numpy as np
from pathlib import Path


def extract_well_properties(well_coords, static_model_path, verbose=True):
    """
    Extract permeability and porosity at each well location from static model.

    Args:
        well_coords: (num_wells, 2) array of well (x, y) coordinates in feet
        static_model_path: Path to static_model.npz file
        verbose: Print extraction details

    Returns:
        well_properties: (num_wells, 2) array of [k_eff, porosity]
            where k_eff = sqrt(perm_x * perm_y) is geometric mean permeability
    """
    # Load static model
    static = np.load(static_model_path)

    perm_x = static['perm_x']  # (Nx, Ny) in mD
    perm_y = static['perm_y']  # (Nx, Ny) in mD
    poro = static['porosity']  # (Nx, Ny) dimensionless

    # Get grid dimensions
    nx = int(static['nx'])
    ny = int(static['ny'])

    # Compute domain size (handle both old and new static model formats)
    if 'domain_x' in static:
        domain_x = float(static['domain_x'])  # ft (old synthetic format)
        domain_y = float(static['domain_y'])  # ft
        dx = float(static['dx'])  # ft
        dy = float(static['dy'])  # ft
    else:
        # New optimized format: compute from grid (meters to feet)
        dx_m = float(static['dx'])  # meters
        dy_m = float(static['dy'])  # meters
        dx = dx_m * 3.28084  # Convert to feet
        dy = dy_m * 3.28084  # Convert to feet
        domain_x = nx * dx  # ft
        domain_y = ny * dy  # ft

    if verbose:
        print(f"  Static model grid: {nx} x {ny} cells")
        print(f"  Domain: {domain_x:.1f} x {domain_y:.1f} ft")
        print(f"  Cell size: {dx:.1f} x {dy:.1f} ft")
        print(f"  Perm X range: {perm_x.min():.1f} - {perm_x.max():.1f} mD")
        print(f"  Perm Y range: {perm_y.min():.1f} - {perm_y.max():.1f} mD")
        print(f"  Porosity range: {poro.min():.4f} - {poro.max():.4f}")

    # Extract properties at each well location
    num_wells = len(well_coords)
    well_properties = np.zeros((num_wells, 2), dtype=np.float32)

    for i, (x, y) in enumerate(well_coords):
        # Convert physical coordinates to grid indices
        # Grid is indexed (i, j) where i is row (y-direction), j is column (x-direction)
        j = int(x / dx)  # Column index (x-direction)
        i_idx = int(y / dy)  # Row index (y-direction)

        # Ensure indices are within bounds
        j = min(max(j, 0), nx - 1)
        i_idx = min(max(i_idx, 0), ny - 1)

        # Extract properties at this grid cell
        k_x = perm_x[i_idx, j]
        k_y = perm_y[i_idx, j]
        phi = poro[i_idx, j]

        # Effective permeability (geometric mean)
        k_eff = np.sqrt(k_x * k_y)

        well_properties[i, 0] = k_eff
        well_properties[i, 1] = phi

        if verbose and i < 3:  # Print first 3 wells
            print(f"  Well {i}: (x={x:.1f}, y={y:.1f}) → grid[{i_idx}, {j}] → k_eff={k_eff:.1f} mD, poro={phi:.3f}")

    if verbose:
        print(f"\nExtracted properties for {num_wells} wells:")
        print(f"  k_eff: {well_properties[:, 0].min():.1f} - {well_properties[:, 0].max():.1f} mD (mean={well_properties[:, 0].mean():.1f}, std={well_properties[:, 0].std():.1f})")
        print(f"  poro:  {well_properties[:, 1].min():.4f} - {well_properties[:, 1].max():.4f} (mean={well_properties[:, 1].mean():.4f}, std={well_properties[:, 1].std():.4f})")

    return well_properties


def load_well_specific_static_properties(graph_data_path, static_model_path, verbose=True):
    """
    Load well-specific static properties for both producers and injectors.

    Args:
        graph_data_path: Path to graph_data.npz containing well coordinates
        static_model_path: Path to static_model.npz containing reservoir properties
        verbose: Print extraction details

    Returns:
        producer_static: (num_producers, 2) array of [k_eff, poro] for producers
        injector_static: (num_injectors, 2) array of [k_eff, poro] for injectors
    """
    # Load graph data
    graph_data = np.load(graph_data_path)
    producer_coords = graph_data['producer_coords']
    injector_coords = graph_data['injector_coords']

    if verbose:
        print("=" * 80)
        print("EXTRACTING WELL-SPECIFIC RESERVOIR PROPERTIES")
        print("=" * 80)
        print(f"\nProducers: {len(producer_coords)} wells")

    # Extract producer properties
    producer_static = extract_well_properties(producer_coords, static_model_path, verbose=verbose)

    if verbose:
        print(f"\nInjectors: {len(injector_coords)} wells")

    # Extract injector properties
    injector_static = extract_well_properties(injector_coords, static_model_path, verbose=verbose)

    if verbose:
        print("=" * 80)
        print("✓ Well properties extracted successfully")
        print("=" * 80)

    return producer_static, injector_static


if __name__ == "__main__":
    # Test the extraction
    from pathlib import Path

    project_root = Path(__file__).parent.parent.parent
    graph_path = project_root / 'ml/data/preprocessed/graph_data.npz'
    static_path = project_root / 'ml/data/static_model.npz'

    producer_static, injector_static = load_well_specific_static_properties(
        graph_path, static_path, verbose=True
    )

    print("\n" + "=" * 80)
    print("VALIDATION")
    print("=" * 80)

    # Check for variation
    print("\nProducer properties:")
    print(f"  k_eff std/mean ratio: {producer_static[:, 0].std() / producer_static[:, 0].mean():.3f}")
    print(f"  poro std/mean ratio:  {producer_static[:, 1].std() / producer_static[:, 1].mean():.3f}")

    if producer_static[:, 0].std() > 0:
        print("  ✓ Permeability varies across producers")
    else:
        print("  ✗ WARNING: No permeability variation!")

    if producer_static[:, 1].std() > 0:
        print("  ✓ Porosity varies across producers")
    else:
        print("  ✗ WARNING: No porosity variation!")
