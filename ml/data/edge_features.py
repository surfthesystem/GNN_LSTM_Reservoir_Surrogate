"""
Edge feature computation for GNN-LSTM surrogate model.

Computes physics-informed edge features from static reservoir model:
- Anisotropic effective permeability (user's directional permeability idea)
- Fracture properties (intensity and enhancement)
- Geometric features (distance, direction)
- Flow properties (transmissibility, porosity)
"""

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from pathlib import Path
from typing import Dict, Tuple


class EdgeFeatureComputer:
    """
    Compute physics-based edge features from reservoir static model.

    Features computed:
    1. Inverse distance (1/d)
    2-3. Direction encoding (cos θ, sin θ)
    4. Effective permeability (anisotropic + fractured): k_eff = k_x*cos²(θ) + k_y*sin²(θ)
    5. Anisotropy ratio: log(k_x/k_y)
    6. Transmissibility: k_eff/distance
    7. Average fracture intensity along path
    8. Average fracture enhancement along path
    9. Average porosity along path
    10. (Reserved for dynamic features in dataset)
    """

    def __init__(self, static_model_path: str):
        """
        Initialize edge feature computer.

        Args:
            static_model_path: Path to static_model.npz file
        """
        # Load static model
        static_path = Path(static_model_path)
        if not static_path.exists():
            raise FileNotFoundError(f"Static model not found: {static_model_path}")

        data = np.load(static_model_path)

        # Load reservoir properties (all 100×100 grids)
        self.perm_x = data['perm_x']  # mD
        self.perm_y = data['perm_y']  # mD
        self.porosity = data['porosity']  # fraction
        self.fracture_intensity = data['fracture_intensity']  # dimensionless
        self.fracture_enhancement = data['fracture_enhancement']  # permeability multiplier

        # Grid coordinates (50m cells, 5000m × 5000m domain)
        self.x_grid = np.linspace(0, 5000, 100)
        self.y_grid = np.linspace(0, 5000, 100)

        # Create interpolators for bilinear sampling
        # Note: RegularGridInterpolator expects (y, x) order for 2D grids
        self.interp_perm_x = RegularGridInterpolator(
            (self.x_grid, self.y_grid), self.perm_x.T,
            method='linear', bounds_error=False, fill_value=None
        )
        self.interp_perm_y = RegularGridInterpolator(
            (self.x_grid, self.y_grid), self.perm_y.T,
            method='linear', bounds_error=False, fill_value=None
        )
        self.interp_porosity = RegularGridInterpolator(
            (self.x_grid, self.y_grid), self.porosity.T,
            method='linear', bounds_error=False, fill_value=None
        )
        self.interp_fracture_intensity = RegularGridInterpolator(
            (self.x_grid, self.y_grid), self.fracture_intensity.T,
            method='linear', bounds_error=False, fill_value=None
        )
        self.interp_fracture_enhancement = RegularGridInterpolator(
            (self.x_grid, self.y_grid), self.fracture_enhancement.T,
            method='linear', bounds_error=False, fill_value=None
        )

        print(f"EdgeFeatureComputer initialized with static model from {static_model_path}")
        print(f"  Perm X range: {self.perm_x.min():.1f} - {self.perm_x.max():.1f} mD")
        print(f"  Perm Y range: {self.perm_y.min():.1f} - {self.perm_y.max():.1f} mD")
        print(f"  Porosity range: {self.porosity.min():.3f} - {self.porosity.max():.3f}")
        print(f"  Fracture intensity range: {self.fracture_intensity.min():.2f} - {self.fracture_intensity.max():.2f}")
        print(f"  Fracture enhancement range: {self.fracture_enhancement.min():.2f} - {self.fracture_enhancement.max():.2f}")

    def sample_along_path(
        self,
        interpolator: RegularGridInterpolator,
        coord_start: np.ndarray,
        coord_end: np.ndarray,
        n_samples: int = 5
    ) -> np.ndarray:
        """
        Sample property along edge path using linear interpolation.

        Args:
            interpolator: Scipy RegularGridInterpolator instance
            coord_start: Starting coordinate [x, y] in meters
            coord_end: Ending coordinate [x, y] in meters
            n_samples: Number of samples along path

        Returns:
            Array of sampled values, shape (n_samples,)
        """
        # Linear path from start to end
        t = np.linspace(0, 1, n_samples)
        x_samples = coord_start[0] + t * (coord_end[0] - coord_start[0])
        y_samples = coord_start[1] + t * (coord_end[1] - coord_start[1])

        # Sample points (n_samples, 2)
        points = np.column_stack([x_samples, y_samples])

        # Interpolate values at sample points
        values = interpolator(points)

        return values

    def compute_static_features(
        self,
        coord_A: np.ndarray,
        coord_B: np.ndarray
    ) -> Dict[str, float]:
        """
        Compute all static edge features between two well locations.

        USER'S IDEA: Anisotropic permeability using directional dot product
        k_eff = k_x * cos²(θ) + k_y * sin²(θ)

        Args:
            coord_A: Well A coordinates [x, y] in meters
            coord_B: Well B coordinates [x, y] in meters

        Returns:
            Dictionary with edge feature values:
                - inverse_distance: 1/d (m⁻¹)
                - cos_theta: cosine of edge direction angle
                - sin_theta: sine of edge direction angle
                - k_eff: Effective permeability along edge direction (mD)
                - anisotropy_ratio: log(k_x/k_y)
                - transmissibility: k_eff/distance (mD/m)
                - avg_fracture_intensity: Average fracture intensity
                - avg_fracture_enhancement: Average fracture enhancement factor
                - avg_porosity: Average porosity
                - distance: Edge length (m)
        """
        # === Geometric features ===
        dx = coord_B[0] - coord_A[0]
        dy = coord_B[1] - coord_A[1]
        distance = np.sqrt(dx**2 + dy**2)

        # Angle of edge direction (radians)
        theta = np.arctan2(dy, dx)

        # === Sample reservoir properties along path ===
        # Use 5 sample points for smooth averaging
        k_x_samples = self.sample_along_path(self.interp_perm_x, coord_A, coord_B, n_samples=5)
        k_y_samples = self.sample_along_path(self.interp_perm_y, coord_A, coord_B, n_samples=5)
        poro_samples = self.sample_along_path(self.interp_porosity, coord_A, coord_B, n_samples=5)
        frac_int_samples = self.sample_along_path(self.interp_fracture_intensity, coord_A, coord_B, n_samples=5)
        frac_enh_samples = self.sample_along_path(self.interp_fracture_enhancement, coord_A, coord_B, n_samples=5)

        # Average properties along path
        k_x_avg = np.mean(k_x_samples)
        k_y_avg = np.mean(k_y_samples)
        avg_porosity = np.mean(poro_samples)
        avg_fracture_intensity = np.mean(frac_int_samples)
        avg_fracture_enhancement = np.mean(frac_enh_samples)

        # === USER'S ANISOTROPIC PERMEABILITY IDEA ===
        # Compute effective permeability using 2D tensor rotation formula
        # This captures the directional flow resistance based on edge orientation
        k_eff_base = k_x_avg * (np.cos(theta)**2) + k_y_avg * (np.sin(theta)**2)

        # Apply fracture enhancement (fractures increase effective permeability)
        k_eff = k_eff_base * avg_fracture_enhancement

        # === Anisotropy ratio ===
        # Log ratio gives sense of directional preference
        # Positive = k_x dominant, Negative = k_y dominant
        anisotropy_ratio = np.log((k_x_avg + 1e-8) / (k_y_avg + 1e-8))

        # === Transmissibility ===
        # Reservoir engineering metric: T = k*A/L
        # Simplified: T ∝ k_eff/distance
        transmissibility = k_eff / (distance + 1e-6)

        # === Inverse distance ===
        # Closer wells have stronger influence
        inverse_distance = 1.0 / (distance + 1e-6)

        return {
            'inverse_distance': inverse_distance,
            'cos_theta': np.cos(theta),
            'sin_theta': np.sin(theta),
            'k_eff': k_eff,
            'anisotropy_ratio': anisotropy_ratio,
            'transmissibility': transmissibility,
            'avg_fracture_intensity': avg_fracture_intensity,
            'avg_fracture_enhancement': avg_fracture_enhancement,
            'avg_porosity': avg_porosity,
            'distance': distance,
        }

    def compute_all_edges(
        self,
        producer_coords: np.ndarray,
        injector_coords: np.ndarray,
        edge_index_p2p: np.ndarray,
        edge_index_i2p: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Precompute static edge features for all edges in graph.

        Args:
            producer_coords: Producer well coordinates, shape (num_prod, 2)
            injector_coords: Injector well coordinates, shape (num_inj, 2)
            edge_index_p2p: P2P edge connectivity, shape (2, num_edges_p2p)
            edge_index_i2p: I2P edge connectivity, shape (2, num_edges_i2p)

        Returns:
            Tuple of (p2p_features, i2p_features):
                - p2p_features: shape (num_edges_p2p, 9) - static features
                - i2p_features: shape (num_edges_i2p, 9) - static features

            Feature order (9 static features):
                [0] inverse_distance
                [1] cos_theta
                [2] sin_theta
                [3] k_eff (anisotropic + fractured)
                [4] anisotropy_ratio
                [5] transmissibility
                [6] avg_fracture_intensity
                [7] avg_fracture_enhancement
                [8] avg_porosity
        """
        num_p2p_edges = edge_index_p2p.shape[1]
        num_i2p_edges = edge_index_i2p.shape[1]

        # Preallocate feature arrays (9 static features)
        p2p_features = np.zeros((num_p2p_edges, 9), dtype=np.float32)
        i2p_features = np.zeros((num_i2p_edges, 9), dtype=np.float32)

        # === Compute P2P edge features ===
        print(f"\nComputing P2P edge features ({num_p2p_edges} edges)...")
        for e in range(num_p2p_edges):
            src_idx, dst_idx = edge_index_p2p[:, e]
            coord_A = producer_coords[src_idx]
            coord_B = producer_coords[dst_idx]

            features = self.compute_static_features(coord_A, coord_B)

            p2p_features[e, 0] = features['inverse_distance']
            p2p_features[e, 1] = features['cos_theta']
            p2p_features[e, 2] = features['sin_theta']
            p2p_features[e, 3] = features['k_eff']
            p2p_features[e, 4] = features['anisotropy_ratio']
            p2p_features[e, 5] = features['transmissibility']
            p2p_features[e, 6] = features['avg_fracture_intensity']
            p2p_features[e, 7] = features['avg_fracture_enhancement']
            p2p_features[e, 8] = features['avg_porosity']

        # === Compute I2P edge features ===
        print(f"Computing I2P edge features ({num_i2p_edges} edges)...")
        for e in range(num_i2p_edges):
            inj_idx, prod_idx = edge_index_i2p[:, e]
            coord_A = injector_coords[inj_idx]
            coord_B = producer_coords[prod_idx]

            features = self.compute_static_features(coord_A, coord_B)

            i2p_features[e, 0] = features['inverse_distance']
            i2p_features[e, 1] = features['cos_theta']
            i2p_features[e, 2] = features['sin_theta']
            i2p_features[e, 3] = features['k_eff']
            i2p_features[e, 4] = features['anisotropy_ratio']
            i2p_features[e, 5] = features['transmissibility']
            i2p_features[e, 6] = features['avg_fracture_intensity']
            i2p_features[e, 7] = features['avg_fracture_enhancement']
            i2p_features[e, 8] = features['avg_porosity']

        # Print feature statistics
        print("\nP2P Edge Feature Statistics:")
        feature_names = ['inv_dist', 'cos_θ', 'sin_θ', 'k_eff', 'aniso', 'trans', 'frac_int', 'frac_enh', 'poro']
        for i, name in enumerate(feature_names):
            print(f"  {name:10s}: mean={p2p_features[:, i].mean():8.3f}, std={p2p_features[:, i].std():8.3f}, "
                  f"min={p2p_features[:, i].min():8.3f}, max={p2p_features[:, i].max():8.3f}")

        print("\nI2P Edge Feature Statistics:")
        for i, name in enumerate(feature_names):
            print(f"  {name:10s}: mean={i2p_features[:, i].mean():8.3f}, std={i2p_features[:, i].std():8.3f}, "
                  f"min={i2p_features[:, i].min():8.3f}, max={i2p_features[:, i].max():8.3f}")

        return p2p_features, i2p_features


if __name__ == "__main__":
    """Test edge feature computation."""

    # Load graph data to get well coordinates
    graph_path = Path(__file__).parent.parent.parent / 'ml/data/preprocessed/graph_data.npz'
    graph_data = np.load(graph_path)

    producer_coords = graph_data['producer_coords']
    injector_coords = graph_data['injector_coords']
    edge_index_p2p = graph_data['edge_index_p2p']
    edge_index_i2p = graph_data['edge_index_i2p']

    print(f"Loaded graph data:")
    print(f"  Producers: {producer_coords.shape[0]}")
    print(f"  Injectors: {injector_coords.shape[0]}")
    print(f"  P2P edges: {edge_index_p2p.shape[1]}")
    print(f"  I2P edges: {edge_index_i2p.shape[1]}")

    # Initialize edge feature computer
    static_model_path = Path(__file__).parent / 'static_model.npz'
    edge_computer = EdgeFeatureComputer(str(static_model_path))

    # Test single edge
    print("\n" + "="*80)
    print("Testing single P2P edge (Producer 0 -> Producer 1):")
    print("="*80)
    coord_A = producer_coords[0]
    coord_B = producer_coords[1]
    print(f"Well A: ({coord_A[0]:.1f}, {coord_A[1]:.1f}) m")
    print(f"Well B: ({coord_B[0]:.1f}, {coord_B[1]:.1f}) m")

    features = edge_computer.compute_static_features(coord_A, coord_B)
    print("\nComputed edge features:")
    for key, value in features.items():
        print(f"  {key:25s}: {value:10.4f}")

    # Compute all edges
    print("\n" + "="*80)
    print("Computing all edge features:")
    print("="*80)
    p2p_features, i2p_features = edge_computer.compute_all_edges(
        producer_coords, injector_coords,
        edge_index_p2p, edge_index_i2p
    )

    print(f"\n✓ Edge feature computation complete!")
    print(f"  P2P features shape: {p2p_features.shape}")
    print(f"  I2P features shape: {i2p_features.shape}")
