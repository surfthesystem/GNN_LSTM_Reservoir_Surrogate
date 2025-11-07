"""
Dataset with physics-informed edge features for GNN-LSTM surrogate model.

Edge features include:
- Anisotropic effective permeability (directional)
- Fracture properties (intensity and enhancement)
- Geometric features (distance, direction)
- Dynamic features (water cut, rate differential)
"""

import numpy as np
import torch
from torch.utils.data import Dataset
from pathlib import Path
from .edge_features import EdgeFeatureComputer


class SimpleReservoirDataset(Dataset):
    """
    Dataset with physics-informed edge features.

    Node features (NO DATA LEAKAGE - rates are targets, not inputs!):
    - Producer: [bhp, perm, poro, ...] (10 features, 3 used)
    - Injector: [injection_rate, perm, poro, ...] (8 features, 3 used)

    Edge features (10 features):
    - [0] Inverse distance
    - [1] cos(theta) - direction encoding
    - [2] sin(theta) - direction encoding
    - [3] k_eff - Anisotropic effective permeability
    - [4] Anisotropy ratio
    - [5] Transmissibility
    - [6] Fracture intensity
    - [7] Fracture enhancement
    - [8] Average porosity
    - [9] Water cut (dynamic) or rate differential (dynamic)
    """

    def __init__(self, scenario_paths, graph_data, normalize=True, normalization_stats=None):
        """
        Args:
            scenario_paths: List of paths to NPZ files
            graph_data: Loaded graph data from preprocessed/graph_data.npz
            normalize: Whether to normalize features
            normalization_stats: Dict with precomputed stats (for val/test sets)
        """
        self.scenario_paths = scenario_paths
        self.normalize = normalize

        # Extract graph structure
        self.edge_index_p2p = torch.from_numpy(graph_data['edge_index_p2p']).long()
        self.edge_index_i2p = torch.from_numpy(graph_data['edge_index_i2p']).long()
        self.p2p_distances = graph_data['p2p_distances']
        self.i2p_distances = graph_data['i2p_distances']
        self.producer_static = graph_data['producer_static']  # [perm, poro]
        self.injector_static = graph_data['injector_static']
        self.producer_coords = graph_data['producer_coords']
        self.injector_coords = graph_data['injector_coords']

        self.num_producers = int(graph_data['num_producers'])
        self.num_injectors = int(graph_data['num_injectors'])

        print(f"SimpleReservoirDataset: {len(scenario_paths)} scenarios")
        print(f"  Producers: {self.num_producers}, Injectors: {self.num_injectors}")
        print(f"  P2P edges: {self.edge_index_p2p.shape[1]}, I2P edges: {self.edge_index_i2p.shape[1]}")

        # === Precompute static edge features ===
        print("  Loading EdgeFeatureComputer...")
        static_model_path = Path(__file__).parent / 'static_model.npz'
        self.edge_computer = EdgeFeatureComputer(str(static_model_path))

        print("  Precomputing static edge features...")
        self.static_p2p_features, self.static_i2p_features = self.edge_computer.compute_all_edges(
            self.producer_coords,
            self.injector_coords,
            graph_data['edge_index_p2p'],
            graph_data['edge_index_i2p']
        )

        # === Normalize edge features ===
        # Compute edge feature statistics (only from training set)
        if normalize and normalization_stats is None:
            print("  Computing edge feature normalization statistics...")
            self.edge_norm_stats = self._compute_edge_normalization_stats()
        elif normalize and 'edge_stats' in normalization_stats:
            print("  Using provided edge feature normalization statistics")
            self.edge_norm_stats = normalization_stats['edge_stats']
        else:
            self.edge_norm_stats = None

        # Apply normalization to precomputed features
        if self.edge_norm_stats is not None:
            print("  Normalizing precomputed edge features...")
            self.static_p2p_features = self._normalize_edge_features(
                self.static_p2p_features, self.edge_norm_stats['p2p']
            )
            self.static_i2p_features = self._normalize_edge_features(
                self.static_i2p_features, self.edge_norm_stats['i2p']
            )

        # Compute or use provided normalization stats
        if normalize:
            if normalization_stats is None:
                print("  Computing normalization statistics from this dataset...")
                self.normalization_stats = self._compute_normalization_stats()
            else:
                print("  Using provided normalization statistics")
                self.normalization_stats = normalization_stats
        else:
            self.normalization_stats = None

    def __len__(self):
        return len(self.scenario_paths)

    def _compute_edge_normalization_stats(self):
        """
        Compute mean and std for edge features.
        Features: [inv_dist, cos_θ, sin_θ, k_eff, aniso, trans, frac_int, frac_enh, poro]
        """
        # Compute statistics for each feature dimension
        p2p_stats = {
            'mean': self.static_p2p_features.mean(axis=0),  # (9,)
            'std': self.static_p2p_features.std(axis=0) + 1e-8,  # (9,)
        }
        i2p_stats = {
            'mean': self.static_i2p_features.mean(axis=0),  # (9,)
            'std': self.static_i2p_features.std(axis=0) + 1e-8,  # (9,)
        }

        print(f"  Edge feature stats (P2P):")
        feature_names = ['inv_dist', 'cos_θ', 'sin_θ', 'k_eff', 'aniso', 'trans', 'frac_int', 'frac_enh', 'poro']
        for i, name in enumerate(feature_names):
            print(f"    {name:10s}: mean={p2p_stats['mean'][i]:8.3f}, std={p2p_stats['std'][i]:8.3f}")

        return {
            'p2p': p2p_stats,
            'i2p': i2p_stats
        }

    def _normalize_edge_features(self, features, stats):
        """
        Normalize edge features using z-score normalization.

        Args:
            features: (num_edges, 9) array
            stats: dict with 'mean' and 'std' arrays of shape (9,)

        Returns:
            Normalized features (num_edges, 9)
        """
        normalized = (features - stats['mean']) / stats['std']
        return normalized

    def _compute_normalization_stats(self):
        """
        Compute mean and std for all features across the entire dataset.
        This should only be called on the training set.

        NOTE: We compute stats for TARGETS (oil/water rates) separately from INPUT features.
        """
        # Collect TARGET statistics (for denormalization of predictions)
        oil_rates_all = []
        water_rates_all = []

        # Collect INPUT feature statistics
        bhp_all = []
        injection_rates_all = []
        cum_oil_all = []
        cum_water_all = []

        # Sample from scenarios to compute stats (use all if small dataset)
        sample_size = min(len(self.scenario_paths), 50)
        for path in self.scenario_paths[:sample_size]:
            data = np.load(path)

            # Collect target rates (for output denormalization)
            oil_rates = data['well_oil_rate_stb'].T[:, :self.num_producers]
            water_rates = data['well_water_rate_stb'].T[:, :self.num_producers]
            oil_rates_all.append(oil_rates.flatten())
            water_rates_all.append(water_rates.flatten())

            # Collect BHP (INPUT feature - convert bara to psi)
            if 'producer_bhp_bara' in data:
                bhp_bara = data['producer_bhp_bara'][:self.num_producers, :]  # (num_prod, T)
                bhp_psi = bhp_bara * 14.5038  # Convert to psi
                bhp_all.append(bhp_psi.flatten())

            # Collect injection rates (INPUT feature)
            inj_rates = data['well_water_rate_stb'].T[:, self.num_producers:]
            injection_rates_all.append(inj_rates.flatten())

            # Collect cumulative production statistics (Phase 1b)
            cum_oil = np.cumsum(oil_rates, axis=0)
            cum_water = np.cumsum(water_rates, axis=0)
            cum_oil_all.append(cum_oil.flatten())
            cum_water_all.append(cum_water.flatten())

        # Concatenate all
        oil_rates_all = np.concatenate(oil_rates_all)
        water_rates_all = np.concatenate(water_rates_all)
        bhp_all = np.concatenate(bhp_all) if bhp_all else np.array([2900.0])  # ~200 bara default
        injection_rates_all = np.concatenate(injection_rates_all)
        cum_oil_all = np.concatenate(cum_oil_all)
        cum_water_all = np.concatenate(cum_water_all)

        # Static properties
        perm_all = self.producer_static[:, 0]
        poro_all = self.producer_static[:, 1]

        # Phase 1b: Apply log1p transformation for zero-inflated targets
        # This handles zeros gracefully and makes distribution more normal
        oil_rates_log = np.log1p(oil_rates_all)
        water_rates_log = np.log1p(water_rates_all)

        # Compute stats
        stats = {
            # Target stats (for output denormalization) - using log-transformed values
            'oil_rate_mean': float(np.mean(oil_rates_log)),
            'oil_rate_std': float(np.std(oil_rates_log) + 1e-8),
            'water_rate_mean': float(np.mean(water_rates_log)),
            'water_rate_std': float(np.std(water_rates_log) + 1e-8),
            'use_log_transform': True,  # Flag to indicate log transformation is used
            # Input feature stats
            'bhp_mean': float(np.mean(bhp_all)),
            'bhp_std': float(np.std(bhp_all) + 1e-8),
            'injection_rate_mean': float(np.mean(injection_rates_all)),
            'injection_rate_std': float(np.std(injection_rates_all) + 1e-8),
            'perm_mean': float(np.mean(perm_all)),
            'perm_std': float(np.std(perm_all) + 1e-8),
            'poro_mean': float(np.mean(poro_all)),
            'poro_std': float(np.std(poro_all) + 1e-8),
            # Phase 1b: Temporal feature stats
            'cum_oil_mean': float(np.mean(cum_oil_all)),
            'cum_oil_std': float(np.std(cum_oil_all) + 1e-8),
            'cum_water_mean': float(np.mean(cum_water_all)),
            'cum_water_std': float(np.std(cum_water_all) + 1e-8),
            # Time and status are already normalized (0-1 range), no stats needed
            # Add edge feature stats
            'edge_stats': self.edge_norm_stats,
        }

        print(f"  Normalization stats computed:")
        print(f"    [INPUT] Producer BHP: {stats['bhp_mean']:.1f} ± {stats['bhp_std']:.1f} psi")
        print(f"    [INPUT] Injection rate: {stats['injection_rate_mean']:.1f} ± {stats['injection_rate_std']:.1f} STB/day")
        print(f"    [INPUT] Perm: {stats['perm_mean']:.1f} ± {stats['perm_std']:.1f} mD")
        print(f"    [INPUT] Poro: {stats['poro_mean']:.3f} ± {stats['poro_std']:.3f}")
        print(f"    [INPUT] Cum oil: {stats['cum_oil_mean']:.1f} ± {stats['cum_oil_std']:.1f} STB")
        print(f"    [INPUT] Cum water: {stats['cum_water_mean']:.1f} ± {stats['cum_water_std']:.1f} STB")
        print(f"    [TARGET] Oil rate (log): {stats['oil_rate_mean']:.3f} ± {stats['oil_rate_std']:.3f}")
        print(f"    [TARGET] Water rate (log): {stats['water_rate_mean']:.3f} ± {stats['water_rate_std']:.3f}")

        return stats

    def __getitem__(self, idx):
        """Load and prepare one scenario."""
        # Load NPZ
        data = np.load(self.scenario_paths[idx])

        T = len(data['t'])  # Number of timesteps

        # === Extract well data ===
        # Wells are indexed: 0-9 producers, 10-14 injectors
        oil_rates = data['well_oil_rate_stb'].T  # (T, 15)
        water_rates = data['well_water_rate_stb'].T  # (T, 15)

        # Split by well type
        producer_oil = oil_rates[:, :self.num_producers]  # (T, num_prod)
        producer_water = water_rates[:, :self.num_producers]  # (T, num_prod)
        injector_water = water_rates[:, self.num_producers:]  # (T, num_inj)

        # Get producer BHP from NPZ (convert bara to psi)
        if 'producer_bhp_bara' in data:
            producer_bhp_bara = data['producer_bhp_bara'][:self.num_producers, :]  # (num_prod, T)
            producer_bhp_psi = producer_bhp_bara.T * 14.5038  # Convert to (T, num_prod) in psi
        else:
            # Fallback if BHP not available (should not happen after regeneration)
            producer_bhp_psi = np.ones((T, self.num_producers)) * 2900.0  # ~200 bara default

        # === Build producer features ===
        # CRITICAL FIX: DO NOT use oil/water rates as inputs - those are targets!
        # Features: [bhp, perm, poro, cum_oil, cum_water, time, status, x, y, ...] = 12 features
        # Phase 3b: Added spatial coordinates (x, y) at positions 7-8
        producer_features = np.zeros((T, self.num_producers, 12), dtype=np.float32)

        # Feature 0: BHP (time-varying, varies across scenarios and producers)
        producer_features[:, :, 0] = producer_bhp_psi

        # Features 1-2: Static properties (repeated across time)
        for t in range(T):
            producer_features[t, :, 1] = self.producer_static[:, 0]  # perm
            producer_features[t, :, 2] = self.producer_static[:, 1]  # poro

        # === Phase 1b: Add Temporal Features ===
        # Feature 3: Cumulative oil production (lagged by 1 timestep to prevent data leakage)
        # At time t, we use cumulative production UP TO t-1 (not including current t)
        cum_oil = np.cumsum(producer_oil, axis=0)  # (T, num_prod)
        producer_features[1:, :, 3] = cum_oil[:-1, :]  # Shift by 1 timestep
        producer_features[0, :, 3] = 0.0  # First timestep has zero cumulative

        # Feature 4: Cumulative water production (lagged by 1 timestep)
        cum_water = np.cumsum(producer_water, axis=0)  # (T, num_prod)
        producer_features[1:, :, 4] = cum_water[:-1, :]  # Shift by 1 timestep
        producer_features[0, :, 4] = 0.0  # First timestep has zero cumulative

        # Feature 5: Time encoding (normalized 0 to 1 over simulation duration)
        time_encoding = np.arange(T, dtype=np.float32) / (T - 1)  # 0.0 to 1.0
        producer_features[:, :, 5] = time_encoding[:, np.newaxis]  # Broadcast to all producers

        # Feature 6: Production status (binary: 1 if producing, 0 if shut-in)
        # CRITICAL: Must lag by 1 timestep to prevent data leakage
        # At time t, we use production status from t-1 (not current timestep)
        production_threshold = 1.0  # STB/day
        is_producing = (producer_oil > production_threshold).astype(np.float32)
        producer_features[1:, :, 6] = is_producing[:-1, :]  # Shift by 1 timestep
        producer_features[0, :, 6] = 1.0  # Assume all wells producing at t=0

        # === Phase 3b: Add Spatial Position Encoding ===
        # Features 7-8: Normalized well coordinates (x, y) for spatial position encoding
        # Coordinates are static (repeated across all timesteps)
        # Normalize to [0, 1] range assuming ~5000m x 5000m reservoir
        x_normalized = self.producer_coords[:, 0] / 5000.0
        y_normalized = self.producer_coords[:, 1] / 5000.0
        producer_features[:, :, 7] = x_normalized[np.newaxis, :]  # Broadcast to all timesteps
        producer_features[:, :, 8] = y_normalized[np.newaxis, :]

        # Apply normalization if enabled
        if self.normalize and self.normalization_stats is not None:
            stats = self.normalization_stats
            producer_features[:, :, 0] = (producer_features[:, :, 0] - stats['bhp_mean']) / stats['bhp_std']
            producer_features[:, :, 1] = (producer_features[:, :, 1] - stats['perm_mean']) / stats['perm_std']
            producer_features[:, :, 2] = (producer_features[:, :, 2] - stats['poro_mean']) / stats['poro_std']
            # Phase 1b: Normalize temporal features
            producer_features[:, :, 3] = (producer_features[:, :, 3] - stats['cum_oil_mean']) / stats['cum_oil_std']
            producer_features[:, :, 4] = (producer_features[:, :, 4] - stats['cum_water_mean']) / stats['cum_water_std']
            # Features 5 (time) and 6 (status) are already in [0, 1] range, no normalization needed

        # === Build injector features ===
        # Features: [injection_rate, perm, poro, x, y, ...] = 10 features
        # Phase 3b: Added spatial coordinates (x, y) at positions 3-4
        injector_features = np.zeros((T, self.num_injectors, 10), dtype=np.float32)
        injector_features[:, :, 0] = injector_water
        for t in range(T):
            injector_features[t, :, 1] = self.injector_static[:, 0]  # perm
            injector_features[t, :, 2] = self.injector_static[:, 1]  # poro

        # === Phase 3b: Add Spatial Position Encoding for Injectors ===
        # Features 3-4: Normalized injector coordinates (x, y)
        x_normalized_inj = self.injector_coords[:, 0] / 5000.0
        y_normalized_inj = self.injector_coords[:, 1] / 5000.0
        injector_features[:, :, 3] = x_normalized_inj[np.newaxis, :]
        injector_features[:, :, 4] = y_normalized_inj[np.newaxis, :]

        # Apply normalization if enabled
        if self.normalize and self.normalization_stats is not None:
            stats = self.normalization_stats
            injector_features[:, :, 0] = (injector_features[:, :, 0] - stats['injection_rate_mean']) / stats['injection_rate_std']
            injector_features[:, :, 1] = (injector_features[:, :, 1] - stats['perm_mean']) / stats['perm_std']
            injector_features[:, :, 2] = (injector_features[:, :, 2] - stats['poro_mean']) / stats['poro_std']

        # === Build edge features ===
        # Use precomputed static features (9 features) + dynamic BHP differential (feature 9)
        num_p2p_edges = self.edge_index_p2p.shape[1]
        num_i2p_edges = self.edge_index_i2p.shape[1]

        edge_features_p2p = np.zeros((T, num_p2p_edges, 10), dtype=np.float32)
        edge_features_i2p = np.zeros((T, num_i2p_edges, 10), dtype=np.float32)

        # Copy static features (same for all timesteps)
        for t in range(T):
            edge_features_p2p[t, :, :9] = self.static_p2p_features  # Static features
            edge_features_i2p[t, :, :9] = self.static_i2p_features

        # Phase 1b: Add dynamic BHP differential (feature 9)
        # P2P edges: Pressure differential between connected producers
        for e in range(num_p2p_edges):
            src_idx = self.edge_index_p2p[0, e]
            dst_idx = self.edge_index_p2p[1, e]
            bhp_diff = np.abs(producer_bhp_psi[:, src_idx] - producer_bhp_psi[:, dst_idx])  # (T,)
            edge_features_p2p[:, e, 9] = bhp_diff

        # I2P edges: For injector-producer edges, use transmissibility-weighted injection influence
        # This captures how much the injector affects the producer based on pressure support
        for e in range(num_i2p_edges):
            inj_idx = self.edge_index_i2p[0, e]
            # Injection influence = injection_rate * transmissibility (higher trans = stronger influence)
            # Transmissibility is in static feature [5]
            trans = self.static_i2p_features[e, 5]  # Transmissibility for this edge
            inj_influence = injector_water[:, inj_idx] * trans  # (T,)
            edge_features_i2p[:, e, 9] = inj_influence

        # Normalize dynamic edge features if enabled
        if self.normalize and self.normalization_stats is not None:
            # BHP differential stats (compute on the fly for this scenario)
            bhp_diff_all = edge_features_p2p[:, :, 9].flatten()
            bhp_diff_mean = np.mean(bhp_diff_all) if len(bhp_diff_all) > 0 else 0.0
            bhp_diff_std = np.std(bhp_diff_all) + 1e-8
            edge_features_p2p[:, :, 9] = (edge_features_p2p[:, :, 9] - bhp_diff_mean) / bhp_diff_std

            # Injection influence stats (compute on the fly for this scenario)
            inj_inf_all = edge_features_i2p[:, :, 9].flatten()
            inj_inf_mean = np.mean(inj_inf_all) if len(inj_inf_all) > 0 else 0.0
            inj_inf_std = np.std(inj_inf_all) + 1e-8
            edge_features_i2p[:, :, 9] = (edge_features_i2p[:, :, 9] - inj_inf_mean) / inj_inf_std

        # === Targets ===
        target_oil = producer_oil.copy()  # (T, num_producers)
        target_water = producer_water.copy()  # (T, num_producers)

        # Normalize targets if enabled
        if self.normalize and self.normalization_stats is not None:
            stats = self.normalization_stats
            # Phase 1b: Apply log1p transformation before normalization
            if stats.get('use_log_transform', False):
                target_oil = np.log1p(target_oil)
                target_water = np.log1p(target_water)
            # Then apply z-score normalization
            target_oil = (target_oil - stats['oil_rate_mean']) / stats['oil_rate_std']
            target_water = (target_water - stats['water_rate_mean']) / stats['water_rate_std']

        # Convert to tensors
        return {
            'producer_features': torch.from_numpy(producer_features).float(),
            'injector_features': torch.from_numpy(injector_features).float(),
            'edge_features_p2p': torch.from_numpy(edge_features_p2p).float(),
            'edge_features_i2p': torch.from_numpy(edge_features_i2p).float(),
            'edge_index_p2p': self.edge_index_p2p,
            'edge_index_i2p': self.edge_index_i2p,
            'target_oil_rate': torch.from_numpy(target_oil).float(),
            'target_water_rate': torch.from_numpy(target_water).float(),
        }


def collate_batch(batch):
    """
    Custom collate function to handle batching of graph data with variable-length sequences.

    Edge indices are the same for all samples, so we don't batch them.
    """
    # Find max sequence length in batch
    max_len = max(item['producer_features'].shape[0] for item in batch)

    batch_size = len(batch)
    num_producers = batch[0]['producer_features'].shape[1]
    num_injectors = batch[0]['injector_features'].shape[1]
    prod_feat_dim = batch[0]['producer_features'].shape[2]
    inj_feat_dim = batch[0]['injector_features'].shape[2]
    num_p2p_edges = batch[0]['edge_features_p2p'].shape[1]
    num_i2p_edges = batch[0]['edge_features_i2p'].shape[1]
    edge_feat_dim = batch[0]['edge_features_p2p'].shape[2]

    # Initialize padded tensors
    producer_features = torch.zeros(batch_size, max_len, num_producers, prod_feat_dim)
    injector_features = torch.zeros(batch_size, max_len, num_injectors, inj_feat_dim)
    edge_features_p2p = torch.zeros(batch_size, max_len, num_p2p_edges, edge_feat_dim)
    edge_features_i2p = torch.zeros(batch_size, max_len, num_i2p_edges, edge_feat_dim)
    target_oil = torch.zeros(batch_size, max_len, num_producers)
    target_water = torch.zeros(batch_size, max_len, num_producers)

    # Fill in actual data
    for i, item in enumerate(batch):
        seq_len = item['producer_features'].shape[0]
        producer_features[i, :seq_len] = item['producer_features']
        injector_features[i, :seq_len] = item['injector_features']
        edge_features_p2p[i, :seq_len] = item['edge_features_p2p']
        edge_features_i2p[i, :seq_len] = item['edge_features_i2p']
        target_oil[i, :seq_len] = item['target_oil_rate']
        target_water[i, :seq_len] = item['target_water_rate']

    # Edge indices are the same for all samples
    edge_index_p2p = batch[0]['edge_index_p2p']
    edge_index_i2p = batch[0]['edge_index_i2p']

    return {
        'producer_features': producer_features,
        'injector_features': injector_features,
        'edge_features_p2p': edge_features_p2p,
        'edge_features_i2p': edge_features_i2p,
        'edge_index_p2p': edge_index_p2p,
        'edge_index_i2p': edge_index_i2p,
        'target_oil_rate': target_oil,
        'target_water_rate': target_water,
    }
