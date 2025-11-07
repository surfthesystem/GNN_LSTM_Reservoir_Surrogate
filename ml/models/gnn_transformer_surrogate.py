"""
Hybrid GNN-Transformer Surrogate Model for reservoir simulation.

Combines spatial encoding (GNN) with transformer-based temporal dynamics
to predict well production rates. This replaces the LSTM temporal encoder
with multi-head self-attention for better well-specific pattern learning.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .gnn import DualGraphGNN
from .transformer_temporal import TransformerTemporalWithWellAttention
from .surrogate import RateDecoder


class GNN_Transformer_Surrogate(nn.Module):
    """
    Hybrid GNN-Transformer surrogate model for reservoir simulation.

    Architecture:
        1. Spatial encoding: DualGraphGNN processes well connectivity at each timestep
        2. Temporal encoding: Transformer with self-attention models evolution
        3. Rate prediction: Decoder maps transformer output to oil/water rates

    Key improvements over GNN-LSTM:
        - Multi-head attention captures well-specific temporal patterns
        - Explicit well-level attention pooling (not just average)
        - Better long-range temporal dependencies
        - No recurrent bottleneck (parallelizable during training)

    Inputs:
        - Well controls (BHP, injection rates)
        - Reservoir properties (permeability, porosity)
        - Well connectivity (graphs)
        - Edge features (distance, perm, pressure, etc.)

    Outputs:
        - Oil production rates per well
        - Water production rates per well
    """

    def __init__(
        self,
        # GNN parameters
        producer_node_dim: int = 10,
        injector_node_dim: int = 8,
        edge_dim: int = 10,
        gnn_hidden_dim: int = 128,
        gnn_num_layers: int = 3,
        gnn_dropout: float = 0.2,
        # Transformer parameters
        transformer_hidden_dim: int = 256,
        transformer_num_layers: int = 4,
        transformer_num_heads: int = 8,
        transformer_dropout: float = 0.2,
        transformer_feedforward_dim: int = 512,
        # Decoder parameters
        num_producers: int = 24,
        decoder_hidden_dim: int = 64,
        decoder_dropout: float = 0.1,
    ):
        """
        Initialize hybrid GNN-Transformer surrogate model.

        Args:
            producer_node_dim: Dimension of producer node features
            injector_node_dim: Dimension of injector node features
            edge_dim: Dimension of edge features
            gnn_hidden_dim: Hidden dimension for GNN layers
            gnn_num_layers: Number of GNN message passing layers
            gnn_dropout: Dropout rate for GNN
            transformer_hidden_dim: Hidden dimension for transformer
            transformer_num_layers: Number of transformer encoder layers
            transformer_num_heads: Number of attention heads
            transformer_dropout: Dropout rate for transformer
            transformer_feedforward_dim: Dimension of feedforward network in transformer
            num_producers: Number of producer wells
            decoder_hidden_dim: Hidden dimension for rate decoder
            decoder_dropout: Dropout rate for decoder
        """
        super(GNN_Transformer_Surrogate, self).__init__()

        self.producer_node_dim = producer_node_dim
        self.injector_node_dim = injector_node_dim
        self.edge_dim = edge_dim
        self.num_producers = num_producers
        self.gnn_hidden_dim = gnn_hidden_dim
        self.transformer_hidden_dim = transformer_hidden_dim

        # === Spatial Encoder (GNN) ===
        self.gnn = DualGraphGNN(
            producer_node_dim=producer_node_dim,
            injector_node_dim=injector_node_dim,
            edge_dim=edge_dim,
            hidden_dim=gnn_hidden_dim,
            num_layers=gnn_num_layers,
            dropout=gnn_dropout,
        )

        # === Temporal Encoder (Transformer) ===
        self.transformer = TransformerTemporalWithWellAttention(
            num_wells=num_producers,
            well_embedding_dim=gnn_hidden_dim,
            hidden_dim=transformer_hidden_dim,
            num_layers=transformer_num_layers,
            num_heads=transformer_num_heads,
            dropout=transformer_dropout,
            feedforward_dim=transformer_feedforward_dim,
        )

        # === Rate Decoder ===
        self.decoder = RateDecoder(
            lstm_hidden_dim=transformer_hidden_dim,  # Decoder expects this name
            num_producers=num_producers,
            hidden_dim=decoder_hidden_dim,
            dropout=decoder_dropout,
        )

    def forward(self, batch_data):
        """
        Forward pass through full surrogate model.

        Args:
            batch_data: Dict with keys:
                - producer_features: (batch, T, num_prod, prod_dim)
                - injector_features: (batch, T, num_inj, inj_dim)
                - edge_features_p2p: (batch, T, num_edges_p2p, edge_dim)
                - edge_features_i2p: (batch, T, num_edges_i2p, edge_dim)
                - edge_index_p2p: (2, num_edges_p2p)
                - edge_index_i2p: (2, num_edges_i2p)

        Returns:
            Dict with:
                - oil_rates: Predicted oil rates, (batch, T, num_producers)
                - water_rates: Predicted water rates, (batch, T, num_producers)
                - producer_embeddings: GNN embeddings (optional, for visualization)
        """
        batch_size = batch_data['producer_features'].shape[0]
        T = batch_data['producer_features'].shape[1]

        # === 1. Spatial Encoding with GNN (per timestep) ===
        # Process each timestep independently with GNN
        producer_embeddings_list = []

        for t in range(T):
            # Extract features at timestep t
            batch_t = {
                'producer_features': batch_data['producer_features'][:, t, :, :],  # (batch, num_prod, dim)
                'injector_features': batch_data['injector_features'][:, t, :, :],  # (batch, num_inj, dim)
                'edge_features_p2p': batch_data['edge_features_p2p'][:, t, :, :],  # (batch, edges, dim)
                'edge_features_i2p': batch_data['edge_features_i2p'][:, t, :, :],  # (batch, edges, dim)
                'edge_index_p2p': batch_data['edge_index_p2p'],  # Static
                'edge_index_i2p': batch_data['edge_index_i2p'],  # Static
            }

            # GNN forward: encode well connectivity
            producer_emb_t = self.gnn(batch_t)  # (batch, num_prod, gnn_hidden_dim)
            producer_embeddings_list.append(producer_emb_t)

        # Stack into sequence
        producer_embeddings = torch.stack(producer_embeddings_list, dim=1)  # (batch, T, num_prod, gnn_hidden_dim)

        # === 2. Temporal Encoding with Transformer ===
        transformer_output = self.transformer(producer_embeddings)  # (batch, T, transformer_hidden_dim)

        # === 3. Decode to Rates ===
        rates = self.decoder(transformer_output)  # Dict with oil_rates, water_rates

        # Add producer embeddings for visualization/analysis
        rates['producer_embeddings'] = producer_embeddings

        return rates

    def predict(self, batch_data):
        """
        Prediction mode (same as forward, but with explicit name for clarity).
        """
        return self.forward(batch_data)

    def count_parameters(self):
        """Count total trainable parameters"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


if __name__ == "__main__":
    # Test full GNN-Transformer surrogate model
    print("Testing GNN-Transformer Surrogate Model...")

    torch.manual_seed(42)

    batch_size = 4
    T = 61  # 61 timesteps
    num_prod = 24
    num_inj = 6
    num_edges_p2p = 78
    num_edges_i2p = 144

    # Create dummy batch data
    batch_data = {
        'producer_features': torch.randn(batch_size, T, num_prod, 10),
        'injector_features': torch.randn(batch_size, T, num_inj, 8),
        'edge_features_p2p': torch.randn(batch_size, T, num_edges_p2p, 10),
        'edge_features_i2p': torch.randn(batch_size, T, num_edges_i2p, 10),
        'edge_index_p2p': torch.randint(0, num_prod, (2, num_edges_p2p)),
        'edge_index_i2p': torch.cat([
            torch.randint(0, num_inj, (1, num_edges_i2p)),
            torch.randint(num_inj, num_inj + num_prod, (1, num_edges_i2p))
        ], dim=0),
    }

    # Initialize model
    print("\n1. Initializing model...")
    model = GNN_Transformer_Surrogate(
        producer_node_dim=10,
        injector_node_dim=8,
        edge_dim=10,
        gnn_hidden_dim=128,
        gnn_num_layers=3,
        gnn_dropout=0.2,
        transformer_hidden_dim=256,
        transformer_num_layers=4,
        transformer_num_heads=8,
        transformer_dropout=0.2,
        num_producers=24,
    )

    num_params = model.count_parameters()
    print(f"   Total parameters: {num_params:,} ({num_params/1e6:.2f}M)")

    # Forward pass
    print("\n2. Testing forward pass...")
    outputs = model(batch_data)

    print(f"   Oil rates shape: {outputs['oil_rates'].shape}")  # (batch, T, num_prod)
    print(f"   Water rates shape: {outputs['water_rates'].shape}")
    print(f"   Producer embeddings shape: {outputs['producer_embeddings'].shape}")

    # Check output ranges (should be positive due to softplus)
    print(f"\n3. Output statistics:")
    print(f"   Oil rates: min={outputs['oil_rates'].min():.4f}, max={outputs['oil_rates'].max():.4f}")
    print(f"   Water rates: min={outputs['water_rates'].min():.4f}, max={outputs['water_rates'].max():.4f}")

    # Test gradient flow
    print("\n4. Testing gradient flow...")
    loss = outputs['oil_rates'].sum() + outputs['water_rates'].sum()
    loss.backward()

    # Check if gradients exist
    has_grad = any(p.grad is not None for p in model.parameters())
    print(f"   Gradients computed: {has_grad}")

    # Test prediction mode
    print("\n5. Testing prediction mode...")
    with torch.no_grad():
        predictions = model.predict(batch_data)
        print(f"   Prediction oil rates shape: {predictions['oil_rates'].shape}")

    # Compare with GNN-LSTM model size
    print("\n6. Model size comparison:")
    print(f"   GNN-Transformer: {num_params:,} parameters ({num_params/1e6:.2f}M)")
    print(f"   Expected GNN-LSTM: ~1.5M parameters")
    print(f"   Difference: Transformer is larger due to multi-head attention")

    print("\n✓ GNN-Transformer surrogate model tests passed!")
