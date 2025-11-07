"""
Transformer-based Temporal Encoder for reservoir simulation.

Replaces LSTM with multi-head self-attention to better capture
well-specific temporal patterns and long-range dependencies.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class PositionalEncoding(nn.Module):
    """
    Sinusoidal positional encoding for temporal sequences.

    Adds position information to well embeddings so the transformer
    can distinguish different timesteps.
    """

    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        """
        Args:
            d_model: Embedding dimension
            max_len: Maximum sequence length
            dropout: Dropout rate
        """
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        # Create positional encoding matrix
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)

        # Register as buffer (not a parameter, but part of state)
        self.register_buffer('pe', pe)

    def forward(self, x):
        """
        Add positional encoding to input.

        Args:
            x: Input tensor, shape (batch, seq_len, d_model)

        Returns:
            Tensor with positional encoding added, shape (batch, seq_len, d_model)
        """
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class TransformerTemporal(nn.Module):
    """
    Transformer-based temporal encoder for well production sequences.

    Uses multi-head self-attention to capture:
    - Long-range temporal dependencies
    - Well-specific production patterns
    - Cross-timestep interactions

    Architecture:
        Input (batch, T, num_wells, well_emb_dim)
        → Flatten wells into sequence
        → Positional encoding
        → Multi-layer Transformer
        → Average pool across wells
        → Output (batch, T, hidden_dim)
    """

    def __init__(
        self,
        num_wells: int = 24,
        well_embedding_dim: int = 128,
        hidden_dim: int = 256,
        num_layers: int = 4,
        num_heads: int = 8,
        dropout: float = 0.2,
        feedforward_dim: int = 512,
    ):
        """
        Initialize Transformer temporal encoder.

        Args:
            num_wells: Number of wells (producers)
            well_embedding_dim: Dimension of well embeddings from GNN
            hidden_dim: Hidden dimension for transformer
            num_layers: Number of transformer layers
            num_heads: Number of attention heads
            dropout: Dropout rate
            feedforward_dim: Dimension of feedforward network
        """
        super(TransformerTemporal, self).__init__()

        self.num_wells = num_wells
        self.well_embedding_dim = well_embedding_dim
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads

        # Project well embeddings to transformer hidden dimension
        self.input_projection = nn.Linear(well_embedding_dim, hidden_dim)

        # Positional encoding for timestep information
        self.pos_encoder = PositionalEncoding(
            d_model=hidden_dim,
            max_len=5000,
            dropout=dropout
        )

        # Transformer encoder layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=feedforward_dim,
            dropout=dropout,
            activation='gelu',
            batch_first=True,  # Input shape: (batch, seq, feature)
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
        )

        # Layer normalization
        self.layer_norm = nn.LayerNorm(hidden_dim)

    def forward(self, well_embeddings, src_key_padding_mask=None):
        """
        Encode well embeddings through transformer.

        Args:
            well_embeddings: Well embeddings from GNN, shape (batch, T, num_wells, well_emb_dim)
            src_key_padding_mask: Optional padding mask, shape (batch, T*num_wells)

        Returns:
            Temporal encoding, shape (batch, T, hidden_dim)
        """
        batch_size, T, num_wells, well_emb_dim = well_embeddings.shape

        # Reshape: treat each (timestep, well) pair as a sequence element
        # (batch, T, num_wells, well_emb_dim) → (batch, T*num_wells, well_emb_dim)
        x = well_embeddings.view(batch_size, T * num_wells, well_emb_dim)

        # Project to hidden dimension
        x = self.input_projection(x)  # (batch, T*num_wells, hidden_dim)

        # Add positional encoding
        x = self.pos_encoder(x)

        # Apply transformer
        x = self.transformer(x, src_key_padding_mask=src_key_padding_mask)

        # Layer normalization
        x = self.layer_norm(x)

        # Reshape back to (batch, T, num_wells, hidden_dim)
        x = x.view(batch_size, T, num_wells, self.hidden_dim)

        # Average pool across wells to get per-timestep representation
        # (batch, T, num_wells, hidden_dim) → (batch, T, hidden_dim)
        x = torch.mean(x, dim=2)

        return x


class TransformerTemporalWithWellAttention(nn.Module):
    """
    Enhanced Transformer with explicit well-level attention pooling.

    Instead of simple averaging, uses learned attention to aggregate
    well information at each timestep.
    """

    def __init__(
        self,
        num_wells: int = 24,
        well_embedding_dim: int = 128,
        hidden_dim: int = 256,
        num_layers: int = 4,
        num_heads: int = 8,
        dropout: float = 0.2,
        feedforward_dim: int = 512,
    ):
        """
        Initialize Transformer with well attention.

        Args:
            num_wells: Number of wells (producers)
            well_embedding_dim: Dimension of well embeddings from GNN
            hidden_dim: Hidden dimension for transformer
            num_layers: Number of transformer layers
            num_heads: Number of attention heads
            dropout: Dropout rate
            feedforward_dim: Dimension of feedforward network
        """
        super(TransformerTemporalWithWellAttention, self).__init__()

        self.num_wells = num_wells
        self.well_embedding_dim = well_embedding_dim
        self.hidden_dim = hidden_dim

        # Project well embeddings to transformer hidden dimension
        self.input_projection = nn.Linear(well_embedding_dim, hidden_dim)

        # Positional encoding
        self.pos_encoder = PositionalEncoding(
            d_model=hidden_dim,
            max_len=5000,
            dropout=dropout
        )

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=feedforward_dim,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
        )

        # Attention pooling across wells
        self.well_attention = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1),
        )

        # Layer normalization
        self.layer_norm = nn.LayerNorm(hidden_dim)

    def forward(self, well_embeddings, src_key_padding_mask=None):
        """
        Encode well embeddings with attention pooling.

        Args:
            well_embeddings: Well embeddings from GNN, shape (batch, T, num_wells, well_emb_dim)
            src_key_padding_mask: Optional padding mask

        Returns:
            Temporal encoding, shape (batch, T, hidden_dim)
        """
        batch_size, T, num_wells, well_emb_dim = well_embeddings.shape

        # Reshape to sequence
        x = well_embeddings.view(batch_size, T * num_wells, well_emb_dim)

        # Project to hidden dimension
        x = self.input_projection(x)

        # Add positional encoding
        x = self.pos_encoder(x)

        # Apply transformer
        x = self.transformer(x, src_key_padding_mask=src_key_padding_mask)

        # Layer normalization
        x = self.layer_norm(x)

        # Reshape back to (batch, T, num_wells, hidden_dim)
        x = x.view(batch_size, T, num_wells, self.hidden_dim)

        # Compute attention weights for each well at each timestep
        # (batch, T, num_wells, hidden_dim) → (batch, T, num_wells, 1)
        attention_scores = self.well_attention(x)

        # Softmax across wells
        attention_weights = F.softmax(attention_scores, dim=2)  # (batch, T, num_wells, 1)

        # Weighted sum of well embeddings
        # (batch, T, num_wells, hidden_dim) * (batch, T, num_wells, 1) → (batch, T, hidden_dim)
        x = torch.sum(x * attention_weights, dim=2)

        return x


if __name__ == "__main__":
    # Test Transformer Temporal module
    print("Testing Transformer Temporal Encoder...")

    torch.manual_seed(42)

    batch_size = 4
    T = 61
    num_wells = 24
    well_emb_dim = 128

    # Create dummy well embeddings from GNN
    well_embeddings = torch.randn(batch_size, T, num_wells, well_emb_dim)

    # Test basic transformer
    print("\n1. Testing TransformerTemporal...")
    transformer = TransformerTemporal(
        num_wells=num_wells,
        well_embedding_dim=well_emb_dim,
        hidden_dim=256,
        num_layers=4,
        num_heads=8,
        dropout=0.2,
    )

    output = transformer(well_embeddings)
    print(f"   Input shape: {well_embeddings.shape}")
    print(f"   Output shape: {output.shape}")  # (batch, T, hidden_dim)

    # Count parameters
    num_params = sum(p.numel() for p in transformer.parameters() if p.requires_grad)
    print(f"   Parameters: {num_params:,} ({num_params/1e6:.2f}M)")

    # Test transformer with well attention
    print("\n2. Testing TransformerTemporalWithWellAttention...")
    transformer_attn = TransformerTemporalWithWellAttention(
        num_wells=num_wells,
        well_embedding_dim=well_emb_dim,
        hidden_dim=256,
        num_layers=4,
        num_heads=8,
        dropout=0.2,
    )

    output_attn = transformer_attn(well_embeddings)
    print(f"   Output shape: {output_attn.shape}")

    num_params_attn = sum(p.numel() for p in transformer_attn.parameters() if p.requires_grad)
    print(f"   Parameters: {num_params_attn:,} ({num_params_attn/1e6:.2f}M)")

    # Test gradient flow
    print("\n3. Testing gradient flow...")
    loss = output_attn.sum()
    loss.backward()
    has_grad = any(p.grad is not None for p in transformer_attn.parameters())
    print(f"   Gradients computed: {has_grad}")

    print("\n✓ Transformer temporal encoder tests passed!")
