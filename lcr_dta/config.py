from dataclasses import dataclass


@dataclass(frozen=True)
class LCRDTAConfig:
    drug_input_dim: int = 23
    protein_input_dim: int = 40
    fingerprint_dim: int = 2048
    hidden_dim: int = 256
    attention_heads: int = 8
    head_output_dim: int = 32
    drug_encoder_layers: int = 6
    protein_encoder_layers: int = 4
    protein_kernel_size: int = 7
    attention_dropout: float = 0.2
    representation_dropout: float = 0.1
    regression_dropout: float = 0.2
    layer_attention_hidden_dim: int = 128
    relation_projection_dim: int = 128
    regression_hidden_dim: int = 256

    def __post_init__(self):
        output_dim = self.attention_heads * self.head_output_dim
        if output_dim != self.hidden_dim:
            raise ValueError(
                "attention_heads * head_output_dim must equal hidden_dim "
                f"({output_dim} != {self.hidden_dim})"
            )
        if self.protein_kernel_size % 2 == 0:
            raise ValueError("protein_kernel_size must be odd")

