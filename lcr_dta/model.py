from typing import Dict, Tuple, Union

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch_geometric.data import Batch
from torch_geometric.nn import GATConv, SAGPooling, global_add_pool
from torch_geometric.utils import to_dense_batch

from .config import LCRDTAConfig


class ResidualGATBlock(nn.Module):
    """Residual graph-attention block used by both structural encoders."""

    def __init__(
        self,
        input_dim: int,
        head_output_dim: int,
        attention_heads: int,
        attention_dropout: float,
        representation_dropout: float,
        use_sequence_enhancement: bool = False,
        sequence_kernel_size: int = 7,
    ):
        super().__init__()
        output_dim = head_output_dim * attention_heads
        self.residual_projection = nn.Linear(input_dim, output_dim)
        self.use_sequence_enhancement = use_sequence_enhancement
        self.sequence_convolution = (
            nn.Conv1d(
                input_dim,
                input_dim,
                kernel_size=sequence_kernel_size,
                padding=sequence_kernel_size // 2,
            )
            if use_sequence_enhancement
            else None
        )
        self.graph_attention = GATConv(
            input_dim,
            head_output_dim,
            heads=attention_heads,
            dropout=attention_dropout,
        )
        self.graph_readout = SAGPooling(output_dim, min_score=-1)
        self.normalization = nn.LayerNorm(output_dim)
        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(representation_dropout)

    def _enhance_protein_sequence(self, node_features: Tensor, batch_index: Tensor) -> Tensor:
        dense_features, node_mask = to_dense_batch(node_features, batch_index)
        enhanced = self.sequence_convolution(dense_features.transpose(1, 2)).transpose(1, 2)
        return enhanced[node_mask]

    def forward(self, graph: Batch) -> Tuple[Batch, Tensor]:
        residual = self.residual_projection(graph.x)
        attention_input = graph.x
        if self.use_sequence_enhancement:
            attention_input = self._enhance_protein_sequence(graph.x, graph.batch)

        attention_output = self.graph_attention(attention_input, graph.edge_index)
        pooled_features, _, _, pooled_batch, _, _ = self.graph_readout(
            attention_output,
            graph.edge_index,
            batch=graph.batch,
        )
        graph_representation = global_add_pool(pooled_features, pooled_batch)

        graph.x = self.dropout(
            self.activation(self.normalization(attention_output + residual))
        )
        return graph, graph_representation


class LayerAttentionPool(nn.Module):
    """Sample-adaptive aggregation of graph representations across encoder layers."""

    def __init__(self, input_dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.score_network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, layer_representations: Tensor) -> Tuple[Tensor, Tensor]:
        scores = self.score_network(layer_representations)
        layer_weights = torch.softmax(scores, dim=1)
        aggregated = (layer_weights * layer_representations).sum(dim=1)
        return aggregated, layer_weights


class CrossLayerRelationHead(nn.Module):
    """Explicitly models relations between drug and protein encoding depths."""

    def __init__(
        self,
        drug_dim: int,
        protein_dim: int,
        drug_layers: int,
        protein_layers: int,
        projection_dim: int,
        dropout: float,
    ):
        super().__init__()
        self.output_dim = 2 * drug_layers + 2 * protein_layers + 2
        self.drug_projection = nn.Sequential(
            nn.Linear(drug_dim, projection_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.protein_projection = nn.Sequential(
            nn.Linear(protein_dim, projection_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

    def forward(self, drug_layers: Tensor, protein_layers: Tensor) -> Tuple[Tensor, Tensor]:
        projected_drug = F.normalize(self.drug_projection(drug_layers), dim=-1)
        projected_protein = F.normalize(self.protein_projection(protein_layers), dim=-1)
        relation_matrix = torch.bmm(
            projected_drug,
            projected_protein.transpose(1, 2),
        )

        row_maximum = relation_matrix.max(dim=2).values
        row_mean = relation_matrix.mean(dim=2)
        column_maximum = relation_matrix.max(dim=1).values
        column_mean = relation_matrix.mean(dim=1)
        global_mean = relation_matrix.mean(dim=(1, 2), keepdim=False).unsqueeze(-1)
        global_maximum = relation_matrix.amax(dim=(1, 2), keepdim=False).unsqueeze(-1)

        relation_features = torch.cat(
            [
                row_maximum,
                row_mean,
                column_maximum,
                column_mean,
                global_mean,
                global_maximum,
            ],
            dim=1,
        )
        return relation_features, relation_matrix


class DrugFingerprintProjection(nn.Module):
    def __init__(self, fingerprint_dim: int, output_dim: int):
        super().__init__()
        self.projection = nn.Sequential(
            nn.Linear(fingerprint_dim, output_dim),
            nn.BatchNorm1d(output_dim),
            nn.ReLU(),
        )

    def forward(self, fingerprint: Tensor) -> Tensor:
        return self.projection(fingerprint)


class AffinityRegressionHead(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, fused_representation: Tensor) -> Tensor:
        return self.network(fused_representation).squeeze(-1)


class LCRDTA(nn.Module):
    """Final LCR-DTA architecture described in the manuscript."""

    def __init__(self, config: LCRDTAConfig):
        super().__init__()
        self.config = config
        self.drug_input_normalization = nn.LayerNorm(config.drug_input_dim)
        self.protein_input_normalization = nn.LayerNorm(config.protein_input_dim)

        self.drug_encoder = self._build_encoder(
            input_dim=config.drug_input_dim,
            layer_count=config.drug_encoder_layers,
            use_sequence_enhancement=False,
        )
        self.protein_encoder = self._build_encoder(
            input_dim=config.protein_input_dim,
            layer_count=config.protein_encoder_layers,
            use_sequence_enhancement=True,
        )

        self.drug_layer_attention_pool = LayerAttentionPool(
            config.hidden_dim,
            config.layer_attention_hidden_dim,
            config.representation_dropout,
        )
        self.protein_layer_attention_pool = LayerAttentionPool(
            config.hidden_dim,
            config.layer_attention_hidden_dim,
            config.representation_dropout,
        )
        self.fingerprint_projection = DrugFingerprintProjection(
            config.fingerprint_dim,
            config.hidden_dim,
        )
        self.cross_layer_relation_head = CrossLayerRelationHead(
            drug_dim=config.hidden_dim,
            protein_dim=config.hidden_dim,
            drug_layers=config.drug_encoder_layers,
            protein_layers=config.protein_encoder_layers,
            projection_dim=config.relation_projection_dim,
            dropout=config.representation_dropout,
        )

        fusion_dim = 3 * config.hidden_dim + self.cross_layer_relation_head.output_dim
        self.affinity_regression_head = AffinityRegressionHead(
            fusion_dim,
            config.regression_hidden_dim,
            config.regression_dropout,
        )

    def _build_encoder(
        self,
        input_dim: int,
        layer_count: int,
        use_sequence_enhancement: bool,
    ) -> nn.ModuleList:
        layers = nn.ModuleList()
        current_dim = input_dim
        for _ in range(layer_count):
            layers.append(
                ResidualGATBlock(
                    input_dim=current_dim,
                    head_output_dim=self.config.head_output_dim,
                    attention_heads=self.config.attention_heads,
                    attention_dropout=self.config.attention_dropout,
                    representation_dropout=self.config.representation_dropout,
                    use_sequence_enhancement=use_sequence_enhancement,
                    sequence_kernel_size=self.config.protein_kernel_size,
                )
            )
            current_dim = self.config.hidden_dim
        return layers

    @staticmethod
    def _encode_graph(graph: Batch, encoder: nn.ModuleList) -> Tensor:
        layer_representations = []
        for layer in encoder:
            graph, graph_representation = layer(graph)
            layer_representations.append(graph_representation)
        return torch.stack(layer_representations, dim=1)

    def forward(
        self,
        drug_fingerprint: Tensor,
        drug_graph: Batch,
        protein_graph: Batch,
        return_auxiliary: bool = False,
    ) -> Union[Tensor, Tuple[Tensor, Dict[str, Tensor]]]:
        drug_graph.x = self.drug_input_normalization(drug_graph.x)
        protein_graph.x = self.protein_input_normalization(protein_graph.x)

        drug_layer_representations = self._encode_graph(drug_graph, self.drug_encoder)
        protein_layer_representations = self._encode_graph(protein_graph, self.protein_encoder)

        drug_representation, drug_layer_weights = self.drug_layer_attention_pool(
            drug_layer_representations
        )
        protein_representation, protein_layer_weights = self.protein_layer_attention_pool(
            protein_layer_representations
        )
        fingerprint_representation = self.fingerprint_projection(drug_fingerprint)
        relation_features, relation_matrix = self.cross_layer_relation_head(
            drug_layer_representations,
            protein_layer_representations,
        )

        fused_representation = torch.cat(
            [
                fingerprint_representation,
                drug_representation,
                protein_representation,
                relation_features,
            ],
            dim=-1,
        )
        affinity = self.affinity_regression_head(fused_representation)

        if not return_auxiliary:
            return affinity
        auxiliary = {
            "drug_layer_weights": drug_layer_weights,
            "protein_layer_weights": protein_layer_weights,
            "cross_layer_relation_matrix": relation_matrix,
        }
        return affinity, auxiliary

