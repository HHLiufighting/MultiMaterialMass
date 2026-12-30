"""Exact inference architecture of the released material-mixture model."""
from __future__ import annotations
import math
import torch
from torch import nn

class MaterialMixtureExpDeltaModel(nn.Module):
    """Predict a physical mixture mass and a bounded log-mass correction."""

    def __init__(self, feature_dim: int, max_abs_delta: float = 4.0):
        super().__init__()
        if max_abs_delta <= 0.0:
            raise ValueError("max_abs_delta must be positive")
        self.max_abs_delta = float(max_abs_delta)
        self.image_attention = nn.Sequential(nn.Linear(feature_dim, 128), nn.Tanh(), nn.Linear(128, 1))
        self.view_metadata_encoder = nn.Sequential(nn.Linear(3, feature_dim), nn.LayerNorm(feature_dim), nn.GELU())
        self.text_attention = nn.Sequential(nn.Linear(feature_dim, 64), nn.Tanh(), nn.Linear(64, 1))
        self.geometry_encoder = nn.Sequential(nn.Linear(6, 128), nn.LayerNorm(128), nn.GELU())
        self.fusion = nn.Sequential(
            nn.Linear(feature_dim * 2 + 128, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.15),
            nn.Linear(256, 128), nn.GELU(),
        )
        self.material_encoder = nn.Sequential(nn.Linear(feature_dim, 128), nn.LayerNorm(128), nn.GELU())
        self.material_score = nn.Sequential(nn.Linear(128 + 128 + 3, 128), nn.GELU(), nn.Linear(128, 1))
        self.void_score = nn.Sequential(nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 1))
        self.delta_head = nn.Sequential(
            nn.Linear(128 + 4, 64), nn.LayerNorm(64), nn.GELU(), nn.Linear(64, 1)
        )
        # Start with the correction disabled: corrected_mass == physical_mass.
        nn.init.zeros_(self.delta_head[-1].weight)
        nn.init.zeros_(self.delta_head[-1].bias)

    def forward(
        self,
        images: torch.Tensor,
        global_text: torch.Tensor,
        component_text: torch.Tensor,
        geometry: torch.Tensor,
        view_metadata: torch.Tensor,
        material_features: torch.Tensor,
        material_densities: torch.Tensor,
        material_mask: torch.Tensor,
        enable_correction: bool = True,
    ) -> dict[str, torch.Tensor]:
        enriched_images = images.float() + self.view_metadata_encoder(view_metadata)
        view_weights = torch.softmax(self.image_attention(enriched_images).squeeze(-1), dim=1)
        image_feature = (enriched_images * view_weights.unsqueeze(-1)).sum(dim=1)
        texts = torch.stack([global_text.float(), component_text.float()], dim=1)
        text_weights = torch.softmax(self.text_attention(texts).squeeze(-1), dim=1)
        text_feature = (texts * text_weights.unsqueeze(-1)).sum(dim=1)
        hidden = self.fusion(torch.cat([image_feature, text_feature, self.geometry_encoder(geometry)], dim=-1))

        material_key = self.material_encoder(material_features.float())
        expanded_hidden = hidden.unsqueeze(1).expand(-1, material_key.shape[1], -1)
        normalized_image = nn.functional.normalize(image_feature, dim=-1)
        normalized_text = nn.functional.normalize(text_feature, dim=-1)
        normalized_material = nn.functional.normalize(material_features.float(), dim=-1)
        image_similarity = (normalized_material * normalized_image.unsqueeze(1)).sum(dim=-1, keepdim=True)
        text_similarity = (normalized_material * normalized_text.unsqueeze(1)).sum(dim=-1, keepdim=True)
        log_density = (torch.log(material_densities.clamp_min(1.0)) - math.log(1000.0)).unsqueeze(-1) / 2.0
        score_input = torch.cat([expanded_hidden, material_key, log_density, image_similarity, text_similarity], dim=-1)
        material_logits = self.material_score(score_input).squeeze(-1)
        material_logits = material_logits.masked_fill(~material_mask, -1e9)
        void_logit = self.void_score(hidden)
        fractions = torch.softmax(torch.cat([material_logits, void_logit], dim=1), dim=1)
        material_fractions = fractions[:, :-1]
        void_fraction = fractions[:, -1]
        mixture_density = (material_fractions * material_densities).sum(dim=1)
        mesh_volume = torch.exp(geometry[:, 4])
        physical_mass = (mesh_volume * mixture_density).clamp_min(1e-8)

        correction_input = torch.cat([
            hidden,
            ((torch.log(physical_mass) - math.log(1.0)) / 4.0).unsqueeze(-1),
            ((torch.log(mixture_density.clamp_min(1.0)) - math.log(1000.0)) / 3.0).unsqueeze(-1),
            void_fraction.unsqueeze(-1),
            geometry[:, 5:6],
        ], dim=-1)
        raw_delta = self.delta_head(correction_input).squeeze(-1)
        delta = self.max_abs_delta * torch.tanh(raw_delta)
        if not enable_correction:
            delta = raw_delta * 0.0
        correction_factor = torch.exp(delta)
        corrected_mass = (physical_mass * correction_factor).clamp_min(1e-8)
        return {
            "mass": corrected_mass,
            "corrected_mass": corrected_mass,
            "physical_mass": physical_mass,
            "delta": delta,
            "correction_factor": correction_factor,
            "material_fractions": material_fractions,
            "void_fraction": void_fraction,
            "mixture_density": mixture_density,
            "view_weights": view_weights,
            "text_weights": text_weights,
        }
