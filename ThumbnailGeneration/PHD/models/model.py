import torch
import torch.nn as nn

from models.encoder import SegFormerX
from models.tools import MLP, init_module


class VideoSemanticSummarization(nn.Module):
    def __init__(self, input_dim, d_model, num_heads, dropout=0.1):
        super().__init__()
        self.query_projection = nn.Linear(input_dim, d_model)
        self.cross_attention = nn.MultiheadAttention(
            d_model, num_heads, dropout=dropout, batch_first=True
        )
        self.norm = nn.LayerNorm(d_model)
        self.ffn = MLP([d_model, d_model, d_model], activation="gelu", dropout=dropout)

    def forward(self, text_features, visual_features, video_mask):
        if text_features.ndim == 3 and text_features.shape[1] == 1:
            text_features = text_features[:, 0]
        expected = (visual_features.shape[0], self.query_projection.in_features)
        if text_features.shape != expected:
            raise ValueError(f"vid_text_feat must have shape {expected}")
        query = self.query_projection(text_features).unsqueeze(1)
        has_frames = video_mask.any(dim=1)
        padding_mask = ~video_mask
        padding_mask = padding_mask.clone()
        padding_mask[~has_frames, 0] = False
        values = visual_features.masked_fill(~video_mask.unsqueeze(-1), 0.0)
        attended, _ = self.cross_attention(
            query, values, values, key_padding_mask=padding_mask, need_weights=False
        )
        semantic = self.ffn(self.norm(query + attended)).squeeze(1)
        return semantic.masked_fill(~has_frames.unsqueeze(-1), 0.0)


class HierarchicalGatedFusion(nn.Module):
    def __init__(self, d_model, dropout=0.1):
        super().__init__()
        self.preference_projection = nn.Linear(2 * d_model, d_model)
        self.preference_norm = nn.LayerNorm(d_model)
        self.gate = nn.Linear(2 * d_model, d_model)
        self.output_norm = nn.LayerNorm(d_model)
        self.score = MLP([d_model, d_model, 1], activation="gelu", dropout=dropout)

    def forward(self, visual_features, id_features, semantic_features):
        preference = self.preference_norm(
            self.preference_projection(torch.cat([visual_features, id_features], dim=-1))
        )
        semantic = semantic_features.unsqueeze(1).expand_as(preference)
        gate = torch.sigmoid(self.gate(torch.cat([preference, semantic], dim=-1)))
        representation = self.output_norm(gate * preference + (1.0 - gate) * semantic)
        return self.score(representation).squeeze(-1)


class MultiScaleTemporalDetrLeaveFocal(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.model_cfg = cfg.model
        self.dataset_cfg = cfg.dataset
        d_model = self.model_cfg["d_model"]
        num_layers = self.model_cfg["num_layers_enc"]
        num_heads = self.model_cfg["n_head"]
        input_dim = self.model_cfg["input_id_dim"]
        input_text_dim = self.model_cfg.get("input_text_dim", input_dim)
        dropout = self.model_cfg.get("dropout", 0.1)
        if num_layers < 1 or num_heads < 1 or d_model % num_heads:
            raise ValueError("num_layers_enc must be positive and n_head must divide d_model")
        self.user_input = self.dataset_cfg["user_input"]
        self.video_input = self.dataset_cfg["video_input"]
        if self.user_input not in {"both", "image", "id"}:
            raise ValueError("user_input must be both, image, or id")
        if self.video_input not in {"both", "image", "id"}:
            raise ValueError("video_input must be both, image, or id")
        self.n_users = self.dataset_cfg["num_users"]
        self.n_item = self.dataset_cfg["num_items"]
        visual_user_max = self.n_users if self.user_input == "id" else -1
        id_user_max = -1 if self.user_input == "image" else self.n_users
        visual_video_max = self.n_item if self.video_input == "id" else -1
        id_video_max = -1 if self.video_input == "image" else self.n_item

        def make_backbone(user_max, video_max):
            return SegFormerX(
                d_model_in=d_model,
                d_model_lvls=[d_model] * num_layers,
                num_head_lvls=[num_heads] * num_layers,
                ff_dim_lvls=[d_model] * num_layers,
                sr_ratio_lvls=[1] * num_layers,
                use_patch_merge=[False] * num_layers,
                input_vid_dim=input_dim,
                input_usr_dim=input_dim,
                max_vid_len=self.dataset_cfg["T_max"],
                max_usr_len=1 if user_max != -1 else self.dataset_cfg["His_max"],
                user_id_max=user_max,
                video_id_max=video_max,
                output_layers=[-1],
                use_pe=self.model_cfg["use_pe"],
                model_cfg=self.model_cfg,
                dropout=dropout,
            )

        self.backbone1 = make_backbone(visual_user_max, visual_video_max)
        self.backbone2 = make_backbone(id_user_max, id_video_max)
        self.semantic_summary = VideoSemanticSummarization(
            input_text_dim, d_model, num_heads, dropout=dropout
        )
        self.fusion_module = HierarchicalGatedFusion(d_model, dropout=dropout)
        self.semantic_summary.apply(init_module)
        self.fusion_module.apply(init_module)

    def forward(self, usr_id, usr_feat, usr_mask, vid_id, vid_feat, vid_mask, vid_text_feat=None):
        if vid_text_feat is None:
            raise ValueError("vid_text_feat is required for video semantic summarization")
        if vid_mask.ndim != 2 or vid_mask.shape[1] == 0:
            raise ValueError("vid_mask must have shape [batch, nonzero_num_shots]")
        vid_mask = vid_mask.bool()
        visual_user = usr_id if self.user_input == "id" else usr_feat
        visual_video = vid_id if self.video_input == "id" else vid_feat
        id_user = usr_feat if self.user_input == "image" else usr_id
        id_video = vid_feat if self.video_input == "image" else vid_id
        visual_levels, _ = self.backbone1(
            usr_feat=visual_user, usr_mask=usr_mask, vid_feat=visual_video, vid_mask=vid_mask
        )
        id_levels, _ = self.backbone2(
            usr_feat=id_user, usr_mask=usr_mask, vid_feat=id_video, vid_mask=vid_mask
        )
        visual_features = visual_levels[-1]
        id_features = id_levels[-1]
        semantic_features = self.semantic_summary(vid_text_feat, visual_features, vid_mask)
        logits = self.fusion_module(visual_features, id_features, semantic_features)
        return logits.masked_fill(~vid_mask, -10000.0)
