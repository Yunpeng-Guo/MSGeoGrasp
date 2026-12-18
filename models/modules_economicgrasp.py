import math

import torch
import torch.nn as nn
import torch.nn.functional as F

import libs.pointnet2.pytorch_utils as pt_utils
from libs.pointnet2.pointnet2_utils import CylinderQueryAndGroup
from models.msgeo import FEATURE_DIM, GEOMETRY_DIM, SCALES, fuse_scales, local_geometry
from utils.loss_utils import batch_viewpoint_params_to_matrix, generate_grasp_views


class GraspableNet(nn.Module):
    def __init__(self, seed_feature_dim):
        super().__init__()
        self.in_dim = seed_feature_dim
        self.conv_graspable = nn.Conv1d(self.in_dim, 3, 1)

    def forward(self, seed_features, end_points):
        graspable_score = self.conv_graspable(seed_features)  # [B, 3, 20000]
        end_points["objectness_score"] = graspable_score[:, :2]
        end_points["graspness_score"] = graspable_score[:, 2]
        return end_points


class ViewNet(nn.Module):
    def __init__(self, num_view, seed_feature_dim, is_training=True):
        super().__init__()
        self.num_view = num_view
        self.in_dim = seed_feature_dim
        self.is_training = is_training
        self.conv1 = nn.Conv1d(self.in_dim, self.in_dim, 1)
        self.conv2 = nn.Conv1d(self.in_dim, self.num_view, 1)

    def forward(self, seed_features, end_points):
        B, _, num_seed = seed_features.size()
        res_features = F.relu(self.conv1(seed_features), inplace=True)
        features = self.conv2(res_features)
        view_score = features.transpose(1, 2).contiguous()  # [B, 1024, 300]
        end_points["view_score"] = view_score

        if self.is_training:
            # normalize view graspness score to 0~1
            view_score_ = view_score.clone().detach()
            view_score_max, _ = torch.max(view_score_, dim=2)
            view_score_min, _ = torch.min(view_score_, dim=2)
            view_score_max = view_score_max.unsqueeze(-1).expand(-1, -1, self.num_view)
            view_score_min = view_score_min.unsqueeze(-1).expand(-1, -1, self.num_view)
            view_score_ = (view_score_ - view_score_min) / (view_score_max - view_score_min + 1e-8)

            top_view_inds = []
            for i in range(B):
                top_view_inds_batch = torch.multinomial(view_score_[i], 1, replacement=False)
                top_view_inds.append(top_view_inds_batch)
            top_view_inds = torch.stack(top_view_inds, dim=0).squeeze(-1)  # [B, 1024]
        else:
            template_views = generate_grasp_views(self.num_view).to(features.device)  # [300, 3]
            template_views = (
                template_views.view(1, 1, self.num_view, 3).expand(B, num_seed, -1, -1).contiguous()
            )

            _, top_view_inds = torch.max(view_score, dim=2)  # [B, 1024]
            top_view_inds_expand = top_view_inds.view(B, num_seed, 1, 1).expand(-1, -1, -1, 3).contiguous()
            vp_xyz = torch.gather(template_views, 2, top_view_inds_expand).squeeze(2)  # [B, 1024, 3]
            vp_xyz_flat = vp_xyz.view(-1, 3)
            batch_angle = torch.zeros(vp_xyz_flat.size(0), dtype=vp_xyz.dtype, device=vp_xyz.device)
            vp_rot = batch_viewpoint_params_to_matrix(-vp_xyz_flat, batch_angle).view(B, num_seed, 3, 3)
            end_points["grasp_top_view_xyz"] = vp_xyz
            end_points["grasp_top_view_rot"] = vp_rot

        end_points["grasp_top_view_inds"] = top_view_inds
        return end_points, res_features


class Cylinder_Grouping_Global_Interaction(nn.Module):
    """Encode four cylinders per seed, optionally adding a fixed PCA prior."""

    def __init__(self, seed_feature_dim, geometry):
        super().__init__()
        self.groupers = nn.ModuleList(
            CylinderQueryAndGroup(
                radius=radius, hmin=-0.02, hmax=0.04, nsample=samples, ret_grouped_xyz=geometry
            )
            for radius, samples in SCALES
        )
        # Preserve the original module names and creation order for both stages.
        self.scale_mlps = nn.ModuleList(
            pt_utils.SharedMLP([3 + seed_feature_dim, FEATURE_DIM, FEATURE_DIM], bn=True) for _ in SCALES
        )
        self.scale_mlps2 = nn.ModuleList(
            pt_utils.SharedMLP([3 + FEATURE_DIM, FEATURE_DIM, FEATURE_DIM], bn=True) for _ in SCALES
        )
        self.scale_attention = nn.Sequential(
            nn.Linear(FEATURE_DIM, 128), nn.ReLU(inplace=True), nn.Linear(128, 1)
        )
        self.geom_fc = None
        if geometry:
            self.geom_fc = nn.Conv1d(FEATURE_DIM + GEOMETRY_DIM, FEATURE_DIM, 1)
            # Start fine-tuning with the exact MS output: [I, 0] and zero bias.
            nn.init.eye_(self.geom_fc.weight[:, :, 0])
            nn.init.zeros_(self.geom_fc.bias)

        self.local_interaction_module = AttentionModule(dim=3 + FEATURE_DIM, n_head=1, msa_dropout=0.05)

    def _encode_scale(self, index, grouped, centers):
        """Apply EconomicGrasp's local interaction with scale-specific MLPs."""
        batch, _, seeds, samples = grouped.shape
        features = self.scale_mlps[index](grouped)
        coords = centers.expand(-1, -1, -1, samples)
        tokens = torch.cat([features, coords], dim=1).permute(0, 2, 3, 1).contiguous()
        tokens = tokens.view(batch * seeds, samples, FEATURE_DIM + 3)
        tokens = self.local_interaction_module(tokens, tokens, tokens, mask=None)
        features = tokens.view(batch, seeds, samples, FEATURE_DIM + 3).permute(0, 3, 1, 2).contiguous()
        features = self.scale_mlps2[index](features)
        return F.max_pool2d(features, kernel_size=(1, samples)).squeeze(-1)

    def forward(self, seed_xyz_graspable, seed_features_graspable, vp_rot):
        xyz = seed_xyz_graspable
        centers = xyz.transpose(1, 2).unsqueeze(-1)
        features, descriptors = [], []
        for index, grouper in enumerate(self.groupers):
            grouped = grouper(xyz, xyz, vp_rot, seed_features_graspable)
            if self.geom_fc is not None:
                grouped, local_xyz = grouped
                descriptors.append(local_geometry(local_xyz, vp_rot, grouper.radius))
            features.append(self._encode_scale(index, grouped, centers))

        fused = fuse_scales(features, self.scale_attention)
        if self.geom_fc is None:
            return fused

        # Learned attention applies only to features. PCA uses an equal-weight mean.
        geometry = torch.stack(descriptors).mean(dim=0)
        return self.geom_fc(torch.cat([fused, geometry], dim=1))


class Grasp_Head_Local_Interaction(nn.Module):
    def __init__(self, num_angle, num_depth):
        super().__init__()
        self.num_angle = num_angle
        self.num_depth = num_depth
        self.conv_angle_feature = nn.Conv1d(256, 64, 1)
        self.conv_depth_feature = nn.Conv1d(256, 64, 1)
        self.conv_width_feature = nn.Conv1d(256, 64, 1)
        self.conv_score_feature = nn.Conv1d(256, 64, 1)

        # global interaction module
        self.global_interaction_module = AttentionModule(dim=64, n_head=1, msa_dropout=0.05)

        self.conv_angle = nn.Conv1d(64, num_angle + 1, 1)
        self.conv_depth = nn.Conv1d(64, num_depth + 1, 1)
        self.conv_width = nn.Conv1d(64, 1, 1)
        self.conv_score = nn.Conv1d(64, 6, 1)  # use classification for score learning

    def forward(self, vp_features, end_points):
        B = vp_features.size(0)
        angle_features = self.conv_angle_feature(vp_features)
        depth_features = self.conv_depth_feature(vp_features)
        width_features = self.conv_width_feature(vp_features)
        score_features = self.conv_score_feature(vp_features)

        angle_features = angle_features.permute(0, 2, 1).contiguous().view(-1, 64).unsqueeze(1)
        depth_features = depth_features.permute(0, 2, 1).contiguous().view(-1, 64).unsqueeze(1)
        width_features = width_features.permute(0, 2, 1).contiguous().view(-1, 64).unsqueeze(1)
        score_features = score_features.permute(0, 2, 1).contiguous().view(-1, 64).unsqueeze(1)

        interaction_feature = torch.cat(
            [angle_features, depth_features, width_features, score_features], dim=1
        )
        interaction_feature = self.global_interaction_module(
            interaction_feature, interaction_feature, interaction_feature, mask=None
        )

        angle_features = interaction_feature[:, 0, :].view(B, -1, 64).permute(0, 2, 1)
        depth_features = interaction_feature[:, 1, :].view(B, -1, 64).permute(0, 2, 1)
        width_features = interaction_feature[:, 2, :].view(B, -1, 64).permute(0, 2, 1)
        score_features = interaction_feature[:, 3, :].view(B, -1, 64).permute(0, 2, 1)

        angle_logits = self.conv_angle(angle_features)
        depth_logits = self.conv_depth(depth_features)
        width_features = self.conv_width(width_features)
        score_features = self.conv_score(score_features)
        end_points["grasp_angle_pred"] = angle_logits
        end_points["grasp_depth_pred"] = depth_logits
        end_points["grasp_score_pred"] = score_features
        end_points["grasp_width_pred"] = width_features
        return end_points


class MultiHeadAttn(nn.Module):
    def __init__(self, dim, nhead, dropout=0.1):
        super().__init__()
        self.dim = dim
        self.nhead = nhead
        self.head_dim = int(dim // nhead)
        assert self.nhead * self.head_dim == self.dim
        self.linears = nn.ModuleList([nn.Linear(dim, dim) for _ in range(4)])
        if dropout == 0:
            self.dropout = None
        else:
            self.dropout = nn.Dropout(dropout)

    @staticmethod
    def attention(queries, keys, values, mask=None, dropout=None):
        """
        queries: B x H x S x headdim
        keys: B x H x L x headdim
        values: B x H x L x headdim
        mask: B x 1 x S x L
        """
        head_dim = queries.size(-1)
        scores = queries @ keys.transpose(-1, -2) / math.sqrt(head_dim)  # B x H x S x L
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        scores = torch.softmax(scores, dim=-1)
        if dropout is not None:
            scores = dropout(scores)
        return scores @ values  # B x H x S x head_dim

    def forward(self, query, key, value, mask=None):
        """(bs, len, feat_dim)
        query: B x S x D
        key: B x L x D
        value: B x L x D
        mask: B x S x L
        """
        batch_size = query.size(0)
        if mask is not None:
            mask = mask.unsqueeze(1)  # B x 1 x S x L, 1 for heads
        queries, keys, values = [
            layer(x).view(batch_size, -1, self.nhead, self.head_dim).transpose(1, 2)
            for layer, x in zip(self.linears[:3], (query, key, value))
        ]  # (bs, nhead, max_len, head_dim) for word feat
        result = self.attention(queries, keys, values, mask, self.dropout)  # (bs, nhead, max_len, head_dim)
        result = result.transpose(1, 2).contiguous().view(batch_size, -1, self.dim)  # (bs, max_len, dim)

        return self.linears[-1](result)


class AttentionModule(nn.Module):
    def __init__(self, dim, n_head, msa_dropout):
        super().__init__()
        self.dim = dim
        self.msa = MultiHeadAttn(dim, n_head, dropout=msa_dropout)
        self.norm1 = nn.LayerNorm(dim)

    def forward(self, q, k, v, mask):
        msa = self.msa(q, k, v, mask)
        x = self.norm1(v + msa)

        return x
