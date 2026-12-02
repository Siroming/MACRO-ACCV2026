# Copyright (c) 2026 Yiming Chen (MACRO contributions).
# See LICENSE.txt and NOTICE.txt for terms and third-party notices.

# MACRO contribution notes
# MACRO modifications: head/pelvis detection and entry-type embeddings,
# entry-dependent person centers, cross-entry duplicate filtering, and
# local pose-refinement integration. Shared mesh regression builds on Multi-HMR.
# Existing upstream attribution and license notices are retained below.

# Multi-HMR
# Copyright (c) 2024-present NAVER Corp.
# CC BY-NC-SA 4.0 license

from torch import nn
import torch
import numpy as np
import roma
import copy

from utils import (
    unpatch,
    inverse_perspective_projection,
    undo_focal_length_normalization,
    undo_log_depth,
)
from core.blocks import (
    Dinov2Backbone,
    FourierPositionEncoding,
    TransformerDecoder,
    SMPL_Layer,
    PartRefineMLP,
)
from utils import rot6d_to_rotmat, rebatch, pad_to_max
import torch.nn as nn
import numpy as np
import einops
from utils.constants import MEAN_PARAMS


class Model(nn.Module):
    """A ViT backbone followed by a "HPH" head (stack of cross attention layers with queries corresponding to detected humans.)"""

    def __init__(
        self,
        backbone="dinov2_vitb14",
        pretrained_backbone=False,
        img_size=896,
        camera_embedding="geometric",  # geometric encodes viewing directions with fourrier encoding
        camera_embedding_num_bands=16,  # increase the size of the camera embedding
        camera_embedding_max_resolution=64,  # does not increase the size of the camera embedding
        nearness=True,  # regress log(1/z)
        xat_depth=2,  # number of cross attention block (SA, CA, MLP) in the HPH head.
        xat_num_heads=8,  # Number of attention heads
        dict_smpl_layer=None,
        person_center="head",
        multi_entry_detection=0,
        part_refine_enable=0,
        part_refine_hand=0,
        part_refine_hidden_dim=1024,
        part_refine_dropout=0.0,
        part_refine_residual_scale=0.05,
        part_refine_detach_anchor=1,
        part_refine_hand_gate_enable=0,
        part_refine_hand_gate_init_bias=-2.0,
        clip_dist=True,
        num_betas=10,
        *args,
        **kwargs,
    ):
        super().__init__()

        # Save options
        self.img_size = img_size
        self.nearness = nearness
        self.clip_dist = bool(clip_dist)
        self.xat_depth = xat_depth
        self.xat_num_heads = xat_num_heads
        self.num_betas = num_betas
        self.person_center = person_center
        self.multi_entry_detection = bool(multi_entry_detection)
        self.entry_names = ("head", "pelvis")
        self.num_entry_types = len(self.entry_names)
        self.num_detection_channels = self.num_entry_types
        self.part_refine_enable = bool(part_refine_enable)
        self.part_refine_hand = bool(part_refine_hand)
        self.part_refine_hidden_dim = int(part_refine_hidden_dim)
        self.part_refine_dropout = float(part_refine_dropout)
        self.part_refine_residual_scale = float(part_refine_residual_scale)
        self.part_refine_detach_anchor = bool(part_refine_detach_anchor)
        self.part_refine_hand_gate_enable = bool(part_refine_hand_gate_enable)
        self.part_refine_hand_gate_init_bias = float(part_refine_hand_gate_init_bias)

        # Setup backbone
        self.backbone = Dinov2Backbone(backbone, pretrained=pretrained_backbone)
        self.embed_dim = self.backbone.embed_dim
        self.patch_size = self.backbone.patch_size
        assert self.img_size % self.patch_size == 0, "Invalid img size"

        # Camera instrinsics
        self.fovn = 60
        self.camera_embedding = camera_embedding
        self.camera_embed_dim = 0
        if self.camera_embedding is not None:
            if not self.camera_embedding == "geometric":
                raise NotImplementedError(
                    "Only geometric camera embedding is implemented"
                )
            self.camera = FourierPositionEncoding(
                n=3,
                num_bands=camera_embedding_num_bands,
                max_resolution=camera_embedding_max_resolution,
            )

            
            self.camera_embed_dim = self.camera.channels

        # Heads - Detection
        self.mlp_classif = regression_mlp(
            [self.embed_dim, self.embed_dim, 1]
        )  # bg or human

        # Heads - Human properties
        self.mlp_offset = regression_mlp([self.embed_dim, self.embed_dim, 2])  # offset
        self.mlp_classif_multi = None
        self.mlp_offset_multi = None
        self.entry_type_embedding = None
        if self.multi_entry_detection:
            self.mlp_classif_multi = regression_mlp(
                [self.embed_dim, self.embed_dim, self.num_detection_channels]
            )
            self.mlp_offset_multi = regression_mlp(
                [self.embed_dim, self.embed_dim, self.num_detection_channels * 2]
            )
            self.entry_type_embedding = nn.Embedding(
                self.num_entry_types, self.embed_dim + self.camera_embed_dim
            )
            torch.nn.init.normal_(self.entry_type_embedding.weight, std=0.02)

        # SMPL Layers
        self.nrot = 53
        dict_smpl_layer = {
            "neutral": {
                10: SMPL_Layer(
                    type="smplx",
                    gender="neutral",
                    num_betas=10,
                    kid=False,
                    person_center=person_center,
                ),
                11: SMPL_Layer(
                    type="smplx",
                    gender="neutral",
                    num_betas=11,
                    kid=False,
                    person_center=person_center,
                ),
            }
        }
        _moduleDict = []
        for k, _smpl_layer in dict_smpl_layer.items():
            for x, y in _smpl_layer.items():
                _moduleDict.append([f"{k}_{x}", copy.deepcopy(y)])
        self.smpl_layer = nn.ModuleDict(_moduleDict)
        ref_smpl_layer = self.smpl_layer[f"neutral_{self.num_betas}"]
        if self.multi_entry_detection:
            entry_joint_idx = torch.tensor(
                [
                    ref_smpl_layer.joint_names.index("head"),
                    ref_smpl_layer.joint_names.index("pelvis"),
                ],
                dtype=torch.long,
            )
            self.register_buffer("entry_person_center_indices", entry_joint_idx)
        else:
            self.entry_person_center_indices = None

        # wrist-centered hand refinement
        joint_names = ref_smpl_layer.joint_names
        self.left_wrist_joint_idx = joint_names.index("left_wrist")
        self.right_wrist_joint_idx = joint_names.index("right_wrist")
        hand_joint_indices = self._collect_joint_indices(
            joint_names,
            prefixes=("left_", "right_"),
            keywords=("wrist", "thumb", "index", "middle", "ring", "pinky"),
        )
        self.register_buffer(
            "part_refine_hand_joint_indices",
            torch.as_tensor(hand_joint_indices, dtype=torch.long),
        )
        self.hand_refine_head = None
        self.hand_refine_gate_head = None
        if self._part_refine_active():
            refine_in_dim = self.embed_dim + self.camera_embed_dim
            if self.part_refine_hand:
                self.hand_refine_head = PartRefineMLP(
                    in_dim=refine_in_dim * 3,
                    hidden_dim=self.part_refine_hidden_dim,
                    out_dim=30 * 3,  # 15 left + 15 right hand rotvec residuals
                    dropout=self.part_refine_dropout,
                )
                if self.part_refine_hand_gate_enable:
                    self.hand_refine_gate_head = PartRefineMLP(
                        in_dim=refine_in_dim * 3,
                        hidden_dim=self.part_refine_hidden_dim,
                        out_dim=1,
                        dropout=self.part_refine_dropout,
                    )
                    with torch.no_grad():
                        self.hand_refine_gate_head.net[-1].bias.fill_(
                            self.part_refine_hand_gate_init_bias
                        )

        self.x_attention_head = HPH(
            num_body_joints=self.nrot - 1,  
            context_dim=self.embed_dim + self.camera_embed_dim,
            dim=1024,
            depth=self.xat_depth,
            heads=self.xat_num_heads,
            mlp_dim=1024,
            dim_head=32,
            dropout=0.0,
            emb_dropout=0.0,
            at_token_res=self.img_size // self.patch_size,
            num_betas=self.num_betas,
        )

    def _part_refine_active(self):
        return bool(self.part_refine_enable and self.part_refine_hand)

    @staticmethod
    def _collect_joint_indices(joint_names, prefixes=("",), keywords=()):
        indices = []
        keywords = tuple(k.lower() for k in keywords)
        for idx, name in enumerate(joint_names):
            lname = str(name).lower()
            if len(prefixes) > 0 and not any(lname.startswith(p) for p in prefixes):
                continue
            if len(keywords) > 0 and not any(k in lname for k in keywords):
                continue
            indices.append(idx)
        return sorted(set(indices))


    def _refine_parts(
        self,
        z_all,
        z_central,
        batch_idx,
        coarse_j2d,
        rotvec,
        expression,
    ):
        """Hand refinement is implemented by the HandAttentionModel subclass."""
        if self._part_refine_active() and rotvec.shape[0] > 0:
            raise NotImplementedError("Active hand refinement requires HandAttentionModel.")
        return None


    def detection(self, z, nms_kernel_size, det_thresh, N, idx=None, is_training=False):
        """Detection score on the entire low res image"""
        if self.multi_entry_detection:
            scores = _sigmoid(self.mlp_classif_multi(z))  # per token detection score.
        else:
            scores = _sigmoid(self.mlp_classif(z))  # per token detection score.
        # Restore Height and Width dimensions.
        scores = unpatch(
            scores, patch_size=1, c=scores.shape[2], img_size=int(np.sqrt(N))
        )

        if not is_training:
            if (
                nms_kernel_size > 1
            ):  # Easy nms: supress adjacent high scores with max pooling.
                scores = _nms(scores, kernel=nms_kernel_size)
            _scores = torch.permute(scores, (0, 2, 3, 1))

            # Binary decision (keep confident detections)
            idx = apply_threshold(det_thresh, _scores)
        else:
            assert idx is not None  # training time

        # Scores
        scores_detected = scores[
            idx[0], idx[3], idx[1], idx[2]
        ]  # scores of the detected humans only
        scores = torch.permute(scores, (0, 2, 3, 1))
        return scores, scores_detected, idx

    def embedd_camera(self, K, z):
        """Embed viewing directions using Fourier encoding."""
        bs = z.shape[0]
        _h, _w = list(z.shape[-2:])
        points = (
            torch.stack(
                [
                    torch.arange(0, _h, 1).reshape(-1, 1).repeat(1, _w),
                    torch.arange(0, _w, 1).reshape(1, -1).repeat(_h, 1),
                ],
                -1,
            )
            .to(z.device)
            .float()
        )  # [h,w,2]
        points = (
            points * self.patch_size + self.patch_size // 2
        )  # move to pixel space - we give the pixel center of each token
        points = points.reshape(1, -1, 2).repeat(bs, 1, 1)  # (bs, N, 2): 2D points
        distance = torch.ones(bs, points.shape[1], 1).to(
            K.device
        )  # (bs, N, 1): distance in the 3D world
        rays = inverse_perspective_projection(points, K, distance)  # (bs, N, 3)
        rays_embeddings = self.camera(pos=rays)

        # Repeat for each element of the batch
        z_K = rays_embeddings.reshape(bs, _h, _w, self.camera_embed_dim)  # [bs,h,w,D]
        return z_K

    def to_euclidean_dist(self, x, dist, _K):
        # Focal length normalization
        focal = _K[:, [0], [0]]
        dist = undo_focal_length_normalization(
            dist, focal, fovn=self.fovn, img_size=x.shape[-1]
        )
        # log space
        if self.nearness:
            dist = undo_log_depth(dist)

        # Clamping
        if self.clip_dist:
            dist = torch.clamp(dist, 1e-3, 50)  # Min 1e-3 to avoid zero distance

        return dist

    def forward(
        self,
        x,
        idx=None,
        det_thresh=0.3,
        nms_kernel_size=3,
        K=None,
        is_training=False,
        *args,
        **kwargs,
    ):
        """
        Predict whole-body meshes from an RGB image batch.

        Args:
            x: RGB images with shape [B, 3, img_size, img_size].
            idx: Supervised detection indices used during training.
            K: Camera intrinsic matrices with shape [B, 3, 3].
            is_training: Select training outputs or per-person predictions.

        Returns:
            A dictionary of training tensors or a list of per-person predictions.
        """
        persons = []
        out = {}

        # Feature extraction
        z_tokens = self.backbone(x)
        B, N, C = z_tokens.size()  # Batch size, patch count, and feature dimension.

        # Detection
        scores, scores_det, idx = self.detection(
            z_tokens,
            nms_kernel_size=nms_kernel_size,
            det_thresh=det_thresh,
            N=N,
            idx=idx,
            is_training=is_training,
        )
        if len(idx[0]) == 0 and not is_training:
            # no humans detected in the frame
            return persons

        # Map of Dense Feature
        z = unpatch(
            z_tokens, patch_size=1, c=z_tokens.shape[2], img_size=int(np.sqrt(N))
        )  # [B, C, H, W]
        z_all = z

        # Extract the 'central' features
        det_channel = idx[3].long()
        entry_type = det_channel if self.multi_entry_detection else torch.zeros_like(det_channel)
        z_central = z_all[idx[0], :, idx[1], idx[2]]  # dense vectors

        # 2D offset regression
        if self.multi_entry_detection:
            offset_channel = torch.clamp(det_channel, 0, self.num_detection_channels - 1)
            offset_all = self.mlp_offset_multi(z_central).view(
                -1, self.num_detection_channels, 2
            )
            offset = offset_all[
                torch.arange(det_channel.shape[0], device=z_central.device), offset_channel
            ]
        else:
            offset = self.mlp_offset(z_central)

        # Camera instrincs
        K_det = K[idx[0]]  # cameras for detected person
        z_K = self.embedd_camera(K, z_all)  # Embed viewing directions.
        z_central = torch.cat(
            [z_central, z_K[idx[0], idx[1], idx[2]]], 1
        )  # Add to query tokens.
        if self.multi_entry_detection:
            z_central = z_central + self.entry_type_embedding(entry_type)
        z_all = torch.cat(
            [z_all, z_K.permute(0, 3, 1, 2)], 1
        )  # for the cross-attention only

        # Distance for estimating the 3D location in 3D space
        loc = torch.stack([idx[2], idx[1]]).permute(
            1, 0
        )  # Moving from higher resolution the location of the pelvis
        loc = (loc + 0.5 + offset) * self.patch_size

        # SMPL parameter regression
        kv = z_all[
            idx[0]
        ]  # retrieving dense features associated to each central vector
        pred_smpl_params, pred_cam = self.x_attention_head(
            z_central, kv, idx_0=idx[0], idx_det=idx
        )
        hph_aux_stats = {}

        # Get outputs from the SMPL layer.
        shape = pred_smpl_params["betas"]
        rotmat = torch.cat(
            [pred_smpl_params["global_orient"], pred_smpl_params["body_pose"]], 1
        )
        expression = pred_smpl_params["expression"]
        rotvec = roma.rotmat_to_rotvec(rotmat)

        # Distance
        dist = pred_cam[:, 0][:, None]
        out["dist_postprocessed"] = (
            dist  # before applying any post-processing such as focal length normalization, inverse or log
        )
        dist = self.to_euclidean_dist(x, dist, K_det)

        # Populate output dictionnary
        out.update(
            {
                "scores": scores,
                "offset": offset,
                "dist": dist,
                "expression": expression,
                "rotmat": rotmat,
                "shape": shape,
                "rotvec": rotvec,
                "loc": loc,
                "entry_type": entry_type,
                "det_channel": det_channel,
            }
        )
        if isinstance(hph_aux_stats, dict):
            for key, value in hph_aux_stats.items():
                out[key] = value

        assert (
            rotvec.shape[0] == shape.shape[0] == loc.shape[0] == dist.shape[0]
        ), "Incoherent shapes"

        person_center_override = self._get_person_center_override(entry_type)

        # Neutral
        smpl_out = self.smpl_layer[f"neutral_{self.num_betas}"](
            rotvec,
            shape,
            loc,
            dist,
            None,
            K=K_det,
            expression=expression,
            person_center_idx_override=person_center_override,
        )
        out.update(smpl_out)

        # Wrist-centered HandAttn refinement.
        refine_output = self._refine_parts(
            z_all=z_all,
            z_central=z_central,
            batch_idx=idx[0],
            coarse_j2d=smpl_out["j2d"],
            rotvec=rotvec,
            expression=expression,
        )
        if refine_output is not None:
            out["rotvec_coarse"] = out["rotvec"]
            out["rotmat_coarse"] = out["rotmat"]
            out["expression_coarse"] = out["expression"]
            out["j2d_coarse"] = smpl_out["j2d"]

            refined_rotvec = refine_output["rotvec"]
            refined_expression = refine_output["expression"]
            refined_rotmat = roma.rotvec_to_rotmat(refined_rotvec)

            out["rotvec"] = refined_rotvec
            out["rotmat"] = refined_rotmat
            out["expression"] = refined_expression

            smpl_refined = self.smpl_layer[f"neutral_{self.num_betas}"](
                refined_rotvec,
                shape,
                loc,
                dist,
                None,
                K=K_det,
                expression=refined_expression,
                person_center_idx_override=person_center_override,
            )
            out.update(smpl_refined)
            out["part_refine_applied"] = torch.ones(
                refined_rotvec.shape[0], dtype=refined_rotvec.dtype, device=refined_rotvec.device
            )
            if self.part_refine_hand:
                hand_joint_idx = self.part_refine_hand_joint_indices
                hand_joint_idx = hand_joint_idx[hand_joint_idx < out["j2d"].shape[1]]
                out["part_refine_hand_joint_idx"] = hand_joint_idx
                if hand_joint_idx.numel() > 0:
                    out["part_refine_hand_j2d"] = out["j2d"][
                        :, hand_joint_idx
                    ]
            if "part_refine_hand_delta" in refine_output:
                out["part_refine_hand_delta"] = refine_output["part_refine_hand_delta"]
            if "part_refine_hand_gate_logit" in refine_output:
                out["part_refine_hand_gate_logit"] = refine_output["part_refine_hand_gate_logit"]
            if "part_refine_hand_gate" in refine_output:
                out["part_refine_hand_gate"] = refine_output["part_refine_hand_gate"]
            if "part_refine_hand_gate_mean" in refine_output:
                out["part_refine_hand_gate_mean"] = refine_output["part_refine_hand_gate_mean"]
        else:
            out["part_refine_applied"] = torch.zeros(
                rotvec.shape[0], dtype=rotvec.dtype, device=rotvec.device
            )

        # Return
        if is_training:
            return out
        else:
            keep_indices = self._get_inference_keep_indices(
                batch_idx=idx[0],
                scores_det=scores_det,
                entry_type=entry_type,
                j2d=out["j2d"],
            )
            # Populate a dictionnary for each person
            for i in keep_indices:
                person = {
                    "batch_idx": idx[0][i],
                    # Detection
                    "scores": scores_det[i],  # detection scores
                    "loc": out["loc"][i],  # 2d pixel location of the primary keypoints
                    "entry_type": entry_type[i],
                    "det_channel": det_channel[i],
                    # SMPL-X params
                    "transl": out["transl"][
                        i
                    ],  # Camera-space translation of the selected person center.
                    "transl_pelvis": out["transl_pelvis"][i],  # of the pelvis joint
                    "rotvec": out["rotvec"][i],
                    "expression": out["expression"][i],
                    "shape": out["shape"][i],
                    # SMPL-X meshs
                    "v3d": out["v3d"][i],
                    "j3d": out["j3d"][i],
                    "j2d": out["j2d"][i],
                }
                if refine_output is not None:
                    person["rotvec_coarse"] = out["rotvec_coarse"][i]
                    person["v3d_coarse"] = smpl_out["v3d"][i]
                    person["j3d_coarse"] = smpl_out["j3d"][i]
                    person["j2d_coarse"] = smpl_out["j2d"][i]
                    if "part_refine_hand_gate" in out:
                        person["part_refine_hand_gate"] = out[
                            "part_refine_hand_gate"
                        ][i]
                    if "part_refine_hand_gate_logit" in out:
                        person["part_refine_hand_gate_logit"] = out[
                            "part_refine_hand_gate_logit"
                        ][i]
                    if "part_refine_hand_delta" in out:
                        person["part_refine_hand_delta"] = out[
                            "part_refine_hand_delta"
                        ][i]
                persons.append(person)

            return persons

    def _get_person_center_override(self, entry_type):
        if not self.multi_entry_detection or entry_type.numel() == 0:
            return None
        return self.entry_person_center_indices.to(entry_type.device)[entry_type]

    def _get_inference_keep_indices(self, batch_idx, scores_det, entry_type, j2d):
        if not self.multi_entry_detection or batch_idx.numel() == 0:
            return list(range(batch_idx.shape[0]))

        keep_indices = []
        dist_thresh = float(2 * self.patch_size)
        unique_batches = torch.unique(batch_idx, sorted=True)
        for batch_value in unique_batches.tolist():
            batch_indices = torch.where(batch_idx == int(batch_value))[0].tolist()
            batch_indices.sort(
                key=lambda i: (-float(scores_det[i].detach().item()), int(entry_type[i].detach().item()))
            )
            selected = []
            for det_idx in batch_indices:
                pelvis_xy = j2d[det_idx, 0, :2]
                is_duplicate = False
                for kept_idx in selected:
                    same_entry_type = int(entry_type[kept_idx].item()) == int(
                        entry_type[det_idx].item()
                    )
                    if same_entry_type:
                        continue
                    kept_pelvis_xy = j2d[kept_idx, 0, :2]
                    if torch.norm(pelvis_xy - kept_pelvis_xy, p=2).item() < dist_thresh:
                        is_duplicate = True
                        break
                if not is_duplicate:
                    selected.append(det_idx)
            keep_indices.extend(selected)

        keep_indices.sort()
        return keep_indices


class HPH(nn.Module):
    """Cross-attention based SMPL Transformer decoder

    Code modified from:
    https://github.com/shubham-goel/4D-Humans/blob/a0def798c7eac811a63c8220fcc22d983b39785e/hmr2/models/heads/smpl_head.py#L17
    https://github.com/shubham-goel/4D-Humans/blob/a0def798c7eac811a63c8220fcc22d983b39785e/hmr2/models/components/pose_transformer.py#L301
    """

    def __init__(
        self,
        num_body_joints=52,
        context_dim=1280,
        dim=1024,
        depth=2,
        heads=8,
        mlp_dim=1024,
        dim_head=64,
        dropout=0.0,
        emb_dropout=0.0,
        at_token_res=32,
        num_betas=10,
    ):
        super().__init__()

        self.joint_rep_type, self.joint_rep_dim = "6d", 6
        self.num_body_joints = num_body_joints
        self.nrot = self.num_body_joints + 1

        npose = self.joint_rep_dim * (self.num_body_joints + 1)
        self.npose = npose

        self.depth = (depth,)
        self.heads = (heads,)
        self.res = at_token_res
        self.input_is_mean_shape = True
        _context_dim = context_dim  # for the central features
        self.num_betas = num_betas
        assert num_betas in [10, 11]

        # Transformer Decoder setup.
        # Based on https://github.com/shubham-goel/4D-Humans/blob/8830bb330558eea2395b7f57088ef0aae7f8fa22/hmr2/configs_hydra/experiment/hmr_vit_transformer.yaml#L35
        transformer_args = dict(
            num_tokens=1,
            token_dim=(
                (npose + self.num_betas + 3 + _context_dim)
                if self.input_is_mean_shape
                else 1
            ),
            dim=dim,
            depth=depth,
            heads=heads,
            mlp_dim=mlp_dim,
            dim_head=dim_head,
            dropout=dropout,
            emb_dropout=emb_dropout,
            context_dim=context_dim,
        )
        self.transformer = TransformerDecoder(**transformer_args)

        dim = transformer_args["dim"]

        # Final decoders to regress targets
        self.decpose, self.decshape, self.deccam, self.decexpression = [
            nn.Linear(dim, od) for od in [npose, num_betas, 3, 10]
        ]

        # Register bufffers for the smpl layer.
        self.set_smpl_init()

        # Init learned embeddings for the cross attention queries
        self.init_learned_queries(context_dim)

    def init_learned_queries(self, context_dim, std=0.2):
        """Init learned embeddings for queries"""
        self.cross_queries_x = nn.Parameter(torch.zeros(self.res, context_dim))
        torch.nn.init.normal_(self.cross_queries_x, std=std)

        self.cross_queries_y = nn.Parameter(torch.zeros(self.res, context_dim))
        torch.nn.init.normal_(self.cross_queries_y, std=std)

        self.cross_values_x = nn.Parameter(torch.zeros(self.res, context_dim))
        torch.nn.init.normal_(self.cross_values_x, std=std)

        self.cross_values_y = nn.Parameter(
            nn.Parameter(torch.zeros(self.res, context_dim))
        )
        torch.nn.init.normal_(self.cross_values_y, std=std)

    def set_smpl_init(self):
        """Fetch saved SMPL parameters and register buffers."""
        mean_params = np.load(MEAN_PARAMS)
        if self.nrot == 53:
            init_body_pose = (
                torch.eye(3)
                .reshape(1, 3, 3)
                .repeat(self.nrot, 1, 1)[:, :, :2]
                .flatten(1)
                .reshape(1, -1)
            )
            init_body_pose[:, : 24 * 6] = torch.from_numpy(
                mean_params["pose"][:]
            ).float()  # global_orient+body_pose from SMPL
        else:
            init_body_pose = torch.from_numpy(
                mean_params["pose"].astype(np.float32)
            ).unsqueeze(0)

        init_betas = torch.from_numpy(mean_params["shape"].astype("float32")).unsqueeze(
            0
        )
        init_cam = torch.from_numpy(mean_params["cam"].astype(np.float32)).unsqueeze(0)
        init_betas_kid = torch.cat(
            [init_betas, torch.zeros_like(init_betas[:, [0]])], 1
        )
        init_expression = 0.0 * torch.from_numpy(
            mean_params["shape"].astype("float32")
        ).unsqueeze(0)

        if self.num_betas == 11:
            init_betas = torch.cat([init_betas, torch.zeros_like(init_betas[:, :1])], 1)

        self.register_buffer("init_body_pose", init_body_pose)
        self.register_buffer("init_betas", init_betas)
        self.register_buffer("init_betas_kid", init_betas_kid)
        self.register_buffer("init_cam", init_cam)
        self.register_buffer("init_expression", init_expression)

    def cross_attn_inputs(self, x, x_central, idx_0, idx_det):
        """Reshape and pad x_central to have the right shape for Cross-attention processing.
        Inject learned embeddings to query and key inputs at the location of detected people.
        """

        h, w = x.shape[2], x.shape[3]
        x = einops.rearrange(x, "b c h w -> b (h w) c")

        assert idx_0 is not None, "Learned cross queries only work with multicross"

        if idx_0.shape[0] > 0:
            # reconstruct the batch/nb_people dimensions: pad for images with fewer people than max.
            counts, idx_det_0 = rebatch(idx_0, idx_det)
            old_shape = x_central.shape

            # Verify the batch and person dimensions.
            assert idx_det is not None, "idx_det needed for learned_attention"

            # xx is the tensor with all features
            xx = einops.rearrange(x, "b (h w) c -> b c h w", h=h, w=w)
            # Get learned embeddings for queries, at positions with detected people.
            queries_xy = (
                self.cross_queries_x[idx_det[1]] + self.cross_queries_y[idx_det[2]]
            )
            # Add the embedding to the central features.
            x_central = x_central + queries_xy
            assert x_central.shape == old_shape, "Problem with shape"

            # Make it a tensor of dim. [batch, max_ppl_along_batch, ...]
            x_central, mask = pad_to_max(x_central, counts)


            xx = xx[torch.cumsum(counts, dim=0) - 1]

            # Inject leared embeddings for key/values at detected locations.
            values_xy = (
                self.cross_values_x[idx_det[1]] + self.cross_values_y[idx_det[2]]
            )
            xx[idx_det_0, :, idx_det[1], idx_det[2]] += values_xy

            x = einops.rearrange(xx, "b c h w -> b (h w) c")
            num_ppl = x_central.shape[1]
        else:
            mask = None
            num_ppl = 1
            counts = None
        return x, x_central, mask, num_ppl, counts

    def forward(self, x_central, x, idx_0=None, idx_det=None, **kwargs):
        """Forward the Human Perception Head."""
        batch_size = x.shape[0]

        # Reshape inputs for cross attention and inject learned embeddings for queries and values.
        x, x_central, mask, num_ppl, counts = self.cross_attn_inputs(
            x, x_central, idx_0, idx_det
        )

        # Add init (mean smpl params) to the query for each quantity being regressed.
        bs = x_central.shape[0] if idx_0.shape[0] else batch_size
        expand = lambda x: x.expand(bs, num_ppl, -1)
        pred_body_pose, pred_betas, pred_cam, pred_expression = [
            expand(x)
            for x in [
                self.init_body_pose,
                self.init_betas,
                self.init_cam,
                self.init_expression,
            ]
        ]
        token = torch.cat([x_central, pred_body_pose, pred_betas, pred_cam], dim=-1)
        if len(token.shape) == 2:
            token = token[:, None, :]

        # Process query and inputs with the cross-attention module.
        token_out = self.transformer(token, context=x, mask=mask)

        # Reshape outputs from [batch_size, nmax_ppl, ...] to [total_ppl, ...]
        if mask is not None:
            # Stack along batch axis.
            token_out_list = [token_out[i, :c, ...] for i, c in enumerate(counts)]
            token_out = torch.concat(token_out_list, dim=0)
        else:
            token_out = token_out.squeeze(1)  # (B, C)

        # Decoded output token and add to init for each quantity to regress.
        reshape = (
            (lambda x: x)
            if idx_0.shape[0] == 0
            else (lambda x: x[0, 0, ...][None, ...])
        )
        decoders = [self.decpose, self.decshape, self.deccam, self.decexpression]
        inits = [pred_body_pose, pred_betas, pred_cam, pred_expression]
        pred_body_pose, pred_betas, pred_cam, pred_expression = [
            d(token_out) + reshape(i) for d, i in zip(decoders, inits)
        ]

        # Convert self.joint_rep_type -> rotmat
        joint_conversion_fn = rot6d_to_rotmat

        # conversion
        pred_body_pose = joint_conversion_fn(pred_body_pose).view(
            batch_size, self.num_body_joints + 1, 3, 3
        )

        # Build the output dict
        pred_smpl_params = {
            "global_orient": pred_body_pose[:, [0]],
            "body_pose": pred_body_pose[:, 1:],
            "betas": pred_betas,

            "expression": pred_expression,
        }
        return pred_smpl_params, pred_cam  


def regression_mlp(layers_sizes):
    """
    Return a fully connected network.
    """
    assert len(layers_sizes) >= 2
    in_features = layers_sizes[0]
    layers = []
    for i in range(1, len(layers_sizes) - 1):
        out_features = layers_sizes[i]
        layers.append(torch.nn.Linear(in_features, out_features))
        layers.append(torch.nn.ReLU())
        in_features = out_features
    layers.append(torch.nn.Linear(in_features, layers_sizes[-1]))
    return torch.nn.Sequential(*layers)


def apply_threshold(det_thresh, _scores):
    """Return detection indices meeting the threshold; use the first value for a list threshold."""
    if isinstance(det_thresh, list):
        det_thresh = det_thresh[0]
    idx = torch.where(_scores >= det_thresh)
    return idx


def _nms(heat, kernel=3):
    """easy non maximal supression (as in CenterNet)"""

    if kernel not in [2, 4]:
        pad = (kernel - 1) // 2
    else:
        if kernel == 2:
            pad = 1
        else:
            pad = 2

    hmax = nn.functional.max_pool2d(heat, (kernel, kernel), stride=1, padding=pad)

    if hmax.shape[2] > heat.shape[2]:
        hmax = hmax[:, :, : heat.shape[2], : heat.shape[3]]

    keep = (hmax == heat).float()

    return heat * keep


def _sigmoid(x):
    y = torch.clamp(x.sigmoid_(), min=1e-4, max=1 - 1e-4)
    return y


