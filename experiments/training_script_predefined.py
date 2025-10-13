import os
import sys
import logging
import argparse
import time
from pathlib import Path
from datetime import datetime
import json

import numpy as np
import nibabel as nib

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.cuda.amp import autocast, GradScaler
from torch.utils.data import Dataset, DataLoader

# -----------------------------------------------------------------------------
# Project import path
# -----------------------------------------------------------------------------
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / 'src'))

# -----------------------------------------------------------------------------
# Early patches: GNN and SSL modules BEFORE importing LAMRGSSL
# -----------------------------------------------------------------------------
import types

# Patch core.graph_neural_network.ResourceAwareGNN (device-safe dynamic build)
patched_gnn = types.ModuleType('patched_gnn')
patched_gnn_code = r"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any
import logging

class ResourceAwareGNN(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()
        self.logger = logging.getLogger(__name__)
        cfg = {}
        if len(args) >= 1 and isinstance(args[0], dict):
            cfg.update(args[0])
        cfg.update(kwargs)
        self.hidden_dim = int(cfg.get('hidden_dim', 32))
        self.num_layers = int(cfg.get('num_graph_layers', cfg.get('num_layers', 2)))
        self.dropout_rate = float(cfg.get('dropout_rate', 0.1))
        self.layers = None
        self.built = False
        self.logger.info(f"ResourceAwareGNN created: hidden_dim={self.hidden_dim}")

    def get_feature_dim(self):
        return self.hidden_dim

    def _build_layers(self, input_channels: int, device: torch.device):
        seq = [
            nn.Conv3d(input_channels, self.hidden_dim, 3, padding=1),
            nn.BatchNorm3d(self.hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout3d(self.dropout_rate),
        ]
        for _ in range(max(0, self.num_layers - 1)):
            seq += [
                nn.Conv3d(self.hidden_dim, self.hidden_dim, 3, padding=1),
                nn.BatchNorm3d(self.hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout3d(self.dropout_rate),
            ]
        seq += [
            nn.AdaptiveAvgPool3d(1),
            nn.Flatten(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(self.dropout_rate),
        ]
        self.layers = nn.Sequential(*seq).to(device)
        self.built = True
        self.logger.info(f"GNN layers built: {input_channels} -> {self.hidden_dim} on {device}")

    def _normalize_input(self, x: torch.Tensor) -> torch.Tensor:
        if x.numel() == 0:
            dev = x.device
            return torch.zeros(1, 1, 4, 4, 4, device=dev, dtype=x.dtype)
        B = x.size(0) if x.dim() > 0 else 1
        if x.dim() == 0:
            x = x.view(1, 1, 1, 1, 1)
        elif x.dim() == 1:
            x = x.view(1, -1, 1, 1, 1)
        elif x.dim() == 2:
            x = x.view(B, x.size(1), 1, 1, 1)
        elif x.dim() == 3:
            x = x.mean(1).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        elif x.dim() == 4:
            x = x.unsqueeze(2)
        elif x.dim() >= 6:
            x = x.view(B, -1, 1, 1, 1)
        d, h, w = x.size(2), x.size(3), x.size(4)
        if d == 0 or h == 0 or w == 0:
            d = d or 1; h = h or 1; w = w or 1
            x = torch.zeros(B, x.size(1), d, h, w, device=x.device, dtype=x.dtype)
        return torch.nn.functional.adaptive_avg_pool3d(x, (4, 4, 4))

    def forward(self, x=None, features=None, **kwargs):
        inp = x if x is not None else features
        if inp is None:
            dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            inp = torch.zeros(1, 32, 4, 4, 4, device=dev, dtype=torch.float32)
        B = int(inp.size(0)) if inp.dim() > 0 else 1
        if B == 0:
            dev = inp.device
            return {
                'features': torch.zeros(0, self.hidden_dim, device=dev),
                'node_features': torch.zeros(0, max(1, self.hidden_dim // 2), device=dev),
                'graph_loss': torch.tensor(0.0, device=dev),
                'logits': torch.zeros(0, self.hidden_dim, device=dev)
            }
        x5 = self._normalize_input(inp)
        dev = x5.device
        if not self.built:
            self._build_layers(x5.size(1), dev)
        else:
            self.layers.to(dev)
        try:
            out = self.layers(x5)  # [B, hidden_dim]
        except Exception as e:
            self.logger.error(f"GNN forward error: {e}")
            return {
                'features': torch.zeros(B, self.hidden_dim, device=dev, dtype=x5.dtype),
                'node_features': torch.zeros(B*64, max(1, self.hidden_dim//2), device=dev, dtype=x5.dtype),
                'graph_loss': torch.tensor(0.0, device=dev, dtype=x5.dtype),
                'logits': torch.zeros(B, self.hidden_dim, device=dev, dtype=x5.dtype)
            }
        num_nodes = 64
        node_features = out.unsqueeze(1).expand(-1, num_nodes, -1).contiguous().view(B*num_nodes, self.hidden_dim)
        if self.hidden_dim > 8:
            node_features = node_features[:, : self.hidden_dim//2]
        return {
            'features': out,
            'node_features': node_features,
            'graph_loss': torch.tensor(0.0, device=dev, dtype=out.dtype),
            'logits': out
        }
"""
exec(patched_gnn_code, patched_gnn.__dict__)
sys.modules['core.graph_neural_network'] = patched_gnn
print("🔧 Patched GNN module with universal compatibility")

# Patch core.self_supervised_learning.HierarchicalSSL (safe no-op + stable embedding)
patched_ssl = types.ModuleType('patched_ssl')
patched_ssl_code = r"""
import torch
import torch.nn as nn
import logging
from typing import Dict, Any

class HierarchicalSSL(nn.Module):
    def __init__(self, config: Dict[str, Any], encoder_dim: int = 32, graph_dim: int = 32, **kwargs):
        super().__init__()
        self.logger = logging.getLogger(__name__)
        self.config = config or {}
        self.enabled = bool(self.config.get('enabled', False))
        self.out_dim = max(encoder_dim, graph_dim, 32)

    def forward(self, global_features=None, local_features=None, synthetic_features=None, features=None, training: bool = True, **kwargs):
        device, batch = None, 1
        for t in (global_features, local_features, synthetic_features, features):
            if isinstance(t, torch.Tensor):
                device = t.device
                if t.dim() > 0 and t.size(0) > 0:
                    batch = int(t.size(0))
                    break
        if device is None:
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        return {'ssl_loss': torch.tensor(0.0, device=device),
                'features': torch.zeros(batch, self.out_dim, device=device)}
"""
exec(patched_ssl_code, patched_ssl.__dict__)
sys.modules['core.self_supervised_learning'] = patched_ssl
print("🔧 Patched SSL module with safe no-op when disabled")

# -----------------------------------------------------------------------------
# Now import LAMRGSSL and configs after patching dependencies
# -----------------------------------------------------------------------------
from core.lamrgssl import LAMRGSSL
from config.model_config import get_model_config

# -----------------------------------------------------------------------------
# LAMRGSSL inline patches: loss_weights defaults + low-memory volumetric decoder + AMP-safe decode
# -----------------------------------------------------------------------------
import core.lamrgssl as lamrgssl_mod

_Orig__init__ = lamrgssl_mod.LAMRGSSL.__init__
def _Patched__init__(self, *args, **kwargs):
    _Orig__init__(self, *args, **kwargs)
    cfg = self.config if isinstance(self.config, dict) else {}
    defaults = {
        "segmentation": 1.0,
        "ssl": float(cfg.get("ssl_config", {}).get("ssl_weight", 0.0)),
        "uncertainty": 0.0,
        "regularization": 0.0,
        "amr": 0.0,
        "gnn": 0.0,
    }
    merged = {**defaults, **(cfg.get("loss_weights", {}) if isinstance(cfg.get("loss_weights", {}), dict) else {})}
    # SSL defaults (avoid KeyError)
    ssl_cfg = cfg.get("ssl_config", {})
    ssl_cfg.setdefault("enabled", False)
    ssl_cfg.setdefault("global_contrastive", {"temperature": 0.07, "projection_dim": 128, "num_negatives": 64})
    ssl_cfg.setdefault("local_contrastive",  {"patch_size": 16, "overlap": 0.5, "temperature": 0.1, "projection_dim": 64})
    ssl_cfg.setdefault("synthetic_data_config", {"quality_threshold": 0.8, "synthetic_ratio": 0.3})
    cfg["ssl_config"] = ssl_cfg
    # Uncertainty defaults
    ucfg = cfg.get("uncertainty_config", {})
    mc = ucfg.setdefault("mc_dropout", {})
    mc.setdefault("num_samples", 4)
    mc.setdefault("dropout_rate", 0.1)
    mc.setdefault("sampling_strategy", "memory_efficient")
    cfg["uncertainty_config"] = ucfg
    cfg["loss_weights"] = merged
    self.config = cfg

lamrgssl_mod.LAMRGSSL.__init__ = _Patched__init__

def _build_decoder3d_lowmem(self, in_dim: int, num_classes: int, device: torch.device):
    base = 24  # small to save VRAM
    self._dec_fc = nn.Linear(in_dim, base * 4 * 4 * 4).to(device)
    self._decoder3d = nn.Sequential(
        nn.BatchNorm3d(base), nn.ReLU(inplace=True),
        nn.Upsample(scale_factor=2, mode="nearest"),  # 4 -> 8
        nn.Conv3d(base, 24, 3, padding=1), nn.ReLU(inplace=True),
        nn.Upsample(scale_factor=2, mode="nearest"),  # 8 -> 16
        nn.Conv3d(24, 24, 3, padding=1), nn.ReLU(inplace=True),
        nn.Upsample(scale_factor=2, mode="nearest"),  # 16 -> 32
        nn.Conv3d(24, 16, 3, padding=1), nn.ReLU(inplace=True),
        nn.Upsample(scale_factor=2, mode="nearest"),  # 32 -> 64
        nn.Conv3d(16, 16, 3, padding=1), nn.ReLU(inplace=True),
        nn.Conv3d(16, num_classes, 1)  # [B, C, 64, 64, 64]
    ).to(device)
    self._dec_built = True

_Orig_forward = lamrgssl_mod.LAMRGSSL.forward
def _Patched_forward(self, x: torch.Tensor, training: bool = True):
    device = x.device
    # AMR
    amr_out = self.adaptive_multi_resolution(x)
    amr_feats = amr_out.get("features") if isinstance(amr_out, dict) else amr_out
    if amr_feats.dim() > 2:
        amr_feats = amr_feats.view(amr_feats.size(0), -1)
    # GNN
    gnn_out = self.graph_neural_network(amr_feats)
    gnn_feats = gnn_out.get("features", gnn_out)
    if gnn_feats.dim() > 2:
        gnn_feats = gnn_feats.view(gnn_feats.size(0), -1)
    # SSL safe
    ssl_feats = torch.zeros_like(amr_feats, device=device)
    ssl_loss = torch.tensor(0.0, device=device)
    try:
        if getattr(self, "hierarchical_ssl", None) is not None and self.config.get("ssl_config", {}).get("enabled", False) and training:
            try:
                ssl_out = self.hierarchical_ssl(global_features=amr_feats, local_features=gnn_feats, training=training)
            except TypeError:
                ssl_out = self.hierarchical_ssl(features=gnn_feats, training=training)
            if isinstance(ssl_out, dict):
                s = ssl_out.get("features", None)
                if isinstance(s, torch.Tensor):
                    if s.dim() > 2:
                        s = s.view(s.size(0), -1)
                    if s.size(1) != amr_feats.size(1):
                        proj = nn.Linear(s.size(1), amr_feats.size(1), bias=False).to(device)
                        with torch.no_grad():
                            proj.weight.zero_()
                        ssl_feats = proj(s)
                    else:
                        ssl_feats = s
                if isinstance(ssl_out.get("ssl_loss", None), torch.Tensor):
                    ssl_loss = ssl_out["ssl_loss"].to(device)
    except Exception:
        pass
    # Fusion
    combined = torch.cat([amr_feats, gnn_feats, ssl_feats], dim=1)
    # Low-memory decoding (disable AMP just for decoder to avoid fp16 instability)
    if not hasattr(self, "_dec_built") or not self._dec_built:
        _build_decoder3d_lowmem(self, combined.size(1), self.num_classes, device)
    with torch.cuda.amp.autocast(enabled=False):
        z = self._dec_fc(combined.float())
        z = z.view(z.size(0), 24, 4, 4, 4).float()
        logits_64 = self._decoder3d(z)  # [B, C, 64, 64, 64]
        logits = F.interpolate(logits_64, size=(128, 128, 128), mode="trilinear", align_corners=False)
    return {"segmentation": logits, "logits": logits, "ssl_loss": ssl_loss}

lamrgssl_mod.LAMRGSSL.forward = _Patched_forward

# -----------------------------------------------------------------------------
# Robust BraTS dataset
# -----------------------------------------------------------------------------
class UltraRobustBraTSDataset(Dataset):
    def __init__(self, data_dir, split="train", modalities=None, target_shape=(128,128,128)):
        self.data_dir = Path(data_dir)
        self.split = split
        self.modalities = modalities or ["t1c"]
        self.target_shape = target_shape
        self.logger = logging.getLogger(__name__)
        self.samples = []
        self._scan_directory()
        if len(self.samples) == 0:
            self.logger.warning(f"No valid samples found in {data_dir}, creating dummy entries")
            for i in range(10):
                self.samples.append({
                    "subject_id": f"dummy_{i}",
                    "modality_files": {m: None for m in self.modalities},
                    "segmentation_file": None,
                    "is_dummy": True
                })
        self.logger.info(f"Dataset: {len(self.samples)} samples")

    def _scan_directory(self):
        if not self.data_dir.exists():
            self.logger.error(f"Directory not found: {self.data_dir}")
            return
        potential_dirs = []
        for item in self.data_dir.rglob("*"):
            if item.is_dir():
                nii_files = list(item.glob("*.nii.gz")) + list(item.glob("*.nii"))
                if nii_files:
                    potential_dirs.append(item)
        self.logger.info(f"Found {len(potential_dirs)} directories with files")
        for subject_dir in potential_dirs:
            subject_id = subject_dir.name
            modality_files = {}
            valid = True
            for modality in self.modalities:
                f = self._find_modality_file(subject_dir, modality)
                if f:
                    modality_files[modality] = f
                else:
                    valid = False
                    break
            if valid:
                seg = self._find_segmentation_file(subject_dir)
                self.samples.append({
                    "subject_id": subject_id,
                    "modality_files": modality_files,
                    "segmentation_file": seg,
                    "is_dummy": False
                })

    def _find_modality_file(self, subject_dir, modality):
        patterns = [
            f"*{modality}*.nii.gz", f"*{modality.upper()}*.nii.gz",
            f"*{modality}*.nii",    f"*{modality.upper()}*.nii",
            f"{subject_dir.name}*{modality}*.nii.gz",
            f"{subject_dir.name}*{modality}*.nii",
        ]
        for p in patterns:
            files = list(subject_dir.glob(p))
            if files:
                return files[0]
        return None

    def _find_segmentation_file(self, subject_dir):
        patterns = ["*seg*.nii.gz", "*seg*.nii", "*mask*.nii.gz", "*mask*.nii"]
        for p in patterns:
            files = list(subject_dir.glob(p))
            if files:
                return files[0]
        return None

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        if index >= len(self.samples):
            return self._create_dummy(f"oor_{index}")
        info = self.samples[index]
        if info.get("is_dummy", False):
            return self._create_dummy(info["subject_id"])
        try:
            imgs = []
            for m in self.modalities:
                fp = info["modality_files"].get(m, None)
                vol = self._load_nii_safe(fp)
                vol = self._resize_safe(vol, self.target_shape)
                vol = self._normalize_safe(vol)
                imgs.append(vol)
            image = torch.from_numpy(np.stack(imgs, axis=0)).float()
            seg = self._load_nii_safe(info.get("segmentation_file", None), seg=True)
            seg = self._resize_safe(seg, self.target_shape, order=0)
            seg = np.clip(seg, 0, 1).astype(np.int64)
            target = torch.from_numpy(seg).long()
            return {"image": image, "segmentation": target, "subject_id": info["subject_id"], "valid": True}
        except Exception as e:
            self.logger.debug(f"Sample load failed {info['subject_id']}: {e}")
            return self._create_dummy(info["subject_id"])

    def _create_dummy(self, sid):
        ts = self.target_shape
        return {"image": torch.zeros(len(self.modalities), *ts),
                "segmentation": torch.zeros(*ts, dtype=torch.long),
                "subject_id": sid, "valid": False}

    def _load_nii_safe(self, path, seg=False):
        if path is None or not Path(path).exists():
            return np.zeros((64,64,64), dtype=np.float32 if not seg else np.int16)
        img = nib.load(str(path))
        data = img.get_fdata()
        while data.ndim > 3:
            data = data[..., 0]
        if data.size == 0:
            return np.zeros((64,64,64), dtype=np.float32 if not seg else np.int16)
        return data.astype(np.float32 if not seg else np.int16)

    def _resize_safe(self, vol, target_shape, order=1):
        try:
            from scipy.ndimage import zoom
            factors = [t/s for t,s in zip(target_shape, vol.shape)]
            return zoom(vol, factors, order=order)
        except Exception:
            out = np.zeros(target_shape, dtype=vol.dtype)
            slices_in = []
            for i in range(3):
                if vol.shape[i] >= target_shape[i]:
                    start = (vol.shape[i] - target_shape[i]) // 2
                    slices_in.append(slice(start, start+target_shape[i]))
                else:
                    slices_in.append(slice(None))
            cropped = vol[tuple(slices_in)]
            slices_out = []
            for i in range(3):
                if cropped.shape[i] < target_shape[i]:
                    start = (target_shape[i] - cropped.shape[i]) // 2
                    slices_out.append(slice(start, start+cropped.shape[i]))
                else:
                    slices_out.append(slice(None))
            out[tuple(slices_out)] = cropped
            return out

    def _normalize_safe(self, vol):
        vol = np.nan_to_num(vol, nan=0.0, posinf=0.0, neginf=0.0)
        mean, std = np.mean(vol), np.std(vol)
        if std > 1e-8:
            return (vol - mean) / std
        return vol - mean

# -----------------------------------------------------------------------------
# Losses and metrics (stable combined loss: focal CE + Dice with clamp)
# -----------------------------------------------------------------------------
class CombinedSegLoss(nn.Module):
    def __init__(self, num_classes=2, focal=True, gamma=2.0, fg_weight=6.0, clamp=30.0, smooth=1e-5):
        super().__init__()
        self.num_classes = num_classes
        self.focal = focal
        self.gamma = gamma
        self.clamp = clamp
        self.smooth = smooth
        w = torch.tensor([1.0, fg_weight], dtype=torch.float32)
        self.register_buffer("ce_w", w)
        self.ce = nn.CrossEntropyLoss(weight=self.ce_w)

    def dice_loss(self, logits, target):
        logits = torch.clamp(logits, -self.clamp, self.clamp)
        probs = torch.softmax(logits, dim=1)
        target_oh = torch.zeros_like(probs)
        target_oh.scatter_(1, target.unsqueeze(1), 1)
        p = probs[:, 1]
        t = target_oh[:, 1]
        inter = (p * t).sum()
        denom = p.sum() + t.sum()
        dice = (2.0 * inter + self.smooth) / (denom + self.smooth)
        return 1.0 - dice

    def focal_ce(self, logits, target):
        logits = torch.clamp(logits, -self.clamp, self.clamp)
        logp = torch.log_softmax(logits, dim=1)
        pt = torch.exp(logp.gather(1, target.unsqueeze(1)).squeeze(1))
        loss = -((1 - pt) ** self.gamma) * self.ce_w[target] * logp.gather(1, target.unsqueeze(1)).squeeze(1)
        return loss.mean()

    def forward(self, logits, target):
        dl = self.dice_loss(logits, target)
        ce = self.focal_ce(logits, target) if self.focal else self.ce(torch.clamp(logits, -self.clamp, self.clamp), target)
        return 0.5 * dl + 0.5 * ce

# -----------------------------------------------------------------------------
# Trainer
# -----------------------------------------------------------------------------
class BraTSTrainer:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self._setup_logging()
        self._setup_dirs()
        torch.manual_seed(42); np.random.seed(42)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(42)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        model_cfg_name = cfg.get("model_config_name", "lightweight")
        self.model_config = get_model_config(model_cfg_name)
        # Force MEN-RT settings
        self.model_config.input_channels = 1
        self.model_config.num_classes = 2
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.logger.info(f"Using device: {self.device}")
        self.logger.info(f"Model config: {model_cfg_name}")
        self.scaler = GradScaler(enabled=torch.cuda.is_available())
        self.best_dice = 0.0
        self.train_losses, self.val_losses, self.val_dice = [], [], []

    def _setup_logging(self):
        logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
        self.logger = logging.getLogger(__name__)

    def _setup_dirs(self):
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.exp_name = f"brats_men_rt_{ts}"
        self.out_dir = Path("results") / self.exp_name
        self.ckpt_dir = self.out_dir / "checkpoints"
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)

    def _build_model(self):
        # Build complete configs
        amr_dict = {
            "resolution_levels": self.model_config.amr_config.resolution_levels,
            "confidence_thresholds": self.model_config.amr_config.confidence_thresholds,
            "early_termination": self.model_config.amr_config.early_termination,
            "encoder_config": self.model_config.amr_config.encoder_config
        }
        gnn = self.model_config.gnn_config
        gnn_dict = {
            "hidden_dim": gnn.hidden_dim,
            "num_graph_layers": gnn.num_graph_layers,
            "dropout_rate": gnn.dropout_rate,
            "k_neighbors": gnn.k_neighbors,
            "conv_type": gnn.conv_type,
            "aggregation": gnn.aggregation
        }
        ssl_dict = {
            "enabled": False,
            "ssl_weight": 0.0,
            "global_contrastive": {"temperature": 0.07, "projection_dim": 128, "num_negatives": 64},
            "local_contrastive":  {"patch_size": 16, "overlap": 0.5, "temperature": 0.1, "projection_dim": 64},
            "synthetic_data_config": {"quality_threshold": 0.8, "synthetic_ratio": 0.3}
        }
        uncert_dict = {
            "enabled": True,
            "method": "mc_dropout",
            "mc_dropout": {"num_samples": 4, "dropout_rate": 0.1, "sampling_strategy": "memory_efficient"},
            "adaptive_allocation": {"confidence_based_scaling": True, "dynamic_batch_adjustment": True, "thermal_management": True},
            "quality_assurance": {"reliability_threshold": 0.85, "failure_detection": True, "graceful_degradation": True},
            "system_optimization": {"memory_monitoring": True, "dynamic_batch_size": True, "thermal_awareness": True, "max_memory_gb": 2.0}
        }
        model_cfg = {"amr_config": amr_dict, "gnn_config": gnn_dict, "ssl_config": ssl_dict, "uncertainty_config": uncert_dict}
        model = LAMRGSSL(input_channels=self.model_config.input_channels, num_classes=self.model_config.num_classes, config=model_cfg)
        total = sum(p.numel() for p in model.parameters()); trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        self.logger.info(f"✅ Model created successfully")
        self.logger.info(f"📊 Model parameters: {total:,} ({trainable:,} trainable)")
        return model.to(self.device)

    def _build_data(self):
        train_ds = UltraRobustBraTSDataset(self.cfg["train_data_dir"], split="train", modalities=["t1c"])
        val_ds   = UltraRobustBraTSDataset(self.cfg["val_data_dir"],   split="val",   modalities=["t1c"])
        # Conservative batch on 1650 Ti
        batch_size = 2
        self.train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True, drop_last=True)
        self.val_loader   = DataLoader(val_ds,   batch_size=1,         shuffle=False, num_workers=2, pin_memory=True, drop_last=False)
        self.logger.info(f"📊 Train: {len(train_ds)}, Val: {len(val_ds)}")

    def _build_optim(self, model):
        tcfg = self.model_config.training_config
        # Slightly reduced LR for stability escaping trivial solution
        base_lr = max(5e-5, tcfg.learning_rate * 0.5)
        self.optimizer = optim.AdamW(model.parameters(), lr=base_lr, weight_decay=tcfg.weight_decay)
        self.scheduler = CosineAnnealingLR(self.optimizer, T_max=tcfg.max_epochs, eta_min=1e-7)
        self.criterion = CombinedSegLoss(num_classes=2, focal=True, gamma=2.0, fg_weight=6.0, clamp=30.0).to(self.device)

    @torch.no_grad()
    def _dice_from_logits(self, logits, target, cls=1):
        pred = torch.argmax(logits, dim=1)
        inter = ((pred == cls) & (target == cls)).sum().item()
        denom = (pred == cls).sum().item() + (target == cls).sum().item()
        return (2*inter / max(1, denom)) if denom > 0 else 0.0

    def _save_ckpt(self, model, epoch, is_best=False):
        ck = {
            "epoch": epoch,
            "model": model.state_dict(),
            "opt": self.optimizer.state_dict(),
            "sch": self.scheduler.state_dict(),
            "best_dice": self.best_dice,
            "train_losses": self.train_losses,
            "val_losses": self.val_losses,
            "val_dice": self.val_dice,
            "config": self.cfg,
        }
        torch.save(ck, self.ckpt_dir / f"epoch_{epoch}.pth")
        if is_best:
            torch.save(ck, self.ckpt_dir / "best.pth")

    def train(self):
        model = self._build_model()
        self._build_data()
        self._build_optim(model)
        max_epochs = self.model_config.training_config.max_epochs
        self.logger.info(f"📈 Training for {max_epochs} epochs")

        for epoch in range(1, max_epochs+1):
            # ---------------- Train ----------------
            model.train()
            tr_loss, tr_batches = 0.0, 0
            for bi, batch in enumerate(self.train_loader):
                try:
                    valid_mask = batch.get("valid", torch.ones(batch["image"].size(0), dtype=torch.bool))
                    if not valid_mask.any():
                        continue
                    images = batch["image"][valid_mask].to(self.device, dtype=torch.float32)
                    targets= batch["segmentation"][valid_mask].to(self.device, dtype=torch.long)
                    if images.size(0) == 0:
                        continue
                    if bi == 0:
                        self.logger.info(f"✅ Batch shapes - Images: {images.shape}, Targets: {targets.shape}")
                    self.optimizer.zero_grad(set_to_none=True)
                    with autocast(enabled=torch.cuda.is_available(), dtype=torch.float16):
                        outputs = model(images)
                        logits = outputs["segmentation"] if isinstance(outputs, dict) else outputs
                    # NaN/Inf guard
                    logits = torch.nan_to_num(logits, nan=0.0, posinf=30.0, neginf=-30.0)
                    loss = self.criterion(logits, targets)
                    if not torch.isfinite(loss):
                        self.logger.warning("Non-finite loss encountered; skipping batch and reducing LR")
                        for g in self.optimizer.param_groups:
                            g["lr"] = max(g["lr"] * 0.5, 1e-6)
                        torch.cuda.empty_cache()
                        continue
                    self.scaler.scale(loss).backward()
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    tr_loss += loss.item(); tr_batches += 1
                except RuntimeError as e:
                    if "out of memory" in str(e).lower():
                        torch.cuda.empty_cache()
                        self.logger.warning(f"Training batch {bi} skipped (OOM)")
                        continue
                    else:
                        self.logger.warning(f"Training batch {bi} failed: {e}")
                        continue
            avg_tr = tr_loss / max(1, tr_batches)
            self.train_losses.append(avg_tr)

            # ---------------- Val ----------------
            model.eval()
            va_loss, va_batches, dices = 0.0, 0, []
            with torch.no_grad():
                for vb, batch in enumerate(self.val_loader):
                    try:
                        valid_mask = batch.get("valid", torch.ones(batch["image"].size(0), dtype=torch.bool))
                        if not valid_mask.any():
                            continue
                        images = batch["image"][valid_mask].to(self.device, dtype=torch.float32)
                        targets= batch["segmentation"][valid_mask].to(self.device, dtype=torch.long)
                        if images.size(0) == 0:
                            continue
                        with autocast(enabled=torch.cuda.is_available(), dtype=torch.float16):
                            outputs = model(images)
                            logits = outputs["segmentation"] if isinstance(outputs, dict) else outputs
                        logits = torch.nan_to_num(logits, nan=0.0, posinf=30.0, neginf=-30.0)
                        loss = self.criterion(logits, targets)
                        va_loss += loss.item(); va_batches += 1
                        dices.append(self._dice_from_logits(logits, targets, cls=1))
                    except RuntimeError as e:
                        if "out of memory" in str(e).lower():
                            torch.cuda.empty_cache()
                            self.logger.warning(f"Val batch {vb} skipped (OOM)")
                            continue
                        else:
                            self.logger.warning(f"Val batch {vb} failed: {e}")
                            continue
            avg_va = va_loss / max(1, va_batches)
            avg_dice = float(np.mean(dices)) if len(dices) > 0 else 0.0
            self.val_losses.append(avg_va); self.val_dice.append(avg_dice)

            self.scheduler.step()
            is_best = avg_dice > self.best_dice
            if is_best:
                self.best_dice = avg_dice
            if (epoch % 5 == 0) or is_best:
                self._save_ckpt(model, epoch, is_best)
            self.logger.info(f"⏱️  Epoch {epoch}/{max_epochs} - Train: {avg_tr:.4f}, Val: {avg_va:.4f}, Dice: {avg_dice:.4f}")

        self._save_ckpt(model, max_epochs, is_best=(self.val_dice[-1] >= self.best_dice))
        self.logger.info(f"🎉 Training complete! Best Dice: {self.best_dice:.4f}")

# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser("L-AMRG-SSL BraTS 2024 MEN-RT Trainer (Patched)")
    p.add_argument("--train_data_dir", type=str,
                   default="/media/rage/New Volume/AutumnThesis/dataset/BraTS-MEN-RT/BraTS2024-MEN-RT-TrainingData/BraTS-MEN-RT-Train-v2")
    p.add_argument("--val_data_dir", type=str,
                   default="/media/rage/New Volume/AutumnThesis/dataset/BraTS-MEN-RT/BraTS2024-MEN-RT-ValidationData/BraTS-MEN-RT-Val-v1")
    p.add_argument("--model_config", type=str, default="lightweight",
                   choices=["lightweight", "default", "brats", "high_performance"])
    return p.parse_args()

def main():
    args = parse_args()
    if torch.cuda.is_available():
        torch.cuda.set_device(0)
        print(f"🔥 Using GPU: {torch.cuda.get_device_name()}")
    else:
        print("💻 Using CPU")
    cfg = {
        "train_data_dir": args.train_data_dir,
        "val_data_dir": args.val_data_dir,
        "model_config_name": args.model_config,
    }
    trainer = BraTSTrainer(cfg)
    trainer.train()

if __name__ == "__main__":
    main()
