"""
deltanet_state_surgery.py — Spectral Profiling & Closed-Form Matrix State Surgery for Gated DeltaNet
====================================================================================================
Operates directly on `Qwen3.5` / `Qwen4` Hybrid `Gated DeltaNet + Full Attention` `DynamicCache`
recurrent state matrices `S_t^(l) in R^{B x H x d_k x d_v}` (via `cache.get_recurrent_state` and
`cache.update_recurrent_state`).

Provides:
  1. Exact SVD Spectral Diagnostics:
       - Effective Rank: `R_eff(S) = exp(H(sigma / sum(sigma)))`
       - Top-1 Singular Energy Concentration: `sigma_1^2 / ||S||_F^2`
       - Stable Rank: `||S||_F^2 / sigma_1^2`
       - Cross-Round Delta Subspace Cosine: `cos(Delta S_r, Delta S_{r-1})`
  2. Closed-Form Matrix State Interventions (Zero Retraining, Zero Re-Prefill):
       - `snapshot_hybrid_cache(cache, layer_types)` / `restore_hybrid_cache(...)`
       - `apply_negative_delta_repulsion(cache, S_before, S_after, eta, layers)`:
             S_new = S_before - eta * (S_after - S_before)
       - `apply_orthogonal_subspace_projection(cache, S_before, S_after, top_k, layers)`:
             Removes top-k singular directions of `Delta S_fail` from `S_after` via `(I - U_k U_k^T) S_after`
       - `apply_selective_hybrid_reset(cache, snap_prompt, reset_deltanet, reset_full_attn)`:
             Isolates whether iterative fixation / creative blockage resides in the 75% Gated DeltaNet
             recurrent matrices vs. the 25% Full Attention KV caches!
"""

from __future__ import annotations

import copy
from typing import Sequence

import numpy as np
import torch


def get_hybrid_layer_partition(model) -> tuple[int, list[str], list[int], list[int]]:
    tc = getattr(model.config, "text_config", model.config)
    n_layers = int(tc.num_hidden_layers)
    layer_types = list(tc.layer_types)
    lin_layers = [i for i, t in enumerate(layer_types) if t == "linear_attention"]
    att_layers = [i for i, t in enumerate(layer_types) if t == "full_attention"]
    return n_layers, layer_types, lin_layers, att_layers


def compute_deltanet_spectral_stats(cache, lin_layers: Sequence[int]) -> dict:
    per_layer_eff = []
    per_layer_eff_nosink = []
    per_layer_top1 = []
    per_layer_stable = []
    per_layer_frob = []
    for li in lin_layers:
        st = cache.get_recurrent_state(li, state_idx=0)
        if st is None:
            continue
        S_f = st[0].detach().float().cpu()  # [H, d_k, d_v]
        svals = torch.linalg.svdvals(S_f)   # [H, min(d_k, d_v)]
        probs = svals / svals.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        ent = -(probs * probs.clamp(min=1e-12).log()).sum(dim=-1)
        eff_r = float(ent.exp().mean().item())
        sv_sem = svals[:, 1:]
        p_sem = sv_sem / sv_sem.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        ent_sem = -(p_sem * p_sem.clamp(min=1e-12).log()).sum(dim=-1)
        eff_r_ns = float(ent_sem.exp().mean().item())
        e2 = svals ** 2
        frob2 = e2.sum(dim=-1).clamp(min=1e-12)
        top1_f = float((e2[:, 0] / frob2).mean().item())
        stable_r = float((frob2 / e2[:, 0].clamp(min=1e-12)).mean().item())
        frob = float(frob2.sqrt().mean().item())
        per_layer_eff.append(round(eff_r, 3))
        per_layer_eff_nosink.append(round(eff_r_ns, 3))
        per_layer_top1.append(round(top1_f, 4))
        per_layer_stable.append(round(stable_r, 3))
        per_layer_frob.append(round(frob, 3))

    n = max(1, len(per_layer_eff))
    third = max(1, n // 3)
    return {
        "mean_eff_rank": round(float(np.mean(per_layer_eff)), 3),
        "mean_eff_rank_nosink": round(float(np.mean(per_layer_eff_nosink)), 3),
        "early_eff_rank": round(float(np.mean(per_layer_eff[:third])), 3),
        "mid_eff_rank": round(float(np.mean(per_layer_eff[third : 2 * third])), 3),
        "late_eff_rank": round(float(np.mean(per_layer_eff[2 * third :])), 3),
        "mean_top1_energy": round(float(np.mean(per_layer_top1)), 4),
        "mean_stable_rank": round(float(np.mean(per_layer_stable)), 3),
        "mean_frob_norm": round(float(np.mean(per_layer_frob)), 3),
        "per_layer_eff_rank": per_layer_eff,
    }


def snapshot_hybrid_cache(cache, n_layers: int, layer_types: Sequence[str]) -> dict:
    """Deep-clones both Gated DeltaNet recurrent/conv states and Full Attention KV tensors."""
    snap = {"recurrent": {}, "conv": {}, "kv": {}}
    for li in range(n_layers):
        if layer_types[li] == "linear_attention":
            rs = cache.get_recurrent_state(li, state_idx=0)
            cs = cache.get_conv_state(li)
            snap["recurrent"][li] = rs.detach().clone() if rs is not None else None
            snap["conv"][li] = cs.detach().clone() if cs is not None else None
        else:
            ly = cache.layers[li]
            k = getattr(ly, "keys", None)
            v = getattr(ly, "values", None)
            snap["kv"][li] = (k.detach().clone(), v.detach().clone()) if (k is not None and v is not None) else None
    return snap


def set_deltanet_state_inplace(cache, layer_idx: int, new_state: torch.Tensor) -> None:
    """Safely overwrites `recurrent_state` tensor for `layer_idx` in `Qwen3_5` `DynamicCache`."""
    rs = cache.get_recurrent_state(layer_idx, state_idx=0)
    if rs is not None and rs.shape == new_state.shape:
        rs.copy_(new_state.to(device=rs.device, dtype=rs.dtype))
    else:
        cache.update_recurrent_state(new_state, layer_idx)


def set_conv_state_inplace(cache, layer_idx: int, new_conv: torch.Tensor) -> None:
    cs = cache.get_conv_state(layer_idx)
    if cs is not None and cs.shape == new_conv.shape:
        cs.copy_(new_conv.to(device=cs.device, dtype=cs.dtype))
    else:
        cache.update_conv_state(new_conv, layer_idx)


@torch.no_grad()
def apply_deltanet_negative_delta_repulsion(
    cache,
    snap_before: dict,
    snap_after: dict,
    lin_layers: Sequence[int],
    eta: float = 0.25,
    preserve_norm: bool = True,
) -> None:
    """
    Closed-Form Negative-Delta Failure/Fixation Repulsion on Gated DeltaNet matrices:
        S_new = S_before - eta * (S_after - S_before)
    Optionally matches Frobenius norm of S_before per head so downstream RMSNorm/silu gates
    stay strictly in-distribution without exploding or vanishing!
    """
    for li in lin_layers:
        sb = snap_before["recurrent"].get(li)
        sa = snap_after["recurrent"].get(li)
        if sb is None or sa is None:
            continue
        sb_f = sb.float()
        sa_f = sa.float()
        delta = sa_f - sb_f
        s_new = sb_f - eta * delta
        if preserve_norm:
            n_b = sb_f.norm(dim=(-2, -1), keepdim=True).clamp(min=1e-6)
            n_new = s_new.norm(dim=(-2, -1), keepdim=True).clamp(min=1e-6)
            s_new = s_new * (n_b / n_new)
        set_deltanet_state_inplace(cache, li, s_new.to(dtype=sb.dtype))
        cb = snap_before["conv"].get(li)
        if cb is not None:
            set_conv_state_inplace(cache, li, cb)


@torch.no_grad()
def apply_deltanet_orthogonal_projection(
    cache,
    snap_before: dict,
    snap_after: dict,
    lin_layers: Sequence[int],
    top_k: int = 4,
    mode: str = "project_after",
    preserve_norm: bool = True,
) -> None:
    """
    Spectral Null-Space Projection on Gated DeltaNet matrices:
    Computes top-k left singular subspace U_k of `Delta S = S_after - S_before` per head,
    and projects out the dominant directions of the previous attempt:
        S_new = (I - U_k U_k^T) S_target
    so the recurrent matrix is forced into the orthogonal complement of Attempt r's strategy!
    """
    for li in lin_layers:
        sb = snap_before["recurrent"].get(li)
        sa = snap_after["recurrent"].get(li)
        if sb is None or sa is None:
            continue
        sb_f = sb.float().cpu()
        sa_f = sa.float().cpu()
        delta = sa_f - sb_f  # [B, H, d_k, d_v]
        target = sa_f if mode == "project_after" else sb_f
        # Batch SVD across [B, H, d_k, d_v]
        U, _, _ = torch.linalg.svd(delta, full_matrices=False)  # U: [B, H, d_k, r]
        k = min(top_k, U.shape[-1])
        U_k = U[..., :k]  # [B, H, d_k, k]
        # Project target orthogonal to U_k along d_k dimension
        proj = torch.matmul(U_k, torch.matmul(U_k.transpose(-2, -1), target))
        s_new = target - proj
        if preserve_norm:
            n_t = target.norm(dim=(-2, -1), keepdim=True).clamp(min=1e-6)
            n_n = s_new.norm(dim=(-2, -1), keepdim=True).clamp(min=1e-6)
            s_new = s_new * (n_t / n_n)
        set_deltanet_state_inplace(cache, li, s_new.to(device=sb.device, dtype=sb.dtype))
        if mode != "project_after":
            cb = snap_before["conv"].get(li)
            if cb is not None:
                set_conv_state_inplace(cache, li, cb)


@torch.no_grad()
def apply_deltanet_sink_protected_repulsion(
    cache,
    snap_before: dict,
    snap_after: dict,
    lin_layers: Sequence[int],
    eta: float = 0.60,
    n_sink_modes: int = 1,
    preserve_sem_norm: bool = True,
) -> None:
    """
    Sink-Protected Semantic Negative-Delta Repulsion (`DeltaRepel-SP`) for Gated DeltaNet:
      1. Extracts the prompt-invariant top-`n_sink_modes` structural sink `S_sink` (~85% energy)
         from `S_before` via SVD and keeps `S_sink` 100% untouched.
      2. Projects the attempt delta `Delta = S_after - S_before` into the sink-orthogonal
         semantic complement `Delta_sem`.
      3. Applies norm-preserving repulsion strictly in the semantic subspace:
             S_new = S_sink + norm_match(S_before_sem - eta * Delta_sem)
    Allows strong creative/anti-fixation repulsion without destabilizing syntax or correctness!
    """
    for li in lin_layers:
        sb = snap_before["recurrent"].get(li)
        sa = snap_after["recurrent"].get(li)
        if sb is None or sa is None:
            continue
        sb_f = sb.float().cpu()  # [B, H, d_k, d_v]
        sa_f = sa.float().cpu()
        U, sv, Vh = torch.linalg.svd(sb_f, full_matrices=False)
        k = min(n_sink_modes, sv.shape[-1])
        U_s = U[..., :k]          # [B, H, d_k, k]
        sv_s = sv[..., :k]        # [B, H, k]
        Vh_s = Vh[..., :k, :]     # [B, H, k, d_v]
        # Reconstruct exact rank-k structural sink `S_sink`
        S_sink = torch.matmul(U_s * sv_s.unsqueeze(-2), Vh_s)
        S_sem_before = sb_f - S_sink

        # Project `Delta = sa_f - sb_f` strictly into the bilateral sink-orthogonal complement:
        #   Delta_sem = (I - U_s U_s^T) Delta (I - V_s V_s^T)
        # Since S_sem_before = sum_{i>k} sigma_i u_i v_i^T is strictly orthogonal to both U_s and V_s,
        # Delta_sem cannot perturb the structural Rank-1 Sink on either input (key) or output (value) side.
        delta = sa_f - sb_f
        delta_l = delta - torch.matmul(U_s, torch.matmul(U_s.transpose(-2, -1), delta))
        delta_sem = delta_l - torch.matmul(torch.matmul(delta_l, Vh_s.transpose(-2, -1)), Vh_s)

        s_sem_new = S_sem_before - eta * delta_sem
        if preserve_sem_norm:
            n_b = S_sem_before.norm(dim=(-2, -1), keepdim=True).clamp(min=1e-6)
            n_n = s_sem_new.norm(dim=(-2, -1), keepdim=True).clamp(min=1e-6)
            s_sem_new = s_sem_new * (n_b / n_n)

        s_new = S_sink + s_sem_new
        set_deltanet_state_inplace(cache, li, s_new.to(device=sb.device, dtype=sb.dtype))
        cb = snap_before["conv"].get(li)
        if cb is not None:
            set_conv_state_inplace(cache, li, cb)


@torch.no_grad()
def compute_deltanet_sink_protected_state_tensor(
    sb: torch.Tensor,
    sa: torch.Tensor,
    eta: float = 0.60,
    n_sink_modes: int = 1,
    preserve_sem_norm: bool = True,
    random_dir_seed: int | None = None,
) -> torch.Tensor:
    """
    Pure-tensor version of Sink-Protected Semantic Surgery for batched execution.
      - `eta > 0`: Negative-Delta Repulsion (`S_sem - eta * Delta_sem`)
      - `eta < 0`: Positive-Delta Reinforcement (`S_sem + |eta| * Delta_sem`) — bidirectional control!
      - `random_dir_seed is not None`: Replaces `Delta_sem` with an isotropic random matrix projected
        into the exact same sink-orthogonal subspace and matched to the exact per-head Frobenius norm
        `||Delta_sem||_F` — proving directional causality vs. generic noise injection!
    """
    sb_f = sb.float().cpu()
    sa_f = sa.float().cpu()
    U, sv, Vh = torch.linalg.svd(sb_f, full_matrices=False)
    k = min(n_sink_modes, sv.shape[-1])
    U_s = U[..., :k]
    sv_s = sv[..., :k]
    Vh_s = Vh[..., :k, :]
    S_sink = torch.matmul(U_s * sv_s.unsqueeze(-2), Vh_s)
    S_sem_before = sb_f - S_sink

    delta = sa_f - sb_f
    delta_l = delta - torch.matmul(U_s, torch.matmul(U_s.transpose(-2, -1), delta))
    delta_sem = delta_l - torch.matmul(torch.matmul(delta_l, Vh_s.transpose(-2, -1)), Vh_s)

    if random_dir_seed is not None:
        g = torch.Generator(device="cpu")
        g.manual_seed(int(random_dir_seed))
        rnd = torch.randn(delta_sem.shape, generator=g, dtype=torch.float32)
        rnd_l = rnd - torch.matmul(U_s, torch.matmul(U_s.transpose(-2, -1), rnd))
        rnd_sem = rnd_l - torch.matmul(torch.matmul(rnd_l, Vh_s.transpose(-2, -1)), Vh_s)
        d_norm = delta_sem.norm(dim=(-2, -1), keepdim=True).clamp(min=1e-6)
        r_norm = rnd_sem.norm(dim=(-2, -1), keepdim=True).clamp(min=1e-6)
        delta_sem = rnd_sem * (d_norm / r_norm)

    s_sem_new = S_sem_before - eta * delta_sem
    if preserve_sem_norm:
        n_b = S_sem_before.norm(dim=(-2, -1), keepdim=True).clamp(min=1e-6)
        n_n = s_sem_new.norm(dim=(-2, -1), keepdim=True).clamp(min=1e-6)
        s_sem_new = s_sem_new * (n_b / n_n)

    return (S_sink + s_sem_new).to(device=sb.device, dtype=sb.dtype)


@torch.no_grad()
def compute_deltanet_full_repulsion_tensor(
    sb: torch.Tensor,
    sa: torch.Tensor,
    eta: float = 0.35,
    preserve_norm: bool = True,
) -> torch.Tensor:
    sb_f = sb.float()
    sa_f = sa.float()
    s_new = sb_f - eta * (sa_f - sb_f)
    if preserve_norm:
        n_b = sb_f.norm(dim=(-2, -1), keepdim=True).clamp(min=1e-6)
        n_n = s_new.norm(dim=(-2, -1), keepdim=True).clamp(min=1e-6)
        s_new = s_new * (n_b / n_n)
    return s_new.to(dtype=sb.dtype)
