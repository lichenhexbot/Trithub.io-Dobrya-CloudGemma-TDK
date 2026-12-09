#!/usr/bin/env python3
# =========================================================================
# Dobrya (CloudGemma TDK-3): Tunable Connectome Mask Suite (MCnn & FCnn)
# Copyright 2026 Dobrya-Sydney-Gleeman (DSG) Systems / Trithub.io
# Licensed under the Apache License, Version 2.0
#
# Provides 4 biologically inspired + FPGA-quantized connectome mask presets,
# measures exact 5-to-1 balanced-ternary & 2-bpp byte counts on test_room.jpg,
# exports a hardware-ready `connectome_masks.h` (424 B per 46x46 mask),
# and generates a measured 4-preset comparison sheet.
# =========================================================================

import json
import math
import zlib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

from rex_4way_connectome import (
    TARGET_H,
    TARGET_W,
    draw_nn_with_grid,
    extract_retinex_channel,
    fuse_4way_2bpp,
    load_weights_h,
    matryoshka_embed_trits,
    pack_2bpp,
    pack_trits_5to1,
    project_to_radix3,
    render_trit_palette,
    rle_compress_2bpp,
    rle_compress_trits,
)

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)


@dataclass
class ConnectomeMaskConfig:
    name: str
    description: str
    # MCnn (Male Connectome) knobs
    mcnn_acute_cx: float = 0.50       # Horizontal acute-zone center (0..1)
    mcnn_acute_cy: float = 0.38       # Vertical dorsal-frontal acute-zone center (0..1)
    mcnn_acute_spread: float = 0.40   # Spatial Gaussian spread
    mcnn_acute_boost: float = 0.85    # Peak acute-zone gain above baseline
    mcnn_hex_amp: float = 0.15        # Hexagonal ommatidial facet modulation
    mcnn_alpha: float = 0.30          # Radix-3 deadzone threshold
    mcnn_radial_ring: bool = False    # Rotation-invariant ring mode (for spinning payload)
    # FCnn (Female Connectome) knobs
    fcnn_by_weight: float = 0.75      # Blue-Yellow atmospheric opponency weight
    fcnn_rg_weight: float = -0.55     # Red-Green metallic/cloud contrast weight
    fcnn_pool_passes: int = 1         # Wide-field 3x3 lobula spatial coherence passes
    fcnn_hex_amp: float = 0.15        # Hexagonal ommatidial facet modulation
    fcnn_alpha: float = 0.28          # Radix-3 deadzone threshold
    # Hardware FPGA quantization knob
    quantize_masks_ternary: bool = False  # If True, spatial sensitivity maps are strictly {-1,0,+1}


MASK_PRESETS: List[ConnectomeMaskConfig] = [
    ConnectomeMaskConfig(
        name="DROSOPHILA_CANONICAL",
        description="Classic male dorsal-frontal acute zone ('love spot') + female wide-field chromatic opponency.",
        mcnn_acute_cx=0.50, mcnn_acute_cy=0.38, mcnn_acute_spread=0.40, mcnn_acute_boost=0.85,
        mcnn_hex_amp=0.15, mcnn_alpha=0.30,
        fcnn_by_weight=0.75, fcnn_rg_weight=-0.55, fcnn_pool_passes=1, fcnn_alpha=0.28,
    ),
    ConnectomeMaskConfig(
        name="HORIZON_HUNTER",
        description="Upper-limb acuity tilt for razor-sharp stratospheric horizon/debris lock + deep cloud coherence.",
        mcnn_acute_cx=0.58, mcnn_acute_cy=0.30, mcnn_acute_spread=0.32, mcnn_acute_boost=1.20,
        mcnn_hex_amp=0.20, mcnn_alpha=0.24,
        fcnn_by_weight=0.95, fcnn_rg_weight=-0.35, fcnn_pool_passes=2, fcnn_alpha=0.26,
    ),
    ConnectomeMaskConfig(
        name="SOLAR_PYRAMID_SPIN",
        description="Rotation-invariant ommatidial ring mask designed for a spinning stratospheric solar pyramid.",
        mcnn_acute_cx=0.50, mcnn_acute_cy=0.50, mcnn_acute_spread=0.36, mcnn_acute_boost=0.95,
        mcnn_hex_amp=0.18, mcnn_alpha=0.28, mcnn_radial_ring=True,
        fcnn_by_weight=0.65, fcnn_rg_weight=-0.65, fcnn_pool_passes=2, fcnn_alpha=0.30,
    ),
    ConnectomeMaskConfig(
        name="ZERO_MULTIPLY_FPGA",
        description="Multiplier-free Tang Nano 20K mode: spatial sensitivity masks quantized to pure {-1,0,+1} (424 B each).",
        mcnn_acute_cx=0.50, mcnn_acute_cy=0.38, mcnn_acute_spread=0.42, mcnn_acute_boost=0.90,
        mcnn_hex_amp=0.15, mcnn_alpha=0.28,
        fcnn_by_weight=0.75, fcnn_rg_weight=-0.55, fcnn_pool_passes=1, fcnn_alpha=0.28,
        quantize_masks_ternary=True,
    ),
]


def hex_ommatidia(h: int, w: int, amp: float) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    x_shift = xx + 0.5 * (yy % 2)
    return 1.0 + amp * np.cos(2.0 * np.pi * x_shift / 3.0) * np.cos(2.0 * np.pi * yy / 2.6)


def build_spatial_masks(cfg: ConnectomeMaskConfig, h: int = TARGET_H, w: int = TARGET_W) -> Tuple[np.ndarray, np.ndarray]:
    """Builds the 46x46 spatial gain fields for MCnn and FCnn (continuous or ternary-quantized)."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    yn = (yy / h - cfg.mcnn_acute_cy) / max(cfg.mcnn_acute_spread, 0.05)
    xn = (xx / w - cfg.mcnn_acute_cx) / max(cfg.mcnn_acute_spread, 0.05)
    r2 = xn ** 2 + yn ** 2

    if cfg.mcnn_radial_ring:
        # Rotation-invariant annular acuity ring peaking around mid-radius
        r = np.sqrt(r2)
        m_field = 0.55 + cfg.mcnn_acute_boost * np.exp(-0.5 * ((r - 0.75) / 0.45) ** 2)
    else:
        m_field = 0.65 + cfg.mcnn_acute_boost * np.exp(-0.5 * r2)
    m_gain = m_field * hex_ommatidia(h, w, cfg.mcnn_hex_amp)

    rn = np.sqrt(((yy / h - 0.5) / 0.65) ** 2 + ((xx / w - 0.5) / 0.65) ** 2)
    f_field = 1.10 - 0.25 * np.clip(rn, 0.0, 1.0)
    f_gain = f_field * hex_ommatidia(h, w, cfg.fcnn_hex_amp)

    if cfg.quantize_masks_ternary:
        # Quantize spatial gain masks into pure {-1, 0, +1} -> shift/gate only on FPGA!
        def to_trit_gain(g: np.ndarray) -> np.ndarray:
            centered = g - g.mean()
            sd = max(float(centered.std()), 1e-6)
            t = np.zeros_like(g, dtype=np.int8)
            t[centered > 0.35 * sd] = 1
            t[centered < -0.35 * sd] = -1
            return t

        m_trit = to_trit_gain(m_gain)
        f_trit = to_trit_gain(f_gain)
        # In hardware, gain = 1 + 0.5 * trit  (exact bit-shift add/sub: {0.5, 1.0, 1.5}!)
        return (1.0 + 0.5 * m_trit.astype(np.float32)), (1.0 + 0.5 * f_trit.astype(np.float32))

    return m_gain.astype(np.float32), f_gain.astype(np.float32)


def run_mask_preset(
    rgb_np: np.ndarray,
    rex_luma_ref: torch.Tensor,
    ch1_rex_on: np.ndarray,
    ch2_rex_off: np.ndarray,
    cfg: ConnectomeMaskConfig,
    weights: torch.Tensor,
) -> Dict:
    h, w, _ = rgb_np.shape
    luma = torch.from_numpy(
        (0.299 * rgb_np[:, :, 0] + 0.587 * rgb_np[:, :, 1] + 0.114 * rgb_np[:, :, 2]).astype(np.float32)
    )
    m_gain, f_gain = build_spatial_masks(cfg, h, w)

    # MCnn: directional Sobel edge vector modulated by acute zone + hex facets
    kx = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]]).view(1, 1, 3, 3)
    ky = torch.tensor([[-1., -2., -1.], [0., 0., 0.], [1., 2., 1.]]).view(1, 1, 3, 3)
    lp = F.pad(luma.unsqueeze(0).unsqueeze(0), (1, 1, 1, 1), mode="reflect")
    gx = F.conv2d(lp, kx).squeeze()
    gy = F.conv2d(lp, ky).squeeze()
    edge_mag = torch.sqrt(gx ** 2 + gy ** 2 + 1e-6)
    signed_edge = (edge_mag - edge_mag.mean()) * torch.sign(rex_luma_ref + 1e-6)
    mcnn_trits = project_to_radix3(signed_edge * torch.from_numpy(m_gain), threshold_alpha=cfg.mcnn_alpha)

    # FCnn: chromatic opponent response + wide-field lobula pooling
    r = rgb_np[:, :, 0].astype(np.float32) / 255.0
    g = rgb_np[:, :, 1].astype(np.float32) / 255.0
    b = rgb_np[:, :, 2].astype(np.float32) / 255.0
    by_opp = b - 0.5 * (r + g)
    rg_opp = r - g
    chrom = torch.from_numpy((cfg.fcnn_by_weight * by_opp + cfg.fcnn_rg_weight * rg_opp).astype(np.float32))
    k_pool = (torch.tensor([[1., 2., 1.], [2., 4., 2.], [1., 2., 1.]]) / 16.0).view(1, 1, 3, 3)
    pooled = chrom
    for _ in range(max(1, cfg.fcnn_pool_passes)):
        pooled = F.conv2d(F.pad(pooled.unsqueeze(0).unsqueeze(0), (1, 1, 1, 1), mode="reflect"), k_pool).squeeze()
    fcnn_trits = project_to_radix3((pooled - pooled.mean()) * torch.from_numpy(f_gain), threshold_alpha=cfg.fcnn_alpha)

    # Fuse 4-way
    fused_levels, fused_img = fuse_4way_2bpp(ch1_rex_on, ch2_rex_off, mcnn_trits, fcnn_trits)
    mcnn_img = render_trit_palette(mcnn_trits, (14, 18, 42), (48, 92, 180), (255, 70, 210))
    fcnn_img = render_trit_palette(fcnn_trits, (46, 28, 72), (38, 168, 156), (250, 206, 84))

    # Measure byte counts & embeddings
    m_wire = min(len(pack_trits_5to1(mcnn_trits)), len(zlib.compress(pack_trits_5to1(mcnn_trits), 9)), len(zlib.compress(rle_compress_trits(mcnn_trits), 9)))
    f_wire = min(len(pack_trits_5to1(fcnn_trits)), len(zlib.compress(pack_trits_5to1(fcnn_trits), 9)), len(zlib.compress(rle_compress_trits(fcnn_trits), 9)))
    fus_raw = pack_2bpp(fused_levels)
    fus_wire = min(len(fus_raw), len(zlib.compress(fus_raw, 9)), len(zlib.compress(rle_compress_2bpp(fused_levels), 9)))

    emb_m, _ = matryoshka_embed_trits(mcnn_trits, weights)
    emb_f, _ = matryoshka_embed_trits(fcnn_trits, weights)
    stack = np.stack([ch1_rex_on, ch2_rex_off, mcnn_trits, fcnn_trits], axis=-1)
    emb_fused, _ = matryoshka_embed_trits(stack, weights)
    mf_diff = sum(1 for a, b in zip(emb_m, emb_f) if a != b)

    return {
        "config": asdict(cfg),
        "mcnn_trits": mcnn_trits,
        "fcnn_trits": fcnn_trits,
        "mcnn_img": mcnn_img,
        "fcnn_img": fcnn_img,
        "fused_img": fused_img,
        "metrics": {
            "mcnn_raw_5to1_bytes": 424,
            "mcnn_best_wire_bytes": m_wire,
            "fcnn_raw_5to1_bytes": 424,
            "fcnn_best_wire_bytes": f_wire,
            "fused_2bpp_raw_bytes": 529,
            "fused_2bpp_best_wire_bytes": fus_wire,
            "mcnn_vs_fcnn_flipped_of_128": mf_diff,
            "mcnn_12trit": emb_m[:12],
            "fcnn_12trit": emb_f[:12],
            "fused_12trit": emb_fused[:12],
        },
    }


def export_fpga_mask_header(out_path: Path) -> Dict[str, int]:
    """
    Exports the ZERO_MULTIPLY_FPGA 46x46 MCnn and FCnn spatial sensitivity masks
    as 5-to-1 packed balanced-ternary C arrays (424 bytes each = 848 bytes total),
    ready for RP2350B / Tang Nano 20K BSRAM.
    """
    cfg = MASK_PRESETS[3]  # ZERO_MULTIPLY_FPGA
    m_gain, f_gain = build_spatial_masks(cfg)
    # Recover exact {-1, 0, +1} trits from {0.5, 1.0, 1.5}
    m_trits = np.round((m_gain - 1.0) * 2.0).astype(np.int8)
    f_trits = np.round((f_gain - 1.0) * 2.0).astype(np.int8)
    m_packed = pack_trits_5to1(m_trits)
    f_packed = pack_trits_5to1(f_trits)

    def fmt_array(name: str, data: bytes) -> str:
        hex_vals = [f"0x{b:02X}" for b in data]
        lines = [f"static const uint8_t {name}[{len(data)}] = {{"]
        for i in range(0, len(hex_vals), 16):
            lines.append("    " + ", ".join(hex_vals[i:i + 16]) + ",")
        lines.append("};")
        return "\n".join(lines)

    header = "\n".join([
        "// =========================================================================",
        "// Dobrya (CloudGemma TDK-3): 5-to-1 Packed Ternary Connectome Spatial Masks",
        "// 46x46 = 2,116 trits per mask -> 424 packed bytes each (848 B total)",
        "// Hardware gain mapping (zero multipliers): trit -1 -> 0.5x, 0 -> 1.0x, +1 -> 1.5x",
        "// =========================================================================",
        "#pragma once",
        "#include <stdint.h>",
        "",
        f"#define REX_MASK_W {TARGET_W}",
        f"#define REX_MASK_H {TARGET_H}",
        f"#define REX_MASK_PACKED_BYTES {len(m_packed)}",
        "",
        fmt_array("MCNN_MASK_46X46_5TO1", m_packed),
        "",
        fmt_array("FCNN_MASK_46X46_5TO1", f_packed),
        "",
    ])
    out_path.write_text(header)
    return {"mcnn_mask_bytes": len(m_packed), "fcnn_mask_bytes": len(f_packed), "total_bsram_bytes": len(m_packed) + len(f_packed)}


def build_wardrobe_sheet(results: List[Dict], out_path: Path) -> None:
    scale = 5  # 230x230 per panel
    pw = TARGET_W * scale
    ph = TARGET_H * scale
    cols = 3  # MCnn, FCnn, Fused 4-Way
    rows = len(results)
    margin = 20
    left_w = 240
    header_h = 64
    row_h = ph + 34
    canvas_w = left_w + cols * (pw + margin) + margin
    canvas_h = header_h + rows * (row_h + margin) + margin

    sheet = Image.new("RGB", (canvas_w, canvas_h), (14, 19, 27))
    draw = ImageDraw.Draw(sheet)
    try:
        f_title = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 17)
        f_sub = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 11)
        f_lbl = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 13)
        f_mono = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 11)
    except Exception:
        f_title = f_sub = f_lbl = f_mono = ImageFont.load_default()

    draw.text((margin, 14), "DOBRYA TDK-3 — CONNECTOME MASK WARDROBE (MEASURED 46x46 NEAREST-NEIGHBOR)", fill=(235, 245, 255), font=f_title)
    draw.text((margin, 38), "4 Tunable MCnn / FCnn Presets on Meteor 2-7 (test_room.jpg) | Columns: MCnn | FCnn | Fused 4-Way", fill=(120, 215, 245), font=f_sub)

    col_titles = ["CH 3: MCnn (Male Mask)", "CH 4: FCnn (Female Mask)", "FUSED 4-WAY (2-bpp)"]
    for r_idx, res in enumerate(results):
        y0 = header_h + r_idx * (row_h + margin)
        cfg = res["config"]
        m = res["metrics"]
        draw.text((margin, y0 + 8), cfg["name"], fill=(255, 210, 95), font=f_lbl)
        draw.text((margin, y0 + 30), f"MCnn wire : {m['mcnn_best_wire_bytes']} B / 424 B", fill=(255, 130, 225), font=f_mono)
        draw.text((margin, y0 + 48), f"FCnn wire : {m['fcnn_best_wire_bytes']} B / 424 B", fill=(100, 220, 200), font=f_mono)
        draw.text((margin, y0 + 66), f"Fused wire: {m['fused_2bpp_best_wire_bytes']} B / 529 B", fill=(130, 215, 255), font=f_mono)
        draw.text((margin, y0 + 88), f"M vs F flip: {m['mcnn_vs_fcnn_flipped_of_128']}/128 trits", fill=(230, 240, 250), font=f_mono)
        draw.text((margin, y0 + 112), f"Fused 12-trit:", fill=(160, 180, 200), font=f_mono)
        draw.text((margin, y0 + 128), f"{m['fused_12trit']}", fill=(255, 255, 255), font=f_mono)
        if cfg["quantize_masks_ternary"]:
            draw.text((margin, y0 + 156), "[0-MULT FPGA: 848 B BSRAM]", fill=(120, 255, 150), font=f_mono)

        imgs = [res["mcnn_img"], res["fcnn_img"], res["fused_img"]]
        for c_idx, im in enumerate(imgs):
            x0 = left_w + c_idx * (pw + margin)
            sheet.paste(draw_nn_with_grid(im, scale=scale), (x0, y0))
            draw.rectangle([x0 - 1, y0 - 1, x0 + pw, y0 + ph], outline=(70, 105, 135), width=1)
            if r_idx == 0:
                draw.text((x0, y0 + ph + 6), col_titles[c_idx], fill=(195, 225, 245), font=f_mono)

    sheet.save(out_path, format="PNG", optimize=True)


def main() -> None:
    raw_img = Image.open(BASE_DIR / "test_room.jpg").convert("RGB")
    img_46 = raw_img.resize((TARGET_W, TARGET_H), Image.Resampling.LANCZOS)
    rgb_np = np.array(img_46, dtype=np.uint8)
    luma_t = torch.from_numpy((0.299 * rgb_np[:, :, 0] + 0.587 * rgb_np[:, :, 1] + 0.114 * rgb_np[:, :, 2]).astype(np.float32))

    rex_luma_ref = extract_retinex_channel(luma_t, sigma=3.0)
    ch1_rex_on = project_to_radix3(rex_luma_ref, threshold_alpha=0.25)
    ch2_rex_off = project_to_radix3((luma_t - 127.5) / 127.5, threshold_alpha=0.25)
    weights = load_weights_h(BASE_DIR / "weights.h")

    results = []
    summary = []
    for cfg in MASK_PRESETS:
        res = run_mask_preset(rgb_np, rex_luma_ref, ch1_rex_on, ch2_rex_off, cfg, weights)
        results.append(res)
        summary.append({"preset": cfg.name, "description": cfg.description, **res["metrics"]})

    header_info = export_fpga_mask_header(BASE_DIR / "connectome_masks.h")
    build_wardrobe_sheet(results, OUT_DIR / "mask_wardrobe_measured.png")

    # Export compact 46x46 RGB JSON so the interactive browser Mask Lab uses the exact same Meteor 2-7 pixels
    (OUT_DIR / "meteor_2_7_46x46_rgb.json").write_text(json.dumps({
        "w": TARGET_W,
        "h": TARGET_H,
        "rgb": rgb_np.reshape(-1).tolist(),
    }))

    report = {"fpga_header": header_info, "presets": summary}
    (OUT_DIR / "mask_wardrobe_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
