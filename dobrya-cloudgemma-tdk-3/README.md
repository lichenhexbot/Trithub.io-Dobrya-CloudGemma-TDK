# Dobrya (CloudGemma TDK-3): Weather Balloon Hybrid Telemetry Project

**Branch:** `dobrya-cloudgemma-tdk-3`  
**Ecosystem:** [Trithub.io](https://trithub.io) · [DSG Systems TDK](https://github.com/lichenhexbot/dsg_systems_tdk)  
**Test Target:** `test_room.jpg` (Soviet-era weather satellite **Meteor 2-7** fragmentation illustration)

---

## Grounded Provenance: Measured vs. Illustration

To keep engineering numbers strictly separate from concept art:

| Category | Artifacts | Status |
| :--- | :--- | :--- |
| **MEASURED (Grounded Code Output)** | `rex_4way_connectome.py`, `outputs/*_46x46.png`, `outputs/*_460x460_nn.png`, `outputs/rex_4way_measured_sheet.png`, `outputs/measured_byte_report.json` | **Real Python + PyTorch + `weights.h` execution on `test_room.jpg`** |
| **ILLUSTRATION (Concept Art / Schematics)** | High-res visual concept posters & Rev 2 hardware architecture block diagram (shared in hardware review) | **Design reference only — not pixel-accurate telemetry** |

---

## Byte Math: True Radix-3 Ternary vs. 2-bpp Binary (`46×46 = 2,116 px`)

Separating **4-level binary (2 bits/pixel)** from **3-level balanced ternary (1 trit/pixel)** clarifies why native ternary packing wins on narrowband radio links:

| Pixel Encoding | States / Pixel | Packing Density | Raw Frame Size (`46×46`) | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **True 3-Level Balanced Ternary (`{-1, 0, +1}`)** | 3 | **5 trits / byte** ($3^5 = 243 < 256$) | **424 bytes** | Matches `dsg_systems_tdk` `weights.h` 5-to-1 packer — **saves 105 bytes (19.8%) raw** vs. 2-bpp |
| **4-Level Binary (2 bpp, `{0, 1, 2, 3}`)** | 4 | 4 pixels / byte | **529 bytes** | Used for the 4-level fused composite frame |
| **27-Color Radix-3 RGB (`3 trits/px`)** | 27 | 5 trits / byte (`6,348 trits`) | **1,270 bytes** | Full 3-channel color REX (`vision_transformer_color.py`) |
| **Full 4-Channel Unfused Stack (`4 trits/px`)** | 81 | 5 trits / byte (`8,464 trits`) | **1,693 bytes** | `REX-ON` + `REX-OFF` + `MCnn` + `FCnn` sent separately |

---

## Box A — Measured 4-Way REX Results on `test_room.jpg`

All four channels (`REX-ON`, `REX-OFF`, `MCnn`, `FCnn`), the fused frame, and the pixel-exact `46×46` Demoscene Calling Card were computed directly from `test_room.jpg` and projected through the real **`weights.h` `[256, 128]`** ternary matrix (**6,554 packed bytes**, **31.27% hardware zero-skip rate**).

![Measured 4-Way REX 46x46 Nearest-Neighbor Contact Sheet](outputs/rex_4way_measured_sheet.png)

### Exact Measured Byte Counts & LoRa Packet Estimates (`220 B` usable payload / packet)

| Channel / Output | Format | Raw Bytes | RLE Bytes | `zlib` (5-to-1 / Raw) | `zlib` (RLE) | Best Lossless Wire | LoRa Pkts (`220 B`) | `46×46` PNG Bytes | Measured 12-Trit Signature (`weights.h`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **CH 1: `REX-ON` (1-ch Retinex)** | Radix-3 (`5-to-1`) | **424** | 568 | **373** | 377 | **373 B** | **2** | 814 B | `--0+0++-++-+` |
| **CH 1: `REX-ON` (27-Color RGB)** | Radix-3 RGB (`5-to-1`) | **1,270** | 2,428 | **949** | 954 | **949 B** | 5 | 1,228 B | `--0+0++-++-+` |
| **CH 2: `REX-OFF` (27-Color RGB)** | Radix-3 RGB (`5-to-1`) | **1,270** | 2,923 | 685 | **642** | **642 B** | **3** | 848 B | `0--+00+-++--` |
| **CH 3: `MCnn` (Male Connectome)** | Radix-3 (`5-to-1`) | **424** | 881 | 435 | 495 | **424 B** | **2** | 1,101 B | `--++000--+0+` |
| **CH 4: `FCnn` (Female Connectome)** | Radix-3 (`5-to-1`) | **424** | 340 | 288 | **252** | **252 B** | **2** | 640 B | `-+0+0+--0-++` |
| **Fused 3-Level Ternary Vote** | Radix-3 (`5-to-1`) | **424** | 636 | **378** | 399 | **378 B** | **2** | — | `+--0--0-0++-` |
| **Fused 4-Way (4-Level / 2-bpp)** | Binary 2-bpp | **529** | 817 | **484** | 510 | **484 B** | **3** | 1,185 B | `+--0--0-0++-` |
| **Demoscene Calling Card (`46×46`)** | Stamped RGB + HUD | — | — | — | — | — | — | 1,646 B | `+--0--0-0++` *(11-trit footer)* |

### Empirical Takeaways from Real Measurements
1. **Why `MCnn` & `FCnn` are genuinely complementary:** Across the 128-trit `weights.h` Matryoshka embedding on `test_room.jpg`, **`MCnn` vs. `FCnn` flips 71 / 128 trits** (`REX-ON` vs. `REX-OFF` flips **45 / 128 trits**).
2. **Entropy vs. packing density:** High-frequency directional edges in `MCnn` are high-entropy enough that **raw 5-to-1 balanced-ternary packing (424 B) beats both RLE (881 B) and `zlib` (435 B)**—zero compression CPU needed! Conversely, `FCnn`'s wide-field spatial pooling compresses down to **252 bytes** (`zlib(RLE)`), nearly fitting in a single LoRa frame.
3. **Hardware BSRAM fit:** Because `weights.h` is only **6,554 bytes (6.4 KB)**, the REX visual projection fits completely inside the **Tang Nano 20K (`GW2AR-18`) on-chip BSRAM (~103 KB)** without waiting on external SDRAM.

---

## Scope & Prior-Art Note (Radio Telemetry)

High-altitude balloonists already transmit images over LoRa using **SSDV** (point-to-point progressive JPEG packets) and analog **SSTV**. The specific focus of **Dobrya (CloudGemma TDK-3)** is narrower and concrete: combining **onboard balanced-ternary compound vision (`REX` + `MCnn`/`FCnn`)**, **retro BESM-6 Core 1 atmospheric telemetry**, and **self-documenting, unencrypted Broadcast Tritcode calling cards (`TRITHUB.IO`)** designed to stay transparent under FCC Part 97 / Part 15 rules.

---

## Connectome Mask Wardrobe (`connectome_masks.py` & `mask_lab.html`)

Four biologically inspired + FPGA-quantized `MCnn` / `FCnn` presets measured on `test_room.jpg` (`46×46` nearest-neighbor):

![Dobrya TDK-3 Connectome Mask Wardrobe](outputs/mask_wardrobe_measured.png)

| Preset | `MCnn` Wire (`424 B` raw) | `FCnn` Wire (`424 B` raw) | Fused 2-bpp Wire (`529 B` raw) | `MCnn` vs. `FCnn` Flips (`weights.h`) | Fused 12-Trit | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- | :--- |
| **`DROSOPHILA_CANONICAL`** | 424 B | 252 B | 483 B | **75 / 128** | `+--0--0-0++-` | Classic male dorsal-frontal acute zone + female wide-field chromatic |
| **`HORIZON_HUNTER`** | 424 B | 224 B | 484 B | **72 / 128** | `+--0-00-0+0-` | Upper-limb acuity tilt for horizon/debris lock |
| **`SOLAR_PYRAMID_SPIN`** | 424 B | **223 B** | 491 B | **65 / 128** | `+--+-00-0+0-` | Rotation-invariant ommatidial ring for spinning solar pyramid |
| **`ZERO_MULTIPLY_FPGA`** | 424 B | 312 B | 486 B | **71 / 128** | `0-00--0-0+0-` | Quantized `{-1,0,+1}` masks exported to `connectome_masks.h` (**848 B total BSRAM**, zero multipliers) |

- **Hardware Export:** `connectome_masks.h` packs both `46×46` spatial sensitivity masks at 5 trits/byte (**424 B × 2 = 848 B total**), mapping `{-1, 0, +1}` to `{0.5×, 1.0×, 1.5×}` via pure bit-shift add/sub on Tang Nano 20K / RP2350B.
- **Interactive Browser Lab:** Open `mask_lab.html` in any browser (or via GitHub Pages) to tune `MCnn`, `FCnn`, fusion weights, and Demoscene HUD fields live on Meteor 2-7 or any uploaded photo and export `46×46` PNGs or `connectome_masks.h`.

---

## Reproduce Locally

```bash
cd dobrya-cloudgemma-tdk-3
python3 rex_4way_connectome.py
python3 connectome_masks.py
```

All native `46×46` PNGs, `460×460` nearest-neighbor inspection copies, the 6-panel measured contact sheet, and `measured_byte_report.json` are written to `outputs/`.
