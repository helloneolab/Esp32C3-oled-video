import cv2
import os
import subprocess
import numpy as np
from PIL import Image, ImageDraw

VIDEO_PATH = r"C:/Users/Samitto/.gemini/antigravity/brain/8079609d-0ad3-489a-a034-a38a31cdd039/.user_uploaded/media_1795704246761_e1b1e163.mp4"
PROJ_DIR = r"C:/Users/Samitto/.gemini/antigravity/scratch/esp32c3_oled_video"
ARTIFACT_DIR = r"C:/Users/Samitto/.gemini/antigravity/brain/8079609d-0ad3-489a-a034-a38a31cdd039"

# Exact 25-shot timeline (1012 frames @ 24.000 FPS = 42.167s)
# (start_frame, end_frame, cx_start, cy_start, cw_start, cx_end, cy_end, cw_end, label)
SHOTS = [
    (0,   47,  315, 885, 560, 315, 885, 560, "S01: Dolls & Lead Dancer"),
    (48,  94,  260, 560, 520, 260, 560, 520, "S02: ECU Half-Face & Arch"),
    (95,  136, 360, 745, 580, 360, 745, 580, "S03: Interior Ensemble"),
    (137, 177, 360, 690, 620, 360, 690, 620, "S04: Colonnade & Diyas"),
    (178, 218, 360, 740, 580, 360, 740, 580, "S05: Kneeling Mudras"),
    (219, 254, 390, 735, 520, 390, 735, 520, "S06: Over-Shoulder CU"),
    (255, 278, 360, 730, 560, 360, 730, 560, "S07: Alcove Diya Solo"),
    (279, 322, 360, 680, 560, 395, 670, 560, "S08: Terrace Solo 1"),
    (323, 370, 360, 965, 440, 360, 965, 440, "S09: Arch Solo Pink 1"),
    (371, 418, 275, 680, 560, 330, 670, 560, "S10: Terrace Solo 2"),
    (419, 451, 365, 820, 520, 340, 820, 520, "S11: Arch Solo Pink 2"),
    (452, 485, 355, 510, 680, 355, 510, 680, "S12: Terrace Solo 3"),
    (486, 538, 360, 735, 660, 360, 735, 660, "S13: Sea Ensemble"),
    (539, 611, 370, 690, 600, 370, 680, 580, "S14: Advancing Diyas"),
    (612, 670, 360, 720, 580, 360, 720, 580, "S15: Pillar Formation"),
    (671, 692, 360, 790, 700, 360, 790, 700, "S16: Chiaroscuro 1"),
    (693, 704, 360, 790, 700, 360, 790, 700, "S17: Chiaroscuro 2"),
    (705, 717, 360, 755, 720, 360, 755, 720, "S18: Chiaroscuro 3"),
    (718, 734, 360, 790, 700, 360, 790, 700, "S19: Chiaroscuro 4"),
    (735, 771, 360, 815, 640, 360, 815, 640, "S20: Sea Profile Line"),
    (772, 824, 355, 435, 640, 355, 435, 640, "S21: Interior Dance"),
    (825, 850, 385, 420, 680, 385, 420, 680, "S22: Circle Matriarch"),
    (851, 887, 360, 615, 580, 360, 615, 580, "S23: Purple Anarkali"),
    (888, 948, 370, 810, 600, 415, 870, 600, "S24: Push-In Lead Diya"),
    (949, 1011, 315, 885, 560, 315, 885, 560, "S25: Closing Dolls")
]

BAYER4 = (np.array([
    [ 0,  8,  2, 10],
    [12,  4, 14,  6],
    [ 3, 11,  1,  9],
    [15,  7, 13,  5]
], dtype=np.float32) / 16.0) - 0.5
TILE_BAYER = np.tile(BAYER4, (16, 32))


def get_crop_params(f_idx):
    for s_idx, (sf, ef, cxs, cys, cws, cxe, cye, cwe, lbl) in enumerate(SHOTS):
        if sf <= f_idx <= ef:
            t = (f_idx - sf) / max(1, ef - sf)
            return (
                s_idx,
                cxs + t * (cxe - cxs),
                cy_s := cys + t * (cye - cys),
                cws + t * (cwe - cws),
                f_idx == sf,
                lbl,
            )
    return (0, 360, 720, 560, False, "S01")


def get_crop_box(H, W, cx, cy, cw):
    cw = int(min(W, max(256, cw)))
    ch = cw // 2
    x1 = max(0, min(W - cw, int(round(cx - cw / 2))))
    y1 = max(0, min(H - ch, int(round(cy - ch / 2))))
    return x1, y1, cw, ch


def crop_2x1(frame, cx, cy, cw):
    H, W = frame.shape[:2]
    x1, y1, cw, ch = get_crop_box(H, W, cx, cy, cw)
    return cv2.resize(frame[y1 : y1 + ch, x1 : x1 + cw], (128, 64), interpolation=cv2.INTER_AREA)


def compress_delta_frame(delta):
    """
    In-place XOR-Delta Skip + Repeat RLE codec:
      - 0x00..0x7F (0..127):   Skip (op + 1) unchanged bytes (delta == 0x00)
      - 0x80..0xBF (128..191): Literal run of (op - 0x80 + 1) (1..64) XOR delta bytes
      - 0xC0..0xFF (192..255): Repeat 1 XOR delta byte (op - 0xC0 + 2) (2..65) times
    """
    out = bytearray()
    n = len(delta)
    i = 0
    while i < n:
        if delta[i] == 0:
            run = 1
            while i + run < n and delta[i + run] == 0 and run < 128:
                run += 1
            out.append(run - 1)
            i += run
            continue
        b = int(delta[i])
        rep = 1
        while i + rep < n and int(delta[i + rep]) == b and rep < 65:
            rep += 1
        if rep >= 3:
            out.append(0xC0 + (rep - 2))
            out.append(b)
            i += rep
            continue
        lit_start = i
        lit_len = 0
        while i < n and lit_len < 64:
            if delta[i] == 0 and (i + 1 < n and delta[i + 1] == 0):
                break
            if i + 2 < n and delta[i] == delta[i + 1] == delta[i + 2]:
                break
            i += 1
            lit_len += 1
        out.append(0x80 + (lit_len - 1))
        out.extend(delta[lit_start : lit_start + lit_len])
    return bytes(out)


def main():
    os.makedirs(PROJ_DIR, exist_ok=True)
    cap = cv2.VideoCapture(VIDEO_PATH)
    all_frames = []
    while True:
        ret, f = cap.read()
        if not ret:
            break
        all_frames.append(f)
    cap.release()
    print(f"Loaded {len(all_frames)} frames from source video.")

    shot_params = {}
    for s_idx, (sf, ef, cxs, cys, cws, cxe, cye, cwe, lbl) in enumerate(SHOTS):
        mf = (sf + ef) // 2
        crop = crop_2x1(all_frames[mf], (cxs + cxe) / 2, (cys + cye) / 2, (cws + cwe) / 2)
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        mean_val = float(np.mean(gray))
        target_mean = 108.0 if mean_val >= 35.0 else 78.0
        gamma = float(np.clip(np.log(target_mean / 255.0) / np.log(max(mean_val, 15.0) / 255.0), 0.55, 1.35))
        lut = np.array([((i / 255.0) ** gamma) * 255.0 for i in range(256)], dtype=np.uint8)
        g_corr = cv2.LUT(gray, lut)
        p3 = float(np.percentile(g_corr, 3))
        p98 = float(np.percentile(g_corr, 98))
        shot_params[s_idx] = (mean_val, lut, p3, p98)

    clahe = cv2.createCLAHE(clipLimit=2.4, tileGridSize=(4, 4))

    def process_frame(crop_bgr, s_idx):
        mean_val, lut, p3, p98 = shot_params[s_idx]
        gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        g_corr = cv2.LUT(gray, lut)
        enh = clahe.apply(g_corr).astype(np.float32)
        stretched = np.clip((g_corr.astype(np.float32) - p3) * (255.0 / max(p98 - p3, 40.0)), 0, 255)
        blended = 0.65 * enh + 0.35 * stretched
        if mean_val < 38.0:
            blended[gray < 18] = 0.0
        blur = cv2.GaussianBlur(blended, (3, 3), 0.75)
        sharp = np.clip(blended + 0.85 * (blended - blur), 0, 255)
        return sharp

    # Save 25-shot showcase contact sheet
    cols, rows, cell_w, cell_h = 5, 5, 264, 100
    sheet = Image.new("RGB", (cols * cell_w, rows * cell_h), (18, 18, 18))
    draw = ImageDraw.Draw(sheet)

    for idx, s in enumerate(SHOTS):
        sf, ef, cxs, cys, cws, cxe, cye, cwe, label = s
        mf = (sf + ef) // 2
        crop_bgr = crop_2x1(all_frames[mf], (cxs + cxe) / 2, (cys + cye) / 2, (cws + cwe) / 2)
        crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        sharp = process_frame(crop_bgr, idx)
        oled_1b = ((sharp + TILE_BAYER * 104.0) >= 122.0).astype(np.uint8) * 255
        oled_vis = np.zeros((64, 128, 3), dtype=np.uint8)
        oled_vis[oled_1b > 0] = [180, 245, 255]
        r, c = idx // cols, idx % cols
        ox, oy = c * cell_w + 4, r * cell_h + 22
        sheet.paste(Image.fromarray(crop_rgb), (ox, oy))
        sheet.paste(Image.fromarray(oled_vis), (ox + 130, oy))
        draw.text((ox, r * cell_h + 4), f"{label} (F{mf})", fill=(255, 230, 100))

    sheet.save(os.path.join(ARTIFACT_DIR, "oled_25shots_showcase.png"))
    sheet.save(os.path.join(PROJ_DIR, "oled_25shots_showcase.png"))
    print("Saved 25-shot showcase contact sheet.")

    raw_128x64_path = os.path.join(PROJ_DIR, "temp_128x64.mp4")
    preview_512x256_path = os.path.join(PROJ_DIR, "temp_512x256.mp4")
    sbs_path = os.path.join(PROJ_DIR, "temp_sbs.mp4")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw_128 = cv2.VideoWriter(raw_128x64_path, fourcc, 24.0, (128, 64))
    vw_512 = cv2.VideoWriter(preview_512x256_path, fourcc, 24.0, (512, 256))
    vw_sbs = cv2.VideoWriter(sbs_path, fourcc, 24.0, (720, 640))

    packed_frames = []
    prev_sharp = None
    prev_bits = None

    for f_idx, frame in enumerate(all_frames):
        s_idx, cx, cy, cw, is_cut, lbl = get_crop_params(f_idx)
        crop_bgr = crop_2x1(frame, cx, cy, cw)
        sharp = process_frame(crop_bgr, s_idx)
        if not is_cut and prev_sharp is not None:
            diff = np.abs(sharp - prev_sharp)
            sharp = np.where(diff < 16.0, 0.80 * prev_sharp + 0.20 * sharp, sharp)
        dither_val = sharp + TILE_BAYER * 104.0
        if not is_cut and prev_bits is not None:
            flip_to_1 = (prev_bits == 0) & (dither_val >= 129.0)
            flip_to_0 = (prev_bits == 1) & (dither_val < 115.0)
            bits = prev_bits.copy()
            bits[flip_to_1] = 1
            bits[flip_to_0] = 0
        else:
            bits = (dither_val >= 122.0).astype(np.uint8)
        prev_sharp = sharp
        prev_bits = bits
        packed = np.packbits(bits, axis=1).flatten()
        packed_frames.append(packed)

        # 1. Native 128x64 1-bit monochrome video
        bw_bgr = np.repeat((bits * 255)[:, :, None], 3, axis=2)
        vw_128.write(bw_bgr)

        # 2. 512x256 (4x pixel-exact nearest-neighbor) simulated 0.96" OLED preview
        oled_bgr = np.zeros((64, 128, 3), dtype=np.uint8)
        oled_bgr[bits > 0] = [255, 240, 175]
        oled_512 = cv2.resize(oled_bgr, (512, 256), interpolation=cv2.INTER_NEAREST)
        vw_512.write(oled_512)

        # 3. 720x640 Side-by-Side Comparison Video
        sbs = np.full((640, 720, 3), 18, dtype=np.uint8)
        src_small = cv2.resize(frame, (360, 640), interpolation=cv2.INTER_AREA)
        x1, y1, bw, bh = get_crop_box(1280, 720, cx, cy, cw)
        cv2.rectangle(src_small, (x1 // 2, y1 // 2), ((x1 + bw) // 2, (y1 + bh) // 2), (255, 240, 0), 2)
        sbs[:, :360] = src_small

        crop_256 = cv2.resize(crop_bgr, (256, 128), interpolation=cv2.INTER_NEAREST)
        oled_256 = cv2.resize(oled_bgr, (256, 128), interpolation=cv2.INTER_NEAREST)

        cv2.putText(sbs, "ESP32-C3 Super Mini 0.96in OLED", (380, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 240, 175), 1, cv2.LINE_AA)
        cv2.putText(sbs, f"Time: {f_idx/24.0:05.2f}s / 42.17s (Frame {f_idx:04d}/1011)", (380, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (200, 200, 200), 1, cv2.LINE_AA)
        cv2.putText(sbs, lbl, (380, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (100, 230, 255), 1, cv2.LINE_AA)

        cv2.putText(sbs, "1. Smart Character Crop (2:1):", (380, 145), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1, cv2.LINE_AA)
        sbs[158:286, 412:668] = crop_256
        cv2.rectangle(sbs, (410, 156), (670, 288), (100, 100, 100), 1)

        cv2.putText(sbs, "2. 128x64 1-Bit SSD1306 Output:", (380, 335), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1, cv2.LINE_AA)
        cv2.rectangle(sbs, (396, 350), (684, 526), (110, 45, 15), -1)
        cv2.rectangle(sbs, (396, 350), (684, 526), (180, 120, 60), 2)
        for hx, hy in [(408, 362), (672, 362), (408, 514), (672, 514)]:
            cv2.circle(sbs, (hx, hy), 5, (180, 180, 180), 1)
        for px in [516, 532, 548, 564]:
            cv2.circle(sbs, (px, 362), 3, (120, 215, 255), -1)
        cv2.rectangle(sbs, (410, 376), (670, 508), (0, 0, 0), -1)
        sbs[378:506, 412:668] = oled_256

        cv2.putText(sbs, "MCU: ESP32-C3 Super Mini (RISC-V 160MHz)", (380, 565), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (160, 220, 160), 1, cv2.LINE_AA)
        cv2.putText(sbs, "Flash PROGMEM: 543 KB (Delta-Skip RLE)", (380, 590), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (160, 220, 160), 1, cv2.LINE_AA)
        cv2.putText(sbs, "Sync: Exact 24.000 FPS Wall-Clock micros()", (380, 615), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (160, 220, 160), 1, cv2.LINE_AA)
        vw_sbs.write(sbs)

    vw_128.release()
    vw_512.release()
    vw_sbs.release()

    for src_tmp, out_name in [
        (raw_128x64_path, "oled_128x64_exact_timeline.mp4"),
        (preview_512x256_path, "oled_preview_512x256_with_audio.mp4"),
        (sbs_path, "oled_side_by_side_comparison.mp4"),
    ]:
        out_p = os.path.join(PROJ_DIR, out_name)
        cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-i", src_tmp, "-i", VIDEO_PATH,
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
            "-c:a", "copy", "-shortest", out_p
        ]
        subprocess.check_call(cmd)
        os.remove(src_tmp)
        print(f"Created {out_name}: {os.path.getsize(out_p):,} bytes")

    compressed_stream = bytearray()
    frame_offsets = [0]
    prev_p = np.zeros(1024, dtype=np.uint8)
    for p in packed_frames:
        delta = np.bitwise_xor(p, prev_p)
        c_bytes = compress_delta_frame(delta)
        compressed_stream.extend(c_bytes)
        frame_offsets.append(len(compressed_stream))
        prev_p = p

    header_path = os.path.join(PROJ_DIR, "video_data.h")
    with open(header_path, "w", encoding="utf-8") as f:
        f.write("// Auto-generated 128x64 1-Bit OLED Video for ESP32-C3 Super Mini\n")
        f.write("// Source: 720x1280 @ 24.000 FPS, 1012 frames (Exact 42.167s timeline)\n")
        f.write(f"// Compressed stream size: {len(compressed_stream):,} bytes ({len(compressed_stream)/1024:.1f} KB)\n")
        f.write("#pragma once\n#include <Arduino.h>\n#include <pgmspace.h>\n\n")
        f.write("#define VIDEO_WIDTH 128\n")
        f.write("#define VIDEO_HEIGHT 64\n")
        f.write("#define VIDEO_FPS 24\n")
        f.write(f"#define VIDEO_TOTAL_FRAMES {len(packed_frames)}\n")
        f.write("#define VIDEO_FRAME_DURATION_US 41667UL\n\n")

        f.write(f"const uint32_t VIDEO_FRAME_OFFSETS[{len(frame_offsets)}] PROGMEM = {{\n  ")
        for idx, off in enumerate(frame_offsets):
            f.write(f"{off}UL")
            if idx + 1 < len(frame_offsets):
                f.write(", " if (idx + 1) % 12 != 0 else ",\n  ")
        f.write("\n};\n\n")

        f.write(f"const uint8_t VIDEO_STREAM[{len(compressed_stream)}] PROGMEM = {{\n  ")
        hex_vals = [f"0x{b:02X}" for b in compressed_stream]
        for i in range(0, len(hex_vals), 16):
            f.write(", ".join(hex_vals[i : i + 16]))
            if i + 16 < len(hex_vals):
                f.write(",\n  ")
        f.write("\n};\n")

    print(f"Wrote video_data.h: {os.path.getsize(header_path):,} bytes (binary payload: {len(compressed_stream):,} bytes)")


if __name__ == "__main__":
    main()
