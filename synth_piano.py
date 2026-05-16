import json
import random
import re
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pretty_midi

# =========================================================
# SYNTHESIA RENDERER
# Matches reference: white/blue glowing notes, blue hit line,
# bright sparks, mint-to-white gradient on falling notes
# =========================================================

WIDTH = 1280
HEIGHT = 720
FPS = 24

PIANO_Y = 585
NOTE_SPEED = 290          # increased – notes travel faster like in refs
KEY_WIDTH = WIDTH / 88

MIDI_PATH = Path("midi/dance.mid")
DEFAULT_AUDIO_PATH = Path("dance.mp3")
OUTPUT_VIDEO = Path("output/final.mp4")
OUTPUT_WITH_AUDIO = Path("output/final_with_audio.mp4")

# ── Background ─────────────────────────────────────────────
BACKGROUND_TOP    = np.array((4, 6, 10), dtype=np.uint8)   # very dark navy
BACKGROUND_BOTTOM = np.array((0, 0,  0), dtype=np.uint8)

# ── Piano body ─────────────────────────────────────────────
PIANO_BODY_COLOR  = (12, 12, 16)
WHITE_KEY_COLOR   = (150, 150, 156)
WHITE_KEY_TOP     = (170, 170, 176)
WHITE_KEY_SHADOW  = ( 90,  90, 100)
BLACK_KEY_COLOR   = ( 18,  18,  24)
KEY_BORDER_COLOR  = ( 44,  46,  54)

# ── Active key colours (blue, matching refs) ───────────────
ACTIVE_KEY_BLUE       = (200, 130,  40)   # BGR → blue
ACTIVE_KEY_BLUE_CORE  = (255, 220, 160)   # lighter blue-white core
ACTIVE_KEY_GLOW       = (220, 160,  60)   # glow halo

# ── Hit-line ───────────────────────────────────────────────
HIT_LINE_COLOR    = (255, 240, 210)        # bright blue-white
HIT_LINE_GLOW     = (200, 160,  80)        # softer glow band

# ── Note colours ───────────────────────────────────────────
# Notes near the piano (bottom) → pure bright white
NOTE_FILL_BOTTOM  = (255, 255, 255)
NOTE_EDGE_BOTTOM  = (230, 248, 255)
NOTE_GLOW_BOTTOM  = (180, 210, 255)       # soft blue-white glow

# Notes high up → mint green-white (as seen in refs)
NOTE_FILL_TOP     = (220, 255, 240)
NOTE_EDGE_TOP     = (200, 255, 228)
NOTE_GLOW_TOP     = (160, 255, 200)

# ── Spark / particle ───────────────────────────────────────
SPARK_COLOR       = (255, 255, 255)
SPARK_GLOW        = (200, 230, 255)

AUTO_STRETCH_TO_AUDIO   = True
SILENCE_DB_THRESHOLD    = -35
SILENCE_MIN_DURATION    = 0.7

RANDOM_SEED     = 42
BLACK_KEY_PATTERN = [1, 3, 6, 8, 10]


# ───────────────────────────── utilities ──────────────────

def get_media_duration(path: Path) -> float | None:
    if not path.exists():
        return None
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "json", str(path),
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, check=True, text=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None
    try:
        return float(json.loads(result.stdout)["format"]["duration"])
    except (KeyError, TypeError, ValueError, json.JSONDecodeError):
        return None


def find_reference_audio() -> Path | None:
    candidates = []
    for path in Path(".").glob("*.mp3"):
        dur = get_media_duration(path)
        if dur is None:
            continue
        candidates.append((dur, path))
    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[1].name != DEFAULT_AUDIO_PATH.name, item[0]), reverse=True)
    return candidates[0][1]


def detect_edge_silence(path: Path, audio_duration: float) -> tuple[float, float]:
    cmd = [
        "ffmpeg", "-hide_banner", "-i", str(path),
        "-af", f"silencedetect=noise={SILENCE_DB_THRESHOLD}dB:d={SILENCE_MIN_DURATION}",
        "-f", "null", "-",
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, check=True, text=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        return 0.0, 0.0

    log = f"{result.stdout}\n{result.stderr}"
    starts = [float(m) for m in re.findall(r"silence_start:\s*([0-9.]+)", log)]
    ends   = [float(m) for m in re.findall(r"silence_end:\s*([0-9.]+)",   log)]

    leading  = ends[0]   if starts and ends and starts[0] <= 0.05 else 0.0
    trailing = (audio_duration - starts[-1]) if starts and (audio_duration - starts[-1]) >= SILENCE_MIN_DURATION else 0.0
    return leading, trailing


def pitch_to_x(pitch: int) -> int:
    return int((pitch - 21) * KEY_WIDTH)


def lerp_color(a, b, t):
    t = max(0.0, min(1.0, t))
    return tuple(int(round(a[i] + (b[i] - a[i]) * t)) for i in range(3))


# ──────────────────────── drawing helpers ─────────────────

def draw_capsule(
    img: np.ndarray,
    x1: int, y1: int, x2: int, y2: int,
    color: tuple,
    radius_override: int | None = None,
) -> None:
    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
    if x2 <= x1 or y2 <= y1:
        return
    w = x2 - x1
    h = y2 - y1
    r = max(1, min(w // 2, h // 2))
    if radius_override is not None:
        r = max(1, min(radius_override, w // 2, h // 2))
    cx = (x1 + x2) // 2
    if h <= r * 2 + 1:
        cv2.ellipse(img, (cx, (y1 + y2) // 2), (w // 2, h // 2), 0, 0, 360, color, -1)
        return
    cv2.rectangle(img, (x1, y1 + r), (x2, y2 - r), color, -1)
    cv2.circle(img, (cx, y1 + r), r, color, -1)
    cv2.circle(img, (cx, y2 - r), r, color, -1)


def get_note_geometry(pitch: int, velocity: int, start: float, end: float) -> tuple[int, int]:
    """Return (note_width, note_height) in pixels.

    Tuned so that notes look like the reference: fairly wide capsules,
    short notes are nearly circular, long notes are tall bars.
    """
    pitch_class   = pitch % 12
    register_mix  = (pitch - 21) / 87.0     # 0=lowest, 1=highest
    velocity_mix  = velocity / 127.0
    duration_px   = max(4, int((end - start) * NOTE_SPEED))

    # Base width – slightly wider than before so notes are chunky like refs
    if pitch_class in BLACK_KEY_PATTERN:
        base_w = KEY_WIDTH * (0.52 + 0.06 * velocity_mix)
    else:
        base_w = KEY_WIDTH * (0.62 + 0.08 * velocity_mix)

    # Short notes get a small width boost so they stay readable
    if duration_px <= 10:
        base_w *= 1.20
    elif duration_px <= 20:
        base_w *= 1.10

    note_width = max(6, int(base_w))

    # Height: minimum is roughly square; grows with duration
    min_h = max(note_width, int(note_width * 0.85))
    if duration_px <= min_h:
        note_height = min_h
    else:
        note_height = duration_px

    return note_width, note_height


def get_note_radius(note_width: int, note_height: int) -> int:
    if note_height <= note_width:
        return max(2, note_height // 2)
    if note_height <= int(note_width * 1.4):
        return max(2, int(note_width * 0.46))
    if note_height <= int(note_width * 2.5):
        return max(2, int(note_width * 0.40))
    return max(2, int(note_width * 0.34))


def draw_note(
    frame: np.ndarray,
    glow: np.ndarray,
    x: int, y_top: int,
    note_width: int, note_height: int,
    fill_color: tuple, edge_color: tuple, glow_color: tuple,
) -> None:
    """Draw a single note capsule with inner highlight and outer glow."""
    note_bottom = y_top + note_height
    r = get_note_radius(note_width, note_height)

    # Outer glow halo (drawn on the glow layer)
    draw_capsule(glow, x - 5, y_top - 5, x + note_width + 5, note_bottom + 5,
                 glow_color, radius_override=r + 3)

    # Edge / body
    draw_capsule(frame, x, y_top, x + note_width, note_bottom,
                 edge_color, radius_override=r)

    # Bright core (inset)
    inset = max(1, note_width // 6)
    draw_capsule(frame, x + inset, y_top + 1, x + note_width - inset, note_bottom - 1,
                 fill_color, radius_override=max(1, r - 1))

    # Inner specular highlight stripe (top-left bright sliver)
    hi_w = max(1, note_width // 4)
    hi_h = max(2, note_height // 3)
    draw_capsule(frame, x + inset, y_top + 1, x + inset + hi_w, y_top + 1 + hi_h,
                 (255, 255, 255), radius_override=max(1, hi_w // 2))


def draw_hit_sparks(
    frame: np.ndarray,
    glow: np.ndarray,
    center_x: int,
    baseline_y: int,
    note_width: int,
) -> None:
    """Bright sparks + mist that shoot upward when a note hits the line."""
    spread = max(8, note_width // 2 + 4)

    # Central bright burst at the baseline
    cv2.circle(glow, (center_x, baseline_y), max(10, note_width // 2 + 4), HIT_LINE_GLOW, -1)
    cv2.circle(glow, (center_x, baseline_y - 2), max(6, note_width // 3),  (255, 255, 240), -1)

    # Upward spark streaks
    n_sparks = random.randint(10, 18)
    for _ in range(n_sparks):
        sx = center_x + random.randint(-spread, spread)
        height = random.randint(4, 22)
        sy_bot = baseline_y - random.randint(0, 6)
        sy_top = sy_bot - height
        sw = random.randint(1, 2)
        draw_capsule(frame, sx - sw, sy_top, sx + sw, sy_bot, SPARK_COLOR)
        cv2.circle(glow, (sx, sy_top), random.randint(1, 3), SPARK_GLOW, -1)

    # Floating mist dots above the sparks
    for _ in range(5):
        mx = center_x + random.randint(-spread - 6, spread + 6)
        my = baseline_y - random.randint(12, 38)
        cv2.circle(frame, (mx, my), random.randint(1, 3), SPARK_COLOR, -1)
        cv2.circle(glow,  (mx, my), random.randint(2, 5), SPARK_GLOW, -1)


# ──────────────────────── background ──────────────────────

def build_background() -> np.ndarray:
    bg = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    for y in range(HEIGHT):
        mix = y / max(1, HEIGHT - 1)
        color = (1.0 - mix) * BACKGROUND_TOP.astype(np.float32) + mix * BACKGROUND_BOTTOM.astype(np.float32)
        bg[y, :, :] = color.astype(np.uint8)
    return bg


# ──────────────────────── audio helpers ───────────────────

def scale_notes_for_audio(notes, midi_duration, audio_path):
    if audio_path is None:
        print("No audio source found for tempo sync")
        return notes, midi_duration

    audio_duration = get_media_duration(audio_path)
    if not AUTO_STRETCH_TO_AUDIO or audio_duration is None:
        print(f"Audio found: {audio_path}")
        return notes, midi_duration

    leading, trailing = detect_edge_silence(audio_path, audio_duration)
    active_span = max(1.0, audio_duration - leading - trailing)
    ratio = active_span / midi_duration

    print(f"Audio found: {audio_path} ({audio_duration:.2f}s)")
    print(f"Leading silence: {leading:.2f}s | Trailing: {trailing:.2f}s")
    print(f"Playable span: {active_span:.2f}s | MIDI: {midi_duration:.2f}s | Stretch: {ratio:.4f}")

    return [
        {"pitch": n["pitch"], "velocity": n["velocity"],
         "start": leading + n["start"] * ratio,
         "end":   leading + n["end"]   * ratio}
        for n in notes
    ], audio_duration


def mux_audio(video_path, audio_path, output_path):
    subprocess.run([
        "ffmpeg", "-y",
        "-i", str(video_path),
        "-i", str(audio_path),
        "-c:v", "copy", "-c:a", "aac", "-shortest",
        str(output_path),
    ], check=True)


# ──────────────────────────── main ────────────────────────

def main() -> None:
    print("Loading MIDI...")
    midi = pretty_midi.PrettyMIDI(str(MIDI_PATH))
    audio_path = find_reference_audio()

    notes = []
    for instrument in midi.instruments:
        for note in instrument.notes:
            notes.append({"pitch": note.pitch, "start": note.start,
                          "end": note.end, "velocity": note.velocity})
    notes.sort(key=lambda n: (n["start"], n["pitch"]))

    midi_length = midi.get_end_time()
    notes, render_length = scale_notes_for_audio(notes, midi_length, audio_path)

    print(f"Loaded {len(notes)} notes | Render length: {render_length:.2f}s")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    video  = cv2.VideoWriter(str(OUTPUT_VIDEO), fourcc, FPS, (WIDTH, HEIGHT))

    background  = build_background()
    frame_count = int(render_length * FPS)
    random.seed(RANDOM_SEED)

    print("Rendering...")

    for frame_idx in range(frame_count):
        if frame_idx % FPS == 0:
            print(f"  {frame_idx // FPS}s / {int(render_length)}s")

        current_time = frame_idx / FPS

        frame       = background.copy()
        glow        = np.zeros_like(frame)
        piano_glow  = np.zeros_like(frame)

        # Which pitches are currently active?
        active_keys = {n["pitch"] for n in notes if n["start"] <= current_time <= n["end"]}

        # ── Piano body ────────────────────────────────────────
        cv2.rectangle(frame, (0, PIANO_Y), (WIDTH, HEIGHT), PIANO_BODY_COLOR, -1)

        # Glowing hit line
        cv2.line(frame,      (0, PIANO_Y), (WIDTH, PIANO_Y), HIT_LINE_COLOR, 2)
        cv2.line(piano_glow, (0, PIANO_Y), (WIDTH, PIANO_Y), HIT_LINE_GLOW,  20)

        # White keys
        for i in range(88):
            pitch = i + 21
            x     = int(i * KEY_WIDTH)
            xr    = x + int(KEY_WIDTH)

            cv2.rectangle(frame, (x, PIANO_Y), (xr, HEIGHT),       WHITE_KEY_COLOR,  -1)
            cv2.rectangle(frame, (x, PIANO_Y), (xr, PIANO_Y + 18), WHITE_KEY_TOP,    -1)
            cv2.rectangle(frame, (x, HEIGHT - 16), (xr, HEIGHT),   WHITE_KEY_SHADOW, -1)

            if pitch in active_keys:
                cv2.rectangle(frame, (x + 2, PIANO_Y + 16), (xr - 2, HEIGHT),      ACTIVE_KEY_BLUE,      -1)
                cv2.rectangle(frame, (x + 4, PIANO_Y + 28), (xr - 4, HEIGHT - 10), ACTIVE_KEY_BLUE_CORE, -1)
                cv2.rectangle(piano_glow, (x, PIANO_Y), (xr, HEIGHT), ACTIVE_KEY_GLOW, -1)

            cv2.rectangle(frame, (x, PIANO_Y), (xr, HEIGHT), KEY_BORDER_COLOR, 1)

        # Black keys
        for octave in range(7):
            for offset in BLACK_KEY_PATTERN:
                pitch = octave * 12 + offset + 21
                if pitch > 108:
                    continue
                x  = pitch_to_x(pitch)
                bw = int(KEY_WIDTH * 0.68)
                bh = int((HEIGHT - PIANO_Y) * 0.62)

                cv2.rectangle(frame, (x, PIANO_Y), (x + bw, PIANO_Y + bh), BLACK_KEY_COLOR, -1)

                if pitch in active_keys:
                    cv2.rectangle(frame, (x + 2, PIANO_Y + 6),  (x + bw - 2, PIANO_Y + bh),     ACTIVE_KEY_BLUE,      -1)
                    cv2.rectangle(frame, (x + 5, PIANO_Y + 14), (x + bw - 5, PIANO_Y + bh - 8), ACTIVE_KEY_BLUE_CORE, -1)
                    cv2.rectangle(piano_glow, (x, PIANO_Y), (x + bw, PIANO_Y + bh), ACTIVE_KEY_GLOW, -1)

                cv2.rectangle(frame, (x, PIANO_Y), (x + bw, PIANO_Y + bh), KEY_BORDER_COLOR, 1)

        # ── Falling notes ─────────────────────────────────────
        for note in notes:
            start    = note["start"]
            end      = note["end"]
            velocity = note["velocity"]

            if current_time > end:
                continue

            time_until = start - current_time
            y_bottom   = int(PIANO_Y - time_until * NOTE_SPEED)   # bottom edge of note
            note_width, note_height = get_note_geometry(note["pitch"], velocity, start, end)
            y_top = y_bottom - note_height

            # Off-screen culling (with generous margin for glow)
            if y_bottom < -80 or y_top > HEIGHT + 20:
                continue

            lane_x = pitch_to_x(note["pitch"])
            x = lane_x + max(0, (int(KEY_WIDTH) - note_width) // 2)

            # Colour gradient: notes near top of screen are mint, near piano are white
            # Use y_bottom (clamped) to determine mix
            t = min(1.0, max(0.0, y_bottom / max(1, PIANO_Y)))
            fill_color = lerp_color(NOTE_FILL_TOP,  NOTE_FILL_BOTTOM,  t)
            edge_color = lerp_color(NOTE_EDGE_TOP,  NOTE_EDGE_BOTTOM,  t)
            glow_color = lerp_color(NOTE_GLOW_TOP,  NOTE_GLOW_BOTTOM,  t)

            draw_note(frame, glow, x, y_top, note_width, note_height,
                      fill_color, edge_color, glow_color)

            # Hit sparks when note crosses the piano line
            if y_bottom >= PIANO_Y - 4:
                # Extra glow circle at hit point
                cx = x + note_width // 2
                cv2.circle(glow, (cx, PIANO_Y), max(10, note_width // 2 + 5), NOTE_GLOW_BOTTOM, -1)
                draw_hit_sparks(frame, glow, cx, PIANO_Y, note_width)

        # ── Composite glow layers ─────────────────────────────
        glow       = cv2.GaussianBlur(glow,       (15, 15), 0)
        piano_glow = cv2.GaussianBlur(piano_glow, (25, 25), 0)

        frame = cv2.addWeighted(frame, 1.0, glow,       0.55, 0)
        frame = cv2.addWeighted(frame, 1.0, piano_glow, 0.38, 0)

        video.write(frame)

    video.release()
    print(f"\nDone! Saved to: {OUTPUT_VIDEO}")

    if audio_path is not None:
        mux_audio(OUTPUT_VIDEO, audio_path, OUTPUT_WITH_AUDIO)
        print(f"With audio: {OUTPUT_WITH_AUDIO}")


if __name__ == "__main__":
    main()
