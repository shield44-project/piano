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
# Blue-on-black theme inspired by the user's reference
# =========================================================

WIDTH = 1280
HEIGHT = 720
FPS = 24

PIANO_Y = 585
NOTE_SPEED = 235
KEY_WIDTH = WIDTH / 88

MIDI_PATH = Path("midi/dance.mid")
DEFAULT_AUDIO_PATH = Path("dance.mp3")
OUTPUT_VIDEO = Path("output/final.mp4")
OUTPUT_WITH_AUDIO = Path("output/final_with_audio.mp4")

BACKGROUND_TOP = np.array((5, 5, 7), dtype=np.uint8)
BACKGROUND_BOTTOM = np.array((0, 0, 0), dtype=np.uint8)
PIANO_BODY_COLOR = (12, 12, 16)
WHITE_KEY_COLOR = (146, 146, 152)
WHITE_KEY_TOP = (166, 166, 172)
WHITE_KEY_SHADOW = (92, 92, 100)
BLACK_KEY_COLOR = (18, 18, 24)
KEY_BORDER_COLOR = (46, 48, 56)
NOTE_FILL = (255, 252, 252)
NOTE_EDGE = (255, 242, 235)
MINT_FILL = (230, 255, 246)
MINT_EDGE = (210, 255, 238)
BLUE_HIT = (255, 190, 110)
BLUE_ACTIVE_KEY = (255, 120, 45)
BLUE_ACTIVE_KEY_CORE = (255, 220, 185)
BLUE_GLOW = (255, 185, 105)
BLUE_GLOW_SOFT = (255, 220, 170)
MINT_GLOW = (220, 255, 210)

AUTO_STRETCH_TO_AUDIO = True
SILENCE_DB_THRESHOLD = -35
SILENCE_MIN_DURATION = 0.7

RANDOM_SEED = 42

BLACK_KEY_PATTERN = [1, 3, 6, 8, 10]


def get_media_duration(path: Path) -> float | None:
    if not path.exists():
        return None

    command = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "json",
        str(path),
    ]

    try:
        result = subprocess.run(
            command,
            capture_output=True,
            check=True,
            text=True,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None

    try:
        payload = json.loads(result.stdout)
        duration = float(payload["format"]["duration"])
    except (KeyError, TypeError, ValueError, json.JSONDecodeError):
        return None

    return duration


def find_reference_audio() -> Path | None:
    candidates = []

    for path in Path(".").glob("*.mp3"):
        duration = get_media_duration(path)
        if duration is None:
            continue
        candidates.append((duration, path))

    if not candidates:
        return None

    candidates.sort(
        key=lambda item: (
            item[1].name != DEFAULT_AUDIO_PATH.name,
            item[0],
        ),
        reverse=True,
    )

    return candidates[0][1]


def detect_edge_silence(path: Path, audio_duration: float) -> tuple[float, float]:
    command = [
        "ffmpeg",
        "-hide_banner",
        "-i",
        str(path),
        "-af",
        f"silencedetect=noise={SILENCE_DB_THRESHOLD}dB:d={SILENCE_MIN_DURATION}",
        "-f",
        "null",
        "-",
    ]

    try:
        result = subprocess.run(
            command,
            capture_output=True,
            check=True,
            text=True,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return 0.0, 0.0

    silence_log = f"{result.stdout}\n{result.stderr}"
    silence_starts = [
        float(match)
        for match in re.findall(r"silence_start:\s*([0-9.]+)", silence_log)
    ]
    silence_ends = [
        float(match)
        for match in re.findall(r"silence_end:\s*([0-9.]+)", silence_log)
    ]

    leading_silence = 0.0
    trailing_silence = 0.0

    if silence_starts and silence_ends and silence_starts[0] <= 0.05:
        leading_silence = silence_ends[0]

    if silence_starts:
        last_start = silence_starts[-1]
        tail = audio_duration - last_start
        if tail >= SILENCE_MIN_DURATION:
            trailing_silence = tail

    return leading_silence, trailing_silence


def pitch_to_x(pitch: int) -> int:
    return int((pitch - 21) * KEY_WIDTH)


def draw_capsule(
    image: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color: tuple[int, int, int],
    radius_override: int | None = None,
) -> None:
    x1 = int(x1)
    y1 = int(y1)
    x2 = int(x2)
    y2 = int(y2)

    if x2 <= x1 or y2 <= y1:
        return

    width = x2 - x1
    height = y2 - y1
    radius = max(1, min(width // 2, height // 2))
    if radius_override is not None:
        radius = max(1, min(radius_override, width // 2, height // 2))

    if height <= radius * 2 + 1:
        center = ((x1 + x2) // 2, (y1 + y2) // 2)
        cv2.ellipse(image, center, (width // 2, height // 2), 0, 0, 360, color, -1)
        return

    cv2.rectangle(image, (x1, y1 + radius), (x2, y2 - radius), color, -1)
    cv2.circle(image, (x1 + width // 2, y1 + radius), radius, color, -1)
    cv2.circle(image, (x1 + width // 2, y2 - radius), radius, color, -1)


def lerp_color(
    color_a: tuple[int, int, int],
    color_b: tuple[int, int, int],
    t: float,
) -> tuple[int, int, int]:
    t = max(0.0, min(1.0, t))
    return tuple(
        int(round(color_a[i] + (color_b[i] - color_a[i]) * t))
        for i in range(3)
    )


def get_note_geometry(
    pitch: int,
    velocity: int,
    start: float,
    end: float,
) -> tuple[int, int]:
    pitch_class = pitch % 12
    register_mix = (pitch - 21) / 87.0
    velocity_mix = velocity / 127.0
    duration_px = max(3, int((end - start) * NOTE_SPEED))

    if pitch_class in BLACK_KEY_PATTERN:
        width = KEY_WIDTH * (0.22 + 0.05 * velocity_mix - 0.04 * register_mix)
    else:
        width = KEY_WIDTH * (0.26 + 0.08 * velocity_mix - 0.05 * register_mix)

    if duration_px <= 10:
        width *= 1.30
    elif duration_px <= 18:
        width *= 1.18
    elif duration_px <= 28:
        width *= 1.05
    else:
        width *= 0.92

    note_width = max(5, int(width))

    if duration_px <= 8:
        note_height = max(note_width, int(note_width * 0.82))
    elif duration_px <= 14:
        note_height = max(note_width + 1, int(note_width * 1.05))
    elif duration_px <= 26:
        note_height = max(note_width + 4, duration_px)
    else:
        note_height = max(note_width + 6, duration_px)

    return note_width, note_height


def get_note_radius(note_width: int, note_height: int) -> int:
    if note_height <= note_width:
        return max(2, note_height // 2)
    if note_height <= int(note_width * 1.35):
        return max(2, int(note_width * 0.44))
    if note_height <= int(note_width * 2.1):
        return max(2, int(note_width * 0.38))
    return max(2, int(note_width * 0.30))


def draw_hit_accent(
    frame: np.ndarray,
    glow_layer: np.ndarray,
    particle_layer: np.ndarray,
    center_x: int,
    baseline_y: int,
    note_width: int,
) -> None:
    spread = max(6, note_width // 2 + 2)

    draw_capsule(
        frame,
        center_x - max(2, note_width // 6),
        baseline_y - 14,
        center_x + max(2, note_width // 6),
        baseline_y - 2,
        NOTE_FILL,
    )

    cv2.circle(glow_layer, (center_x, baseline_y), max(6, note_width // 2 + 1), BLUE_GLOW, -1)
    cv2.circle(glow_layer, (center_x, baseline_y - 2), max(4, note_width // 3), BLUE_GLOW_SOFT, -1)

    spark_count = 12

    for _ in range(spark_count):
        spark_x = center_x + random.randint(-spread, spread)
        spark_y = baseline_y - random.randint(2, 18)
        spark_height = random.randint(3, 12)
        spark_width = random.randint(1, 2)

        draw_capsule(
            frame,
            spark_x - spark_width,
            spark_y - spark_height,
            spark_x + spark_width,
            spark_y,
            NOTE_FILL,
        )

        cv2.circle(
            particle_layer,
            (spark_x, spark_y),
            random.randint(1, 2),
            BLUE_GLOW_SOFT,
            -1,
        )

    for _ in range(3):
        mist_x = center_x + random.randint(-spread - 4, spread + 4)
        mist_y = baseline_y - random.randint(10, 30)
        cv2.circle(
            particle_layer,
            (mist_x, mist_y),
            random.randint(2, 4),
            NOTE_FILL,
            -1,
        )


def build_background() -> np.ndarray:
    gradient = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)

    for y in range(HEIGHT):
        mix = y / max(1, HEIGHT - 1)
        color = (
            (1.0 - mix) * BACKGROUND_TOP.astype(np.float32)
            + mix * BACKGROUND_BOTTOM.astype(np.float32)
        )
        gradient[y, :, :] = color.astype(np.uint8)

    return gradient


def scale_notes_for_audio(
    notes: list[dict],
    midi_duration: float,
    audio_path: Path | None,
) -> tuple[list[dict], float]:
    if audio_path is None:
        print("No audio source found for tempo sync")
        return notes, midi_duration

    audio_duration = get_media_duration(audio_path)

    if not AUTO_STRETCH_TO_AUDIO or audio_duration is None:
        print(f"Audio found: {audio_path}")
        return notes, midi_duration

    leading_silence, trailing_silence = detect_edge_silence(audio_path, audio_duration)
    active_audio_duration = max(
        1.0,
        audio_duration - leading_silence - trailing_silence,
    )
    stretch_ratio = active_audio_duration / midi_duration

    print(f"Audio found: {audio_path} ({audio_duration:.2f}s)")
    print(f"Leading silence: {leading_silence:.2f}s")
    print(f"Trailing silence: {trailing_silence:.2f}s")
    print(f"Playable audio span: {active_audio_duration:.2f}s")
    print(f"MIDI duration: {midi_duration:.2f}s")
    print(f"Applied global tempo stretch: {stretch_ratio:.4f}")

    scaled_notes = []

    for note in notes:
        scaled_notes.append(
            {
                "pitch": note["pitch"],
                "start": leading_silence + note["start"] * stretch_ratio,
                "end": leading_silence + note["end"] * stretch_ratio,
                "velocity": note["velocity"],
            }
        )

    return scaled_notes, audio_duration


def mux_audio(video_path: Path, audio_path: Path, output_path: Path) -> None:
    command = [
        "ffmpeg",
        "-y",
        "-i",
        str(video_path),
        "-i",
        str(audio_path),
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-shortest",
        str(output_path),
    ]

    subprocess.run(command, check=True)


def main() -> None:
    print("Loading MIDI...")

    midi = pretty_midi.PrettyMIDI(str(MIDI_PATH))
    audio_path = find_reference_audio()

    notes = []

    for instrument in midi.instruments:
        for note in instrument.notes:
            notes.append(
                {
                    "pitch": note.pitch,
                    "start": note.start,
                    "end": note.end,
                    "velocity": note.velocity,
                }
            )

    notes.sort(key=lambda note: (note["start"], note["pitch"]))

    midi_length = midi.get_end_time()
    notes, render_length = scale_notes_for_audio(notes, midi_length, audio_path)

    print(f"Loaded {len(notes)} notes")
    print(f"Render length: {render_length:.2f} sec")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    video = cv2.VideoWriter(str(OUTPUT_VIDEO), fourcc, FPS, (WIDTH, HEIGHT))

    background = build_background()

    frame_count = int(render_length * FPS)
    random.seed(RANDOM_SEED)

    print("Rendering...")

    for frame_idx in range(frame_count):
        if frame_idx % FPS == 0:
            print(f"{frame_idx // FPS}s / {int(render_length)}s")

        current_time = frame_idx / FPS

        frame = background.copy()
        glow = np.zeros_like(frame)
        piano_glow = np.zeros_like(frame)
        particle_glow = np.zeros_like(frame)

        active_keys = set()

        for note in notes:
            if note["start"] <= current_time <= note["end"]:
                active_keys.add(note["pitch"])

        cv2.rectangle(
            frame,
            (0, PIANO_Y),
            (WIDTH, HEIGHT),
            PIANO_BODY_COLOR,
            -1,
        )

        cv2.line(
            frame,
            (0, PIANO_Y),
            (WIDTH, PIANO_Y),
            BLUE_HIT,
            2,
        )

        cv2.line(
            piano_glow,
            (0, PIANO_Y),
            (WIDTH, PIANO_Y),
            BLUE_GLOW_SOFT,
            16,
        )

        for i in range(88):
            pitch = i + 21
            x = int(i * KEY_WIDTH)
            key_right = x + int(KEY_WIDTH)

            cv2.rectangle(
                frame,
                (x, PIANO_Y),
                (key_right, HEIGHT),
                WHITE_KEY_COLOR,
                -1,
            )

            cv2.rectangle(
                frame,
                (x, PIANO_Y),
                (key_right, PIANO_Y + 18),
                WHITE_KEY_TOP,
                -1,
            )

            cv2.rectangle(
                frame,
                (x, HEIGHT - 16),
                (key_right, HEIGHT),
                WHITE_KEY_SHADOW,
                -1,
            )

            if pitch in active_keys:
                inner_left = x + 2
                inner_right = key_right - 2
                accent_top = PIANO_Y + 16

                cv2.rectangle(
                    frame,
                    (inner_left, accent_top),
                    (inner_right, HEIGHT),
                    BLUE_ACTIVE_KEY,
                    -1,
                )

                cv2.rectangle(
                    frame,
                    (x + 4, PIANO_Y + 28),
                    (key_right - 4, HEIGHT - 10),
                    BLUE_ACTIVE_KEY_CORE,
                    -1,
                )

                cv2.rectangle(
                    piano_glow,
                    (x, PIANO_Y),
                    (key_right, HEIGHT),
                    BLUE_GLOW,
                    -1,
                )

            cv2.rectangle(
                frame,
                (x, PIANO_Y),
                (key_right, HEIGHT),
                KEY_BORDER_COLOR,
                1,
            )

        for octave in range(7):
            base = octave * 12

            for offset in BLACK_KEY_PATTERN:
                pitch = base + offset + 21

                if pitch > 108:
                    continue

                x = pitch_to_x(pitch)
                black_width = int(KEY_WIDTH * 0.68)
                black_height = int((HEIGHT - PIANO_Y) * 0.62)

                cv2.rectangle(
                    frame,
                    (x, PIANO_Y),
                    (x + black_width, PIANO_Y + black_height),
                    BLACK_KEY_COLOR,
                    -1,
                )

                if pitch in active_keys:
                    cv2.rectangle(
                        frame,
                        (x + 2, PIANO_Y + 6),
                        (x + black_width - 2, PIANO_Y + black_height),
                        BLUE_ACTIVE_KEY,
                        -1,
                    )

                    cv2.rectangle(
                        frame,
                        (x + 5, PIANO_Y + 14),
                        (x + black_width - 5, PIANO_Y + black_height - 8),
                        BLUE_ACTIVE_KEY_CORE,
                        -1,
                    )

                    cv2.rectangle(
                        piano_glow,
                        (x, PIANO_Y),
                        (x + black_width, PIANO_Y + black_height),
                        BLUE_GLOW,
                        -1,
                    )

                cv2.rectangle(
                    frame,
                    (x, PIANO_Y),
                    (x + black_width, PIANO_Y + black_height),
                    KEY_BORDER_COLOR,
                    1,
                )

        for note in notes:
            start = note["start"]
            end = note["end"]
            velocity = note["velocity"]

            if current_time > end:
                continue

            time_until_hit = start - current_time
            y = int(PIANO_Y - time_until_hit * NOTE_SPEED)

            if y > HEIGHT or y < -400:
                continue

            lane_x = pitch_to_x(note["pitch"])
            note_width, note_height = get_note_geometry(
                note["pitch"],
                velocity,
                start,
                end,
            )
            x = lane_x + max(0, (int(KEY_WIDTH) - note_width) // 2)
            note_bottom = y + note_height
            color_mix = min(1.0, max(0.0, note_bottom / max(1, PIANO_Y)))
            edge_color = lerp_color(MINT_EDGE, NOTE_EDGE, color_mix)
            fill_color = lerp_color(MINT_FILL, NOTE_FILL, color_mix)
            glow_color = lerp_color(MINT_GLOW, BLUE_GLOW, color_mix)
            note_radius = get_note_radius(note_width, note_height)

            draw_capsule(
                glow,
                x - 4,
                y - 4,
                x + note_width + 4,
                note_bottom + 4,
                glow_color,
                radius_override=note_radius + 2,
            )

            draw_capsule(
                frame,
                x,
                y,
                x + note_width,
                note_bottom,
                edge_color,
                radius_override=note_radius,
            )

            core_inset = max(1, note_width // 5)

            draw_capsule(
                frame,
                x + core_inset,
                y + 1,
                x + note_width - core_inset,
                note_bottom - 1,
                fill_color,
                radius_override=max(1, note_radius - 1),
            )

            if note_bottom >= PIANO_Y:
                cv2.circle(
                    glow,
                    (x + note_width // 2, PIANO_Y),
                    max(8, note_width // 2 + 3),
                    glow_color,
                    -1,
                )

                draw_hit_accent(
                    frame,
                    glow,
                    particle_glow,
                    x + note_width // 2,
                    PIANO_Y,
                    note_width,
                )

        glow = cv2.GaussianBlur(glow, (13, 13), 0)
        piano_glow = cv2.GaussianBlur(piano_glow, (23, 23), 0)
        particle_glow = cv2.GaussianBlur(particle_glow, (7, 7), 0)

        frame = cv2.addWeighted(frame, 1.0, glow, 0.42, 0)
        frame = cv2.addWeighted(frame, 1.0, piano_glow, 0.32, 0)
        frame = cv2.addWeighted(frame, 1.0, particle_glow, 0.55, 0)

        video.write(frame)

    video.release()

    print("Done!")
    print(f"Saved to: {OUTPUT_VIDEO}")

    if audio_path is not None:
        mux_audio(OUTPUT_VIDEO, audio_path, OUTPUT_WITH_AUDIO)
        print(f"Saved to: {OUTPUT_WITH_AUDIO}")


if __name__ == "__main__":
    main()
