import json
import random
import re
import subprocess
from itertools import chain
from pathlib import Path

import cv2
import numpy as np
import pretty_midi

# =========================================================
# SYNTHESIA RENDERER
# Blue-on-black theme inspired by the user's reference
# Optimized for 1920x1080 60 FPS Premium Visuals
# =========================================================

WIDTH = 1728
HEIGHT = 720
FPS = 60

PIANO_Y = int(HEIGHT * 0.75)  # 810
NOTE_SPEED = 450
KEY_WIDTH = WIDTH / 88

MIDI_PATH = Path("midi/aot.mid")
DEFAULT_AUDIO_PATH = Path("mp3/aot.mp3")
OUTPUT_VIDEO = Path("output/final_aot2.mp4")
OUTPUT_WITH_AUDIO = Path("output/final_aot2_with_audio.mp4")

BACKGROUND_TOP = np.array((0, 0, 0), dtype=np.uint8)
BACKGROUND_BOTTOM = np.array((0, 0, 0), dtype=np.uint8)
PIANO_BODY_COLOR = (10, 10, 12)
KEY_BORDER_COLOR = (50, 50, 55)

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
    # First check if default audio path exists
    if DEFAULT_AUDIO_PATH.exists():
        duration = get_media_duration(DEFAULT_AUDIO_PATH)
        if duration is not None:
            return DEFAULT_AUDIO_PATH
    
    # Otherwise search for any audio file
    candidates = []
    search_paths = [Path(".").glob("*.mp3"), Path("mp3").glob("*.mp3")]
    
    for path in chain(*search_paths):
        duration = get_media_duration(path)
        if duration is None:
            continue
        candidates.append((duration, path))

    if not candidates:
        return None

    # Sort by duration (longest first)
    candidates.sort(key=lambda item: item[0], reverse=True)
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


def build_background() -> np.ndarray:
    # Default to pitch black background
    bg = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    
    # Support for background image darkened to 30% opacity if present
    bg_image_path = Path("background.jpg")
    if bg_image_path.exists():
        img = cv2.imread(str(bg_image_path))
        if img is not None:
            img_res = cv2.resize(img, (WIDTH, HEIGHT))
            bg = cv2.addWeighted(img_res, 0.3, bg, 0.7, 0)
            
    return bg


def scale_notes_for_audio(
    notes: list[dict],
    midi_duration: float,
    audio_path: Path | None,
) -> tuple[list[dict], float]:
    if audio_path is None:
        print("No audio source found for tempo sync")
        return notes, midi_duration

    audio_duration = get_media_duration(audio_path)
    if audio_duration is None:
        print("Could not determine audio duration")
        return notes, midi_duration

    if not AUTO_STRETCH_TO_AUDIO:
        print(f"Audio found: {audio_path} ({audio_duration:.2f}s) but AUTO_STRETCH_TO_AUDIO is False")
        return notes, audio_duration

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

    # Create output directory if it doesn't exist
    OUTPUT_VIDEO.parent.mkdir(parents=True, exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    video = cv2.VideoWriter(str(OUTPUT_VIDEO), fourcc, FPS, (WIDTH, HEIGHT))

    background = build_background()

    frame_count = int(render_length * FPS)
    random.seed(RANDOM_SEED)

    # Particle List
    particles = []
    gravity = 250.0  # Pixels/sec^2
    dt = 1.0 / FPS

    # Pre-compute white key gradients for active keys
    white_key_gradients = {}
    for active_pitch in range(21, 109):
        if active_pitch % 12 not in BLACK_KEY_PATTERN:
            gradient = []
            for k_y in range(PIANO_Y, HEIGHT):
                mix = (k_y - PIANO_Y) / (HEIGHT - PIANO_Y)
                b = int(255 - 145 * mix)
                g = int(110 - 90 * mix)
                r = int(25 - 20 * mix)
                gradient.append((b, g, r))
            white_key_gradients[active_pitch] = gradient

    print("Rendering...")

    for frame_idx in range(frame_count):
        if frame_idx % (FPS * 5) == 0:
            print(f"{frame_idx // FPS}s / {int(render_length)}s")

        current_time = frame_idx / FPS

        frame = background.copy()
        glow = np.zeros_like(frame)
        piano_glow = np.zeros_like(frame)
        particle_glow = np.zeros_like(frame)

        # Use binary search / efficient lookup for active keys at current_time
        active_keys = {note["pitch"] for note in notes if note["start"] <= current_time <= note["end"]}

        # Update Particle Physics
        alive_particles = []
        for p in particles:
            p['x'] += p['vx'] * dt
            p['y'] += p['vy'] * dt
            p['vy'] += gravity * dt
            p['life'] -= dt
            if p['life'] > 0:
                alive_particles.append(p)
        particles = alive_particles

        # Piano body area
        cv2.rectangle(
            frame,
            (0, PIANO_Y),
            (WIDTH, HEIGHT),
            PIANO_BODY_COLOR,
            -1,
        )

        # Draw white keys
        for i in range(88):
            pitch = i + 21
            x = int(i * KEY_WIDTH)
            key_right = int((i + 1) * KEY_WIDTH)

            # Sleek light grey-white keys
            cv2.rectangle(
                frame,
                (x, PIANO_Y),
                (key_right, HEIGHT),
                (242, 242, 245),
                -1,
            )

            if pitch in active_keys:
                inner_left = x + 1
                inner_right = key_right - 1
                # Active white key changes to a deep, solid gradient blue (use pre-computed gradient)
                if pitch in white_key_gradients:
                    for k_y_idx, (k_y) in enumerate(range(PIANO_Y, HEIGHT)):
                        if k_y_idx < len(white_key_gradients[pitch]):
                            cv2.line(frame, (inner_left, k_y), (inner_right, k_y), white_key_gradients[pitch][k_y_idx], 1)

                cv2.rectangle(
                    piano_glow,
                    (x, PIANO_Y),
                    (key_right, HEIGHT),
                    (255, 120, 30),
                    -1,
                )

            cv2.rectangle(
                frame,
                (x, PIANO_Y),
                (key_right, HEIGHT),
                KEY_BORDER_COLOR,
                1,
            )

        # Draw black keys
        for octave in range(7):
            base = octave * 12

            for offset in BLACK_KEY_PATTERN:
                pitch = base + offset + 21

                if pitch > 108:
                    continue

                x = pitch_to_x(pitch)
                black_width = int(KEY_WIDTH * 0.65)
                black_height = int((HEIGHT - PIANO_Y) * 0.62)

                # Matte black keys
                cv2.rectangle(
                    frame,
                    (x, PIANO_Y),
                    (x + black_width, PIANO_Y + black_height),
                    (18, 18, 20),
                    -1,
                )

                if pitch in active_keys:
                    # Shifts to bright cyan highlight
                    cv2.rectangle(
                        frame,
                        (x + 1, PIANO_Y + 1),
                        (x + black_width - 1, PIANO_Y + black_height - 1),
                        (255, 255, 0),  # Bright Cyan in BGR
                        -1,
                    )

                    cv2.rectangle(
                        piano_glow,
                        (x, PIANO_Y),
                        (x + black_width, PIANO_Y + black_height),
                        (255, 255, 100),
                        -1,
                    )

                cv2.rectangle(
                    frame,
                    (x, PIANO_Y),
                    (x + black_width, PIANO_Y + black_height),
                    KEY_BORDER_COLOR,
                    1,
                )

        # Thick, glowing neon cyan/blue divider line
        cv2.line(
            frame,
            (0, PIANO_Y),
            (WIDTH, PIANO_Y),
            (255, 255, 0),  # Neon Cyan
            3,
        )
        cv2.line(
            piano_glow,
            (0, PIANO_Y),
            (WIDTH, PIANO_Y),
            (255, 200, 0),
            16,
        )

        # Draw falling notes & spawn active note particles
        for note in notes:
            start = note["start"]
            end = note["end"]
            velocity = note["velocity"]

            if current_time > end:
                continue

            time_until_hit = start - current_time
            y = int(PIANO_Y - time_until_hit * NOTE_SPEED)

            if y > HEIGHT or y < -500:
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
            note_radius = get_note_radius(note_width, note_height)

            # Color profile: Cyan-blue for lower notes transitioning smoothly to minty pastel green for high register
            register_mix = (note["pitch"] - 21) / 87.0
            color_b = int(255 + (160 - 255) * register_mix)
            color_g = int(140 + (255 - 140) * register_mix)
            color_r = int(0 + (120 - 0) * register_mix)
            note_color = (color_b, color_g, color_r)
            
            # Subtle brighter neon center core
            core_color = lerp_color(note_color, (255, 255, 255), 0.75)

            # Draw note only if visible above or at the divider line
            if y < PIANO_Y:
                draw_capsule(
                    glow,
                    x - 4,
                    y - 4,
                    x + note_width + 4,
                    min(PIANO_Y, note_bottom) + 4,
                    note_color,
                    radius_override=note_radius + 2,
                )

                draw_capsule(
                    frame,
                    x,
                    y,
                    x + note_width,
                    min(PIANO_Y, note_bottom),
                    note_color,
                    radius_override=note_radius,
                )

                core_inset = max(1, note_width // 5)
                draw_capsule(
                    frame,
                    x + core_inset,
                    y + 1,
                    x + note_width - core_inset,
                    min(PIANO_Y, note_bottom) - 1,
                    core_color,
                    radius_override=max(1, note_radius - 1),
                )

            # Particle triggering and fire flare logic when hitting divider
            if note["start"] <= current_time <= note["end"]:
                center_x = x + note_width // 2
                
                # Energy Flare at contact point
                cv2.circle(frame, (center_x, PIANO_Y), 6, (255, 255, 255), -1)
                cv2.circle(piano_glow, (center_x, PIANO_Y), 18, (255, 255, 180), -1)

                # Continuous particle generation for fountains
                is_first_frame = (current_time - note["start"]) < dt
                num_to_spawn = random.randint(15, 25) if is_first_frame else random.randint(1, 3)
                
                for _ in range(num_to_spawn):
                    particles.append({
                        'x': float(center_x + random.randint(-4, 4)),
                        'y': float(PIANO_Y - 2),
                        'vx': random.uniform(-140, 140),
                        'vy': random.uniform(-380, -140),
                        'color': note_color,
                        'size': random.uniform(1.0, 4.0),
                        'life': random.uniform(0.7, 1.5),
                        'max_life': 1.5
                    })

        # Render Active Particle Dynamics
        for p in particles:
            size = max(1, int(p['size']))
            cv2.circle(frame, (int(p['x']), int(p['y'])), size, p['color'], -1)
            cv2.circle(particle_glow, (int(p['x']), int(p['y'])), size * 2, p['color'], -1)

        # Layer Blending and Glow Applications (reduced kernel sizes for speed)
        glow = cv2.GaussianBlur(glow, (9, 9), 0) if len(particles) > 0 else glow
        piano_glow = cv2.GaussianBlur(piano_glow, (15, 15), 0)
        particle_glow = cv2.GaussianBlur(particle_glow, (5, 5), 0) if len(particles) > 0 else particle_glow

        frame = cv2.addWeighted(frame, 1.0, glow, 0.45, 0)
        frame = cv2.addWeighted(frame, 1.0, piano_glow, 0.35, 0)
        frame = cv2.addWeighted(frame, 1.0, particle_glow, 0.60, 0)

        video.write(frame)

    video.release()

    print("Done!")
    print(f"Saved to: {OUTPUT_VIDEO}")

    if audio_path is not None:
        try:
            mux_audio(OUTPUT_VIDEO, audio_path, OUTPUT_WITH_AUDIO)
            print(f"Saved to: {OUTPUT_WITH_AUDIO}")
        except Exception as e:
            print(f"Audio muxing failed: {e}")


if __name__ == "__main__":
    main()
