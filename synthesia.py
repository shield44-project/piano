import pretty_midi
import cv2
import numpy as np
import random

# ==========================================
# LIGHTWEIGHT CINEMATIC SYNTHESIA RENDERER
# ==========================================

WIDTH = 960
HEIGHT = 540
FPS = 24

PIANO_Y = 440
NOTE_SPEED = 260

KEY_WIDTH = WIDTH / 88

midi_path = "midi/dance.mid"
background_path = "background.jpg"

output_video = "output/final.mp4"

BACKGROUND_COLOR = (5, 5, 10)

# ==========================================
# LOAD BACKGROUND
# ==========================================

bg = cv2.imread(background_path)

if bg is not None:
    bg = cv2.resize(bg, (WIDTH, HEIGHT))
    bg = cv2.GaussianBlur(bg, (11, 11), 0)

# ==========================================
# LOAD MIDI
# ==========================================

print("Loading MIDI...")

midi = pretty_midi.PrettyMIDI(midi_path)

notes = []

for instrument in midi.instruments:
    for note in instrument.notes:
        notes.append({
            "pitch": note.pitch,
            "start": note.start,
            "end": note.end,
            "velocity": note.velocity
        })

length = midi.get_end_time()

print(f"Loaded {len(notes)} notes")

# ==========================================
# VIDEO WRITER
# ==========================================

fourcc = cv2.VideoWriter_fourcc(*'mp4v')

video = cv2.VideoWriter(
    output_video,
    fourcc,
    FPS,
    (WIDTH, HEIGHT)
)

# ==========================================
# HELPERS
# ==========================================

def pitch_to_x(pitch):
    return int((pitch - 21) * KEY_WIDTH)

particles = []

frame_count = int(length * FPS)

print("Rendering...")

# ==========================================
# MAIN LOOP
# ==========================================

for frame_idx in range(frame_count):

    if frame_idx % 24 == 0:
        print(f"{frame_idx}/{frame_count}")

    t = frame_idx / FPS

    # ======================================
    # BACKGROUND
    # ======================================

    if bg is not None:
        frame = bg.copy()

        dark_overlay = np.zeros_like(frame)
        dark_overlay[:] = (0, 0, 0)

        frame = cv2.addWeighted(
            frame,
            0.35,
            dark_overlay,
            0.65,
            0
        )

    else:
        frame = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
        frame[:] = BACKGROUND_COLOR

    glow_layer = np.zeros_like(frame)

    # ======================================
    # PIANO BASE
    # ======================================

    cv2.rectangle(
        frame,
        (0, PIANO_Y),
        (WIDTH, HEIGHT),
        (20, 20, 25),
        -1
    )

    # ======================================
    # KEYS
    # ======================================

    for i in range(88):

        x = int(i * KEY_WIDTH)

        cv2.rectangle(
            frame,
            (x, PIANO_Y),
            (x + int(KEY_WIDTH), HEIGHT),
            (220, 220, 220),
            1
        )

    # ======================================
    # NOTES
    # ======================================

    for note in notes:

        start = note["start"]
        end = note["end"]

        if t > end:
            continue

        time_until_hit = start - t

        y = int(PIANO_Y - time_until_hit * NOTE_SPEED)

        if y > HEIGHT or y < -200:
            continue

        x = pitch_to_x(note["pitch"])

        note_height = max(
            14,
            int((end - start) * NOTE_SPEED)
        )

        velocity = note["velocity"]

        # ==================================
        # CYAN NEON COLOR
        # ==================================

        color = (
            min(255, velocity + 120),
            220,
            100
        )

        # ==================================
        # MAIN NOTE
        # ==================================

        cv2.rectangle(
            frame,
            (x, y),
            (x + int(KEY_WIDTH), y + note_height),
            color,
            -1
        )

        # ==================================
        # GLOW
        # ==================================

        cv2.rectangle(
            glow_layer,
            (x - 2, y - 2),
            (x + int(KEY_WIDTH) + 2, y + note_height + 2),
            color,
            -1
        )

        # ==================================
        # KEY PRESS LIGHT
        # ==================================

        if y + note_height >= PIANO_Y:

            cv2.rectangle(
                glow_layer,
                (x - 4, PIANO_Y - 4),
                (x + int(KEY_WIDTH) + 4, PIANO_Y + 6),
                color,
                -1
            )

            # ==============================
            # PARTICLES
            # ==============================

            if random.random() < 0.25:

                particles.append({
                    "x": x + KEY_WIDTH // 2,
                    "y": PIANO_Y,
                    "vx": random.uniform(-1.2, 1.2),
                    "vy": random.uniform(-2.5, -0.5),
                    "life": random.randint(8, 16)
                })

    # ======================================
    # FAST GLOW
    # ======================================

    glow_layer = cv2.GaussianBlur(
        glow_layer,
        (25, 25),
        0
    )

    frame = cv2.addWeighted(
        frame,
        1.0,
        glow_layer,
        0.85,
        0
    )

    # ======================================
    # PARTICLES
    # ======================================

    new_particles = []

    for p in particles:

        p["x"] += p["vx"]
        p["y"] += p["vy"]

        p["life"] -= 1

        if p["life"] > 0:

            brightness = min(255, p["life"] * 18)

            cv2.circle(
                frame,
                (int(p["x"]), int(p["y"])),
                2,
                (brightness, brightness, 255),
                -1
            )

            new_particles.append(p)

    particles = new_particles

    # ======================================
    # TOP LIGHT LINE
    # ======================================

    cv2.line(
        frame,
        (0, PIANO_Y),
        (WIDTH, PIANO_Y),
        (255, 200, 120),
        2
    )

    # ======================================
    # LIGHT FOG
    # ======================================

    fog = np.zeros_like(frame)

    cv2.rectangle(
        fog,
        (0, 0),
        (WIDTH, HEIGHT),
        (25, 10, 5),
        -1
    )

    fog = cv2.GaussianBlur(fog, (51, 51), 0)

    frame = cv2.addWeighted(
        frame,
        1.0,
        fog,
        0.08,
        0
    )

    # ======================================
    # WRITE FRAME
    # ======================================

    video.write(frame)

# ==========================================
# FINISH
# ==========================================

video.release()

print("Done!")
print(f"Saved to: {output_video}")
