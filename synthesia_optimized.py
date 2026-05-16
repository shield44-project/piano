import pretty_midi
import cv2
import numpy as np

# ============================================
# PERFORMANCE + QUALITY SETTINGS
# ============================================

WIDTH = 1280
HEIGHT = 720
FPS = 30

PIANO_Y = 580
NOTE_SPEED = 320

BACKGROUND_COLOR = (4, 4, 10)

KEY_WIDTH = WIDTH / 88

midi_path = "midi/dance.mid"
output_video = "output/final.mp4"

# ============================================
# LOAD MIDI
# ============================================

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

song_length = midi.get_end_time()

print(f"Loaded {len(notes)} notes")
print(f"Song length: {song_length:.2f} sec")

# ============================================
# VIDEO WRITER
# ============================================

fourcc = cv2.VideoWriter_fourcc(*'mp4v')

video = cv2.VideoWriter(
    output_video,
    fourcc,
    FPS,
    (WIDTH, HEIGHT)
)

# ============================================
# HELPERS
# ============================================

def pitch_to_x(pitch):
    return int((pitch - 21) * KEY_WIDTH)

frame_count = int(song_length * FPS)

# ============================================
# OPTIONAL BACKGROUND
# ============================================

# Put a background image named:
# background.jpg

try:
    bg = cv2.imread("background.jpg")

    if bg is not None:
        bg = cv2.resize(bg, (WIDTH, HEIGHT))
        background_enabled = True
        print("Background loaded")
    else:
        background_enabled = False

except:
    background_enabled = False

# ============================================
# MAIN RENDER LOOP
# ============================================

print("Rendering video...")

for frame_idx in range(frame_count):

    if frame_idx % FPS == 0:
        print(f"{frame_idx // FPS}s / {int(song_length)}s")

    current_time = frame_idx / FPS

    # ============================================
    # BASE FRAME
    # ============================================

    if background_enabled:

        frame = bg.copy()

        # Dark overlay
        overlay = np.zeros_like(frame)
        overlay[:] = (0, 0, 0)

        frame = cv2.addWeighted(
            frame,
            0.35,
            overlay,
            0.65,
            0
        )

    else:

        frame = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
        frame[:] = BACKGROUND_COLOR

    # Glow layer
    glow = np.zeros_like(frame)

    # ============================================
    # PIANO BODY
    # ============================================

    cv2.rectangle(
        frame,
        (0, PIANO_Y),
        (WIDTH, HEIGHT),
        (20, 20, 25),
        -1
    )

    # ============================================
    # WHITE KEYS
    # ============================================

    for i in range(88):

        x = int(i * KEY_WIDTH)

        cv2.rectangle(
            frame,
            (x, PIANO_Y),
            (x + int(KEY_WIDTH), HEIGHT),
            (230, 230, 230),
            1
        )

    # ============================================
    # DRAW NOTES
    # ============================================

    for note in notes:

        start = note["start"]
        end = note["end"]

        if current_time > end:
            continue

        time_until_hit = start - current_time

        y = int(PIANO_Y - time_until_hit * NOTE_SPEED)

        if y > HEIGHT or y < -300:
            continue

        x = pitch_to_x(note["pitch"])

        note_height = max(
            16,
            int((end - start) * NOTE_SPEED)
        )

        velocity = note["velocity"]

        # ============================================
        # NOTE COLOR
        # ============================================

        color = (
            min(255, velocity + 100),
            220,
            120
        )

        # ============================================
        # MAIN NOTE
        # ============================================

        cv2.rectangle(
            frame,
            (x, y),
            (x + int(KEY_WIDTH), y + note_height),
            color,
            -1
        )

        # ============================================
        # GLOW
        # ============================================

        cv2.rectangle(
            glow,
            (x - 2, y - 2),
            (x + int(KEY_WIDTH) + 2, y + note_height + 2),
            color,
            -1
        )

        # ============================================
        # KEY PRESS EFFECT
        # ============================================

        if y + note_height >= PIANO_Y:

            cv2.rectangle(
                glow,
                (x - 3, PIANO_Y - 4),
                (x + int(KEY_WIDTH) + 3, PIANO_Y + 8),
                color,
                -1
            )

    # ============================================
    # FAST GLOW BLUR
    # ============================================

    glow = cv2.GaussianBlur(
        glow,
        (21, 21),
        0
    )

    frame = cv2.addWeighted(
        frame,
        1.0,
        glow,
        0.8,
        0
    )

    # ============================================
    # LIGHT LINE
    # ============================================

    cv2.line(
        frame,
        (0, PIANO_Y),
        (WIDTH, PIANO_Y),
        (255, 190, 90),
        2
    )

    # ============================================
    # SLIGHT CINEMATIC BLUR
    # ============================================

    frame = cv2.GaussianBlur(
        frame,
        (3, 3),
        0
    )

    # ============================================
    # WRITE FRAME
    # ============================================

    video.write(frame)

# ============================================
# FINISH
# ============================================

video.release()

print("Done!")
print(f"Saved video: {output_video}")
