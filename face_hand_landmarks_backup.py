import cv2
import mediapipe as mp
import pygame
import numpy as np
import time

print("[INFO] Menginisialisasi Virtual Organ dengan Octave Control...")

# 1. Inisialisasi Audio Engine
SAMPLE_RATE = 44100
pygame.mixer.pre_init(SAMPLE_RATE, -16, 2, 1024)
pygame.mixer.init()
pygame.mixer.set_num_channels(4)

# Frekuensi Dasar Chord (Oktaf Default / Base)
BASE_CHORD_FREQUENCIES = {
    "C":    [261.63, 329.63, 392.00],
    "Cm":   [261.63, 311.13, 392.00],
    "C#":   [277.18, 349.23, 415.30],
    "C#m":  [277.18, 329.63, 415.30],
    "C7":   [261.63, 329.63, 392.00, 466.16],
    "D":    [293.66, 369.99, 440.00],
    "Dm":   [293.66, 349.23, 440.00],
    "D#":   [311.13, 392.00, 466.16],
    "D#m":  [311.13, 369.99, 466.16],
    "D7":   [293.66, 369.99, 440.00, 523.25],
    "E":    [329.63, 415.30, 493.88],
    "Em":   [329.63, 392.00, 493.88],
    "E7":   [329.63, 415.30, 493.88, 587.33],
    "F":    [349.23, 440.00, 523.25],
    "Fm":   [349.23, 415.30, 523.25],
    "F#":   [369.99, 466.16, 554.37],
    "F#m":  [369.99, 440.00, 554.37],
    "F7":   [349.23, 440.00, 523.25, 622.25],
    "G":    [392.00, 493.88, 587.33],
    "Gm":   [392.00, 466.16, 587.33],
    "G#":   [415.30, 523.25, 622.25],
    "G#m":  [415.30, 493.88, 622.25],
    "G7":   [392.00, 493.88, 587.33, 698.46],
    "A":    [440.00, 554.37, 659.25],
    "Am":   [440.00, 523.25, 659.25],
    "A#":   [466.16, 587.33, 698.46],
    "A#m":  [466.16, 554.37, 698.46],
    "A7":   [440.00, 554.37, 659.25, 783.99],
    "B":    [493.88, 622.25, 739.99],
    "Bm":   [493.88, 587.33, 739.99],
    "B7":   [493.88, 622.25, 739.99, 880.00]
}

def generate_organ_chord(freqs, duration=4.0):
    """
    Mensintesis suara Organ dengan efek Leslie Speaker.
    """
    num_samples = int(SAMPLE_RATE * duration)
    t = np.linspace(0, duration, num_samples, False)
    wave = np.zeros_like(t)

    leslie_tremolo = 1.0 + 0.15 * np.sin(2 * np.pi * 6.5 * t)

    for f in freqs:
        sub_octave   = 0.6 * np.sin(2 * np.pi * (f * 0.5) * t)
        fundamental  = 1.0 * np.sin(2 * np.pi * f * t)
        octave       = 0.7 * np.sin(2 * np.pi * (f * 2.0) * t)
        twelfth      = 0.4 * np.sin(2 * np.pi * (f * 3.0) * t)
        super_octave = 0.3 * np.sin(2 * np.pi * (f * 4.0) * t)
        
        wave += (sub_octave + fundamental + octave + twelfth + super_octave) * leslie_tremolo

    wave = wave / (len(freqs) * 3.0)
    wave = np.convolve(wave, np.ones(4)/4, mode='same')

    attack_len = int(SAMPLE_RATE * 0.04)
    attack_env = np.linspace(0, 1, attack_len)
    
    decay_env = np.exp(-0.25 * t)
    envelope = decay_env.copy()
    envelope[:attack_len] *= attack_env

    wave = wave * envelope

    audio_data = (wave * 32767).astype(np.int16)
    stereo_audio_data = np.column_stack((audio_data, audio_data))
    
    return pygame.sndarray.make_sound(stereo_audio_data)

def get_shifted_frequencies(freqs, octave_shift):
    """
    Menggeser frekuensi chord berdasarkan nilai oktaf (multiplier 2^shift).
    """
    multiplier = 2.0 ** octave_shift
    return [f * multiplier for f in freqs]

# Variabel Pengaturan Oktaf (0 = Normal, 1 = Naik 1 Oktaf, -1 = Turun 1 Oktaf, dst)
current_octave_shift = 0

def refresh_audio_bank(shift):
    print(f"[INFO] Men-generate ulang bank suara pada Oktaf Shift: {shift:+d}...")
    bank = {}
    for chord, freqs in BASE_CHORD_FREQUENCIES.items():
        shifted_freqs = get_shifted_frequencies(freqs, shift)
        bank[chord] = generate_organ_chord(shifted_freqs)
    return bank

CHORD_SOUNDS = refresh_audio_bank(current_octave_shift)
print("[INFO] Audio siap! Membuka kamera...")

# 2. Inisialisasi MediaPipe Hands
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    max_num_hands=2, 
    min_detection_confidence=0.75,
    min_tracking_confidence=0.75
)

style_right = mp_draw.DrawingSpec(color=(0, 200, 255), thickness=2, circle_radius=4)
style_left = mp_draw.DrawingSpec(color=(255, 140, 0), thickness=2, circle_radius=4)
style_conn = mp_draw.DrawingSpec(color=(200, 200, 200), thickness=1)

def get_hand_gesture(hand_landmarks, hand_label):
    landmarks = hand_landmarks.landmark
    index_up = landmarks[8].y < landmarks[6].y
    middle_up = landmarks[12].y < landmarks[10].y
    ring_up = landmarks[16].y < landmarks[14].y
    pinky_up = landmarks[20].y < landmarks[18].y
    
    thumb_tip, thumb_ip = 4, 3
    if hand_label == "Right":
        thumb_up = landmarks[thumb_tip].x < landmarks[thumb_ip].x
    else:
        thumb_up = landmarks[thumb_tip].x > landmarks[thumb_ip].x

    total_fingers = sum([index_up, middle_up, ring_up, pinky_up, thumb_up])
    is_rock_sign = index_up and pinky_up and (not middle_up) and (not ring_up)

    if is_rock_sign:
        return "B"
    else:
        mapping = {0: "C", 1: "D", 2: "E", 3: "F", 4: "G", 5: "A"}
        return mapping.get(total_fingers, None)

cap = cv2.VideoCapture(0)

current_chord = ""
pending_chord = ""
pending_count = 0
DEBOUNCE_THRESHOLD = 3  # Responsif
audio_trigger_time = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)

    right_gesture = None
    left_fingers_count = 0

    if results.multi_hand_landmarks and results.multi_handedness:
        for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
            hand_label = handedness.classification[0].label
            hand_style = style_right if hand_label == "Right" else style_left
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS, hand_style, style_conn)
            
            if hand_label == "Right":
                right_gesture = get_hand_gesture(hand_landmarks, hand_label)
            elif hand_label == "Left":
                landmarks = hand_landmarks.landmark
                left_fingers_count = sum([1 for tip in [8, 12, 16, 20] if landmarks[tip].y < landmarks[tip - 2].y])
                if landmarks[4].x > landmarks[3].x:
                    left_fingers_count += 1

    raw_chord = ""
    if right_gesture is not None:
        base = right_gesture
        
        if left_fingers_count == 0:
            raw_chord = base
        elif left_fingers_count == 1:
            raw_chord = f"{base}m"
        elif left_fingers_count == 2:
            raw_chord = f"{base}#"
        elif left_fingers_count == 3:
            raw_chord = f"{base}#m"
        elif left_fingers_count >= 4:
            raw_chord = f"{base}7"

        if raw_chord not in BASE_CHORD_FREQUENCIES:
            if base in ["E", "B"] and "#" in raw_chord:
                raw_chord = base

    if raw_chord != "":
        if raw_chord == pending_chord:
            pending_count += 1
        else:
            pending_chord = raw_chord
            pending_count = 1

        if pending_count >= DEBOUNCE_THRESHOLD:
            if pending_chord != current_chord:
                current_chord = pending_chord
                audio_trigger_time = time.time()
                print(f"[PLAY CHORD]: {current_chord} (Octave: {current_octave_shift:+d})")
                
                pygame.mixer.stop()
                
                if current_chord in CHORD_SOUNDS:
                    CHORD_SOUNDS[current_chord].play()
    else:
        pending_chord = ""
        pending_count = 0
        current_chord = ""

    # ---- UI HUD DESIGN ----
    overlay = frame.copy()
    cv2.rectangle(overlay, (20, 20), (w - 20, 120), (30, 20, 10), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
    cv2.rectangle(frame, (20, 20), (w - 20, 120), (0, 200, 255), 1)

    chord_text = current_chord if current_chord else "READY"
    cv2.putText(frame, "VIRTUAL ORGAN PLAYER (OCTAVE MODE)", (40, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    cv2.putText(frame, chord_text, (40, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 200, 255), 3)

    if left_fingers_count == 0:
        mode_str, mode_col = "MAJOR", (0, 255, 0)
    elif left_fingers_count == 1:
        mode_str, mode_col = "MINOR (m)", (255, 165, 0)
    elif left_fingers_count == 2:
        mode_str, mode_col = "SHARP (#)", (255, 0, 255)
    elif left_fingers_count == 3:
        mode_str, mode_col = "MINOR SHARP (#m)", (0, 140, 255)
    else:
        mode_str, mode_col = "DOMINANT 7th (7)", (255, 255, 0)

    cv2.putText(frame, f"MODE: {mode_str}", (w - 340, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.55, mode_col, 2)
    cv2.putText(frame, f"OCTAVE: {current_octave_shift:+d}", (w - 340, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

    if time.time() - audio_trigger_time < 0.4:
        cv2.circle(frame, (w - 50, 95), 14, (0, 200, 255), -1)
        cv2.putText(frame, "PLAY", (w - 115, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 2)
    else:
        cv2.circle(frame, (w - 50, 95), 10, (80, 80, 80), 2)

    # Panduan Teks di Bawah
    cv2.putText(frame, "Controls: [UP ARROW] Octave +1 | [DOWN ARROW] Octave -1 | [Q] Quit", (20, h - 35), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    cv2.putText(frame, "Right Hand: 0=C|1=D|2=E|3=F|4=G|5=A|Rock=B  Left: 0=Maj|1=Min|2=#|3=#m|4+=7", (20, h - 15), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1)

    cv2.imshow("Virtual Organ Player", frame)
    
    # Deteksi Keyboard untuk Kontrol Oktaf
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q') or key == 27: # Tombol Q / ESC
        break
    elif key == 82 or key == ord('='):  # Tombol Panah Atas atau '+' untuk naik oktaf
        current_octave_shift += 1
        CHORD_SOUNDS = refresh_audio_bank(current_octave_shift)
    elif key == 84 or key == ord('-'):  # Tombol Panah Bawah atau '-' untuk turun oktaf
        current_octave_shift -= 1
        CHORD_SOUNDS = refresh_audio_bank(current_octave_shift)

cap.release()
cv2.destroyAllWindows()