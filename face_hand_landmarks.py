import cv2
import mediapipe as mp
import pygame
import numpy as np
import time

# ==========================================
# 1. PENGATURAN DASAR & FREKUENSI CHORD
# ==========================================
SAMPLE_RATE = 44100
DEBOUNCE_LIMIT = 2   # Jumlah frame untuk mengunci chord baru
RELEASE_LIMIT = 4    # Toleransi frame sebelum suara berhenti saat tangan turun

# Keluarga chord C dinaikkan 1 oktaf (mulai dari C5 = 523.25 Hz)
CHORD_FREQUENCIES = {
    "C":    [523.25, 659.25, 783.99],
    "Cm":   [523.25, 622.25, 783.99],
    "C#":   [554.37, 698.46, 830.61],
    "C#m":  [554.37, 659.25, 830.61],
    "C7":   [523.25, 659.25, 783.99, 932.33],

    "D":    [587.33, 739.99, 880.00],
    "Dm":   [587.33, 698.46, 880.00],
    "D#":   [622.25, 783.99, 932.33],
    "D#m":  [622.25, 739.99, 932.33],
    "D7":   [587.33, 739.99, 880.00, 1046.50],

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

# Daftar mode tangan kiri: (nama mode, warna BGR)
LEFT_HAND_MODES = {
    0: ("MAJOR",      (255, 220, 60)),   # Cyan Cerah
    1: ("MINOR (m)",  (255, 130, 200)),  # Lavender / Pink
    2: ("SHARP (#)",  (130, 255, 130)),  # Mint Green
    3: ("MINOR (#m)", (80, 175, 255)),   # Amber Orange
    4: ("DOM 7th",    (110, 235, 255)),  # Soft Gold
}


# ==========================================
# 2. FUNGSI AUDIO (SUSTAIN ORGAN HALUS)
# ==========================================
def create_organ_sound(freqs, octave_shift=0, loop_duration=2.0):
    """Membuat suara organ yang dapat di-loop tanpa jeda/klik (seamless sustain)."""
    multiplier = 2.0 ** octave_shift
    num_samples = int(SAMPLE_RATE * loop_duration)
    xfade_len = int(SAMPLE_RATE * 0.05)

    t = np.arange(num_samples + xfade_len) / SAMPLE_RATE
    tremolo = 1.0 + 0.12 * np.sin(2 * np.pi * 6.0 * t)
    wave = np.zeros_like(t)

    for base_f in freqs:
        f = base_f * multiplier
        wave += (
            0.55 * np.sin(2 * np.pi * (f * 0.5) * t) +
            1.00 * np.sin(2 * np.pi * f * t) +
            0.65 * np.sin(2 * np.pi * (f * 2.0) * t) +
            0.35 * np.sin(2 * np.pi * (f * 3.0) * t) +
            0.20 * np.sin(2 * np.pi * (f * 4.0) * t)
        ) * tremolo

    wave = wave / (len(freqs) * 3.0)
    wave = np.convolve(wave, np.ones(5) / 5, mode="same")

    fade_in = np.linspace(0.0, 1.0, xfade_len)
    fade_out = np.linspace(1.0, 0.0, xfade_len)

    loop_wave = wave[:num_samples].copy()
    loop_wave[:xfade_len] = (
        loop_wave[:xfade_len] * fade_in +
        wave[num_samples:num_samples + xfade_len] * fade_out
    )

    audio = (loop_wave * 32767).astype(np.int16)
    stereo_audio = np.column_stack((audio, audio))
    return pygame.sndarray.make_sound(stereo_audio)


def load_sound_bank(octave_shift):
    """Memuat ulang semua suara chord sesuai pengaturan oktaf."""
    print(f"[INFO] Memuat suara Organ Sustain (Oktaf: {octave_shift:+d})...")
    return {
        chord: create_organ_sound(freqs, octave_shift)
        for chord, freqs in CHORD_FREQUENCIES.items()
    }


class OrganVoiceController:
    """Mengatur 2 channel audio bergantian agar tidak ada tabrakan suara."""
    def __init__(self):
        self.channels = [pygame.mixer.Channel(0), pygame.mixer.Channel(1)]
        self.active_idx = 0

    def play_chord(self, sound):
        old_channel = self.channels[self.active_idx]
        old_channel.fadeout(35)

        self.active_idx = 1 - self.active_idx
        new_channel = self.channels[self.active_idx]
        new_channel.play(sound, loops=-1, fade_ms=25)

    def stop_all(self, fade_ms=70):
        for ch in self.channels:
            if ch.get_busy():
                ch.fadeout(fade_ms)


# ==========================================
# 3. FUNGSI DETEKSI GESTUR TANGAN
# ==========================================
def get_right_hand_note(hand_landmarks):
    """Membaca jumlah jari tangan kanan menjadi nada dasar (C - B)."""
    lm = hand_landmarks.landmark

    index_up  = lm[8].y < lm[6].y
    middle_up = lm[12].y < lm[10].y
    ring_up   = lm[16].y < lm[14].y
    pinky_up  = lm[20].y < lm[18].y
    thumb_up  = lm[4].x < lm[3].x

    if index_up and pinky_up and not middle_up and not ring_up:
        return "B"

    total_fingers = sum([thumb_up, index_up, middle_up, ring_up, pinky_up])
    note_map = {0: "C", 1: "D", 2: "E", 3: "F", 4: "G", 5: "A"}
    return note_map.get(total_fingers)


def count_left_fingers(hand_landmarks):
    """Menghitung jumlah jari tangan kiri untuk menentukan jenis chord."""
    lm = hand_landmarks.landmark
    count = sum(1 for tip in [8, 12, 16, 20] if lm[tip].y < lm[tip - 2].y)
    if lm[4].x > lm[3].x:
        count += 1
    return count


def build_chord_name(base_note, left_fingers):
    """Menggabungkan nada dasar (kanan) dan modifier (kiri)."""
    if base_note is None:
        return ""

    if left_fingers == 0:
        chord = base_note
    elif left_fingers == 1:
        chord = f"{base_note}m"
    elif left_fingers == 2:
        chord = f"{base_note}#"
    elif left_fingers == 3:
        chord = f"{base_note}#m"
    else:
        chord = f"{base_note}7"

    return chord if chord in CHORD_FREQUENCIES else base_note


# ==========================================
# 4. FUNGSI TAMPILAN (ROUNDED GLASS UI)
# ==========================================
def create_vignette_mask(h, w):
    """Membuat efek vignette lembut di tepi layar agar fokus tetap ke tangan & HUD."""
    y, x = np.ogrid[:h, :w]
    cx, cy = w / 2.0, h / 2.0
    dist = np.sqrt(((x - cx) / (w * 0.72)) ** 2 + ((y - cy) / (h * 0.72)) ** 2)
    mask = np.clip(1.0 - 0.32 * (dist ** 2), 0.58, 1.0).astype(np.float32)
    return mask[:, :, np.newaxis]


def draw_rounded_card(frame, x1, y1, x2, y2, accent_color=None, radius=12, alpha=0.76):
    """Menggambar kartu glassmorphism dengan sudut membulat."""
    w_box, h_box = x2 - x1, y2 - y1
    r = min(radius, w_box // 2, h_box // 2)

    mask = np.zeros((h_box, w_box), dtype=np.uint8)
    cv2.rectangle(mask, (r, 0), (w_box - r, h_box), 255, -1)
    cv2.rectangle(mask, (0, r), (w_box, h_box - r), 255, -1)
    for cx, cy in [(r, r), (w_box - r, r), (r, h_box - r), (w_box - r, h_box - r)]:
        cv2.circle(mask, (cx, cy), r, 255, -1)

    roi = frame[y1:y2, x1:x2]
    glass_bg = np.full_like(roi, (18, 20, 28))
    blended = cv2.addWeighted(glass_bg, alpha, roi, 1.0 - alpha, 0)
    frame[y1:y2, x1:x2] = np.where(mask[:, :, None] == 255, blended, roi)

    border_col = (78, 84, 102)
    cv2.line(frame, (x1 + r, y1), (x2 - r, y1), border_col, 1, cv2.LINE_AA)
    cv2.line(frame, (x1 + r, y2), (x2 - r, y2), border_col, 1, cv2.LINE_AA)
    cv2.line(frame, (x1, y1 + r), (x1, y2 - r), border_col, 1, cv2.LINE_AA)
    cv2.line(frame, (x2, y1 + r), (x2, y2 - r), border_col, 1, cv2.LINE_AA)
    cv2.ellipse(frame, (x1 + r, y1 + r), (r, r), 180, 0, 90, border_col, 1, cv2.LINE_AA)
    cv2.ellipse(frame, (x2 - r, y1 + r), (r, r), 270, 0, 90, border_col, 1, cv2.LINE_AA)
    cv2.ellipse(frame, (x1 + r, y2 - r), (r, r), 90, 0, 90, border_col, 1, cv2.LINE_AA)
    cv2.ellipse(frame, (x2 - r, y2 - r), (r, r), 0, 0, 90, border_col, 1, cv2.LINE_AA)

    if accent_color is not None:
        cv2.line(frame, (x1 + 3, y1 + r), (x1 + 3, y2 - r), accent_color, 3, cv2.LINE_AA)


def get_active_semitones(chord):
    """Mengubah frekuensi chord menjadi indeks tuts piano (0=C sampai 11=B)."""
    if not chord or chord not in CHORD_FREQUENCIES:
        return set()
    return {int(round(12.0 * np.log2(f / 261.63))) % 12 for f in CHORD_FREQUENCIES[chord]}


def draw_mini_piano(frame, x1, y1, x2, y2, chord, accent):
    """Menggambar tuts piano mini 1 oktaf yang menyala sesuai nada pembentuk chord."""
    active_notes = get_active_semitones(chord)
    root_map = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
    root_semi = root_map.get(chord[0], -1) if chord else -1
    if chord and "#" in chord:
        root_semi = (root_semi + 1) % 12

    white_semis = [0, 2, 4, 5, 7, 9, 11]
    white_names = ["C", "D", "E", "F", "G", "A", "B"]
    key_w = (x2 - x1) // 7
    soft_accent = tuple(int(c * 0.55) for c in accent)

    # 1. Gambar 7 tuts putih
    for i, semi in enumerate(white_semis):
        kx1 = x1 + i * key_w + 1
        kx2 = kx1 + key_w - 2
        if semi == root_semi:
            fill_col, txt_col = accent, (18, 20, 28)
        elif semi in active_notes:
            fill_col, txt_col = soft_accent, (245, 248, 255)
        else:
            fill_col, txt_col = (225, 228, 235), (45, 48, 58)

        cv2.rectangle(frame, (kx1, y1), (kx2, y2), fill_col, -1)
        cv2.rectangle(frame, (kx1, y1), (kx2, y2), (40, 44, 55), 1)
        cv2.putText(frame, white_names[i], (kx1 + key_w // 2 - 4, y2 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.31, txt_col, 1, cv2.LINE_AA)

    # 2. Gambar 5 tuts hitam (C#, D#, F#, G#, A#)
    black_keys = [(0, 1), (1, 3), (3, 6), (4, 8), (5, 10)]
    bw = int(key_w * 0.56)
    bh = int((y2 - y1) * 0.58)
    for white_idx, semi in black_keys:
        bx1 = x1 + (white_idx + 1) * key_w - bw // 2
        bx2 = bx1 + bw
        if semi == root_semi:
            b_col = accent
        elif semi in active_notes:
            b_col = soft_accent
        else:
            b_col = (24, 26, 34)

        cv2.rectangle(frame, (bx1, y1), (bx2, y1 + bh), b_col, -1)
        cv2.rectangle(frame, (bx1, y1), (bx2, y1 + bh), (85, 90, 108), 1)


def draw_live_wave(frame, x1, y1, x2, y2, is_sustaining, freqs, accent):
    """Menggambar gelombang harmonik berlapis di bagian bawah kartu tengah."""
    mid_y = (y1 + y2) // 2
    num_pts = 72
    xs = np.linspace(x1, x2, num_pts)
    window = np.hanning(num_pts)
    now = time.time()

    if is_sustaining and freqs:
        t_axis = np.linspace(0, 1, num_pts)
        signal = np.zeros(num_pts)
        for idx, f in enumerate(freqs):
            signal += np.sin(2 * np.pi * (f / 115.0) * t_axis - now * (9.0 + idx * 2.0))
        signal = (signal / len(freqs)) * window * 12.0
        glow_col = tuple(int(c * 0.45) for c in accent)
        core_col = accent
    else:
        t_axis = np.linspace(0, 1, num_pts)
        signal = np.sin(2 * np.pi * 2.0 * t_axis - now * 2.5) * window * 2.2
        glow_col = (45, 48, 60)
        core_col = (95, 100, 118)

    ys = np.clip(mid_y + signal, y1 + 2, y2 - 2).astype(np.int32)
    pts = np.column_stack((xs.astype(np.int32), ys)).reshape((-1, 1, 2))
    cv2.polylines(frame, [pts], False, glow_col, 4, cv2.LINE_AA)
    cv2.polylines(frame, [pts], False, core_col, 1, cv2.LINE_AA)


def draw_mini_equalizer(frame, x, y, is_sustaining, color):
    """Menggambar 5 bar equalizer yang bergetar lembut selama chord ditahan."""
    now = time.time()
    for i in range(5):
        if is_sustaining:
            wave = 0.45 + 0.55 * np.sin(now * 10.0 + i * 1.2)
            bar_h = int(8 + 22 * wave)
            bar_col = color
        else:
            bar_h = 5
            bar_col = (68, 72, 84)

        bx = x + i * 8
        cv2.rectangle(frame, (bx, y - bar_h), (bx + 4, y), bar_col, -1)


def draw_styled_hand(frame, hand_landmarks, accent_color):
    """Menggambar kerangka tangan dengan garis berlapis dan cincin ujung jari."""
    h, w, _ = frame.shape
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in hand_landmarks.landmark]
    soft_col = tuple(int(c * 0.45) for c in accent_color)

    for start_idx, end_idx in mp.solutions.hands.HAND_CONNECTIONS:
        cv2.line(frame, pts[start_idx], pts[end_idx], soft_col, 3, cv2.LINE_AA)
        cv2.line(frame, pts[start_idx], pts[end_idx], (225, 232, 245), 1, cv2.LINE_AA)

    for idx, p in enumerate(pts):
        if idx in [4, 8, 12, 16, 20]:
            cv2.circle(frame, p, 8, accent_color, 1, cv2.LINE_AA)
            cv2.circle(frame, p, 3, (255, 255, 255), -1, cv2.LINE_AA)
        else:
            cv2.circle(frame, p, 2, accent_color, -1, cv2.LINE_AA)

    return pts[9]  # Titik tengah telapak tangan


def draw_ui(frame, chord, left_fingers, octave_shift):
    """Menggambar keseluruhan dashboard HUD yang bersih dan estetik."""
    h, w, _ = frame.shape
    mode_name, accent = LEFT_HAND_MODES[min(left_fingers, 4)]
    is_sustaining = bool(chord)

    # 1. Kartu Kiri Atas: Status + Nama Chord + Equalizer
    draw_rounded_card(frame, 14, 14, 186, 98, accent_color=accent)
    cv2.circle(frame, (31, 32), 4, accent if is_sustaining else (85, 90, 105), -1, cv2.LINE_AA)
    status_label = "SUSTAINING" if is_sustaining else "READY"
    cv2.putText(frame, status_label, (41, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.37,
                accent if is_sustaining else (155, 160, 175), 1, cv2.LINE_AA)

    chord_text = chord if chord else "--"
    cv2.putText(frame, chord_text, (28, 82), cv2.FONT_HERSHEY_SIMPLEX, 1.2, accent, 3, cv2.LINE_AA)
    draw_mini_equalizer(frame, 134, 82, is_sustaining, accent)

    # 2. Kartu Tengah Atas: Mini Piano 1 Oktaf + Live Harmonic Wave
    cx1, cx2 = 194, w - 194
    draw_rounded_card(frame, cx1, 14, cx2, 98)
    piano_w = min(224, (cx2 - cx1) - 24)
    px1 = cx1 + ((cx2 - cx1) - piano_w) // 2
    draw_mini_piano(frame, px1, 20, px1 + piano_w, 55, chord, accent)

    active_freqs = [f * (2.0 ** octave_shift) for f in CHORD_FREQUENCIES[chord]] if chord else []
    draw_live_wave(frame, px1, 61, px1 + piano_w, 91, is_sustaining, active_freqs, accent)

    # 3. Kartu Kanan Atas: Badge Mode & Indikator Oktaf
    draw_rounded_card(frame, w - 186, 14, w - 14, 98, accent_color=accent)
    cv2.putText(frame, "MODE", (w - 172, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (155, 160, 175), 1, cv2.LINE_AA)

    # Pill badge warna lembut untuk nama mode
    badge_bg = tuple(int(c * 0.25) for c in accent)
    cv2.rectangle(frame, (w - 126, 22), (w - 24, 41), badge_bg, -1)
    cv2.rectangle(frame, (w - 126, 22), (w - 24, 41), accent, 1, cv2.LINE_AA)
    cv2.putText(frame, mode_name, (w - 120, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.38, accent, 1, cv2.LINE_AA)

    cv2.putText(frame, "OCTAVE", (w - 172, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (175, 180, 195), 1, cv2.LINE_AA)
    cv2.putText(frame, f"{octave_shift:+d}", (w - 52, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 244, 252), 1, cv2.LINE_AA)

    for idx, val in enumerate([-2, -1, 0, 1, 2]):
        bx = (w - 172) + idx * 29
        by = 75
        box_col = accent if val == octave_shift else (58, 62, 76)
        cv2.rectangle(frame, (bx, by), (bx + 23, by + 7), box_col, -1)

    # 4. Panel Bawah: Panduan Ringkas
    draw_rounded_card(frame, 14, h - 54, w - 14, h - 12, radius=10, alpha=0.72)
    line1 = "Kanan: 0=C 1=D 2=E 3=F 4=G 5=A Rock=B  |  Kiri: 0=Maj 1=m 2=# 3=#m 4+=7"
    line2 = "[Panah Atas/Bawah] Geser Oktaf   |   [Q / ESC] Keluar"
    cv2.putText(frame, line1, (26, h - 35), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (228, 232, 240), 1, cv2.LINE_AA)
    cv2.putText(frame, line2, (26, h - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (150, 158, 175), 1, cv2.LINE_AA)


# ==========================================
# 5. PROGRAM UTAMA
# ==========================================
def main():
    pygame.mixer.pre_init(SAMPLE_RATE, -16, 2, 512)
    pygame.mixer.init()
    pygame.mixer.set_num_channels(2)

    octave_shift = 0
    chord_sounds = load_sound_bank(octave_shift)
    voice = OrganVoiceController()

    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.75, min_tracking_confidence=0.75)

    cap = cv2.VideoCapture(0)
    current_chord = ""
    pending_chord = ""
    pending_count = 0
    empty_count = 0
    trigger_time = 0.0
    vignette_mask = None

    print("[INFO] Kamera siap! Tahan gestur tangan untuk sustain, turunkan tangan untuk berhenti.")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        if vignette_mask is None:
            vignette_mask = create_vignette_mask(h, w)

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb_frame)

        # Terapkan vignette studio lembut agar HUD lebih kontras
        frame = (frame.astype(np.float32) * vignette_mask).astype(np.uint8)

        right_note = None
        left_fingers = 0
        right_palm = None

        # Deteksi tangan terlebih dahulu agar warna kerangka mengikuti mode aktif
        detected_hands = []
        if results.multi_hand_landmarks and results.multi_handedness:
            for hand_lm, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
                label = handedness.classification[0].label
                detected_hands.append((hand_lm, label))
                if label == "Right":
                    right_note = get_right_hand_note(hand_lm)
                elif label == "Left":
                    left_fingers = count_left_fingers(hand_lm)

        _, active_accent = LEFT_HAND_MODES[min(left_fingers, 4)]

        for hand_lm, label in detected_hands:
            col = active_accent if label == "Right" else (110, 190, 255)
            palm = draw_styled_hand(frame, hand_lm, col)
            if label == "Right":
                right_palm = palm

        detected_chord = build_chord_name(right_note, left_fingers)

        if detected_chord:
            empty_count = 0
            if detected_chord == pending_chord:
                pending_count += 1
            else:
                pending_chord = detected_chord
                pending_count = 1

            if pending_count >= DEBOUNCE_LIMIT and pending_chord != current_chord:
                current_chord = pending_chord
                trigger_time = time.time()
                print(f"[SUSTAIN] {current_chord} (Oktaf: {octave_shift:+d})")
                voice.play_chord(chord_sounds[current_chord])
        else:
            pending_chord = ""
            pending_count = 0
            empty_count += 1

            if current_chord and empty_count >= RELEASE_LIMIT:
                print("[STOP] Sustain dilepas")
                voice.stop_all(fade_ms=70)
                current_chord = ""

        # Efek cincin pulse halus di telapak tangan kanan saat chord baru dipicu
        elapsed = time.time() - trigger_time
        if current_chord and right_palm and elapsed < 0.4:
            prog = elapsed / 0.4
            radius = int(14 + prog * 46)
            pulse_col = tuple(int(c * (1.0 - prog)) for c in active_accent)
            cv2.circle(frame, right_palm, radius, pulse_col, 2, cv2.LINE_AA)

        draw_ui(frame, current_chord, left_fingers, octave_shift)
        cv2.imshow("Virtual Organ Gesture Player", frame)

        key = cv2.waitKeyEx(1)
        ascii_key = key & 0xFF

        if ascii_key == ord("q") or ascii_key == 27:
            break
        elif key in (2490368, 65362, 82) or ascii_key in (ord("+"), ord("=")):
            if octave_shift < 2:
                octave_shift += 1
                chord_sounds = load_sound_bank(octave_shift)
                if current_chord:
                    voice.play_chord(chord_sounds[current_chord])
        elif key in (2621440, 65364, 84) or ascii_key == ord("-"):
            if octave_shift > -2:
                octave_shift -= 1
                chord_sounds = load_sound_bank(octave_shift)
                if current_chord:
                    voice.play_chord(chord_sounds[current_chord])

    voice.stop_all(fade_ms=30)
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()