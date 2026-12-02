# Virtual Organ Gesture Player

Instrumen organ virtual berbasis *Computer Vision* yang memungkinkan pengguna memainkan **31 variasi chord secara *real-time*** melalui gestur dua tangan di depan *webcam*, tanpa memerlukan keyboard fisik atau MIDI *controller*.

## Identitas
- **Nama:** [Nama Lengkap Kamu]
- **NIM:** [NIM Kamu]
- **Kelas:** [Kelas Kamu]
- **Mata Kuliah:** [Nama Mata Kuliah]

## Fitur Utama
- **Deteksi Gestur Dua Tangan (*Rule-Based*):** Menggunakan *pre-trained model* MediaPipe Hands (21 titik *landmark* per tangan) dengan perbandingan koordinat geometris agar respons cepat dan ringan di CPU.
- **31 Variasi Chord:** Mendukung mode *Major*, *Minor (m)*, *Sharp (#)*, *Minor Sharp (#m)*, dan *Dominant 7th (7)* menggunakan pola teori musik triad (1–3–5) dan tetrad (1–3–5–♭7).
- **Sintesis Suara Organ (*Additive Synthesis*):** Suara organ dibangkitkan langsung secara matematis menggunakan NumPy (tumpukan gelombang sinus harmonik + efek *Leslie tremolo* 6 Hz) tanpa file audio eksternal.
- **Infinite Sustain & Transisi Bersih:** Menggunakan *crossfade loop* 50 ms dan kontrol 2 *channel* bergantian (`OrganVoiceController`) agar nada bertahan penuh selama gestur ditahan serta tidak bertabrakan saat berpindah chord.
- **Kontrol Oktaf *Real-Time*:** Pergeseran 5 tingkat oktaf (`-2` hingga `+2`) menggunakan rumus frekuensi $2^{\text{oktaf}}$.
- **Dashboard HUD Interaktif:** Menampilkan status *sustain*, nama chord aktif, 7 indikator nada (`C–B`), *live waveform*, *mini equalizer*, dan indikator oktaf.

## Struktur Proyek
- `face_hand_landmarks.py` — Skrip utama program (kamera, deteksi gestur, sintesis audio, dan HUD).
- `face_hand_landmarks_backup.py` — Salinan cadangan skrip utama.
- `landmark_index.py` — Skrip bantu pengecekan nomor indeks *landmark* tangan MediaPipe.
- `test_library.py` — Skrip uji instalasi *library* pendukung.
- `requirements.txt` — Daftar dependensi Python yang diperlukan.

## Cara Instalasi & Menjalankan Program

1. **Clone repository ini:**
   ```bash
   git clone [https://github.com/USERNAME_KAMU/virtual-organ-gesture-player.git](https://github.com/USERNAME_KAMU/virtual-organ-gesture-player.git)
   cd virtual-organ-gesture-player
   ```

2. **Buat dan aktifkan *virtual environment*:**
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   ```

3. **Instal *library* yang dibutuhkan:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Jalankan program utama:**
   ```bash
   python face_hand_landmarks.py
   ```

## Panduan Kontrol

### Tangan Kanan (Nada Dasar)
| Gestur / Jumlah Jari | Nada Dasar |
| :--- | :--- |
| 0 Jari (Mengepal) | **C** |
| 1 Jari | **D** |
| 2 Jari | **E** |
| 3 Jari | **F** |
| 4 Jari | **G** |
| 5 Jari | **A** |
| Pose *Rock* (Telunjuk + Kelingking) | **B** |

### Tangan Kiri (Jenis Chord)
| Jumlah Jari | Mode Chord | Contoh (pada C) |
| :--- | :--- | :--- |
| 0 Jari / Tidak diangkat | Major | `C` |
| 1 Jari | Minor | `Cm` |
| 2 Jari | Sharp | `C#` |
| 3 Jari | Minor Sharp | `C#m` |
| 4 atau 5 Jari | Dominant 7th | `C7` |

### Kontrol Keyboard
- **Panah Atas / `+`** : Naik 1 oktaf (maksimal `+2`)
- **Panah Bawah / `-`** : Turun 1 oktaf (minimal `-2`)
- **`Q` / `ESC`** : Keluar dari program