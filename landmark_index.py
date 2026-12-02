import mediapipe as mp

# Mengambil daftar landmark tangan
mp_holistic = mp.solutions.holistic

# Menampilkan nama dan indeks setiap landmark
for landmark in mp_holistic.HandLandmark:
    print(landmark, landmark.value)

# Menampilkan indeks pergelangan tangan
print("Indeks wrist:", mp_holistic.HandLandmark.WRIST.value)