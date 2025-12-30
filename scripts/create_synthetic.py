import numpy as np
import soundfile as sf
import os

SAMPLE_RATE = 16000   # 16 kHz
DURATION = 3.0        # 3 segundos
CLASSES = ["normal", "bronquite", "pneumonia"]

for cls in CLASSES:
    os.makedirs(f"data_raw/{cls}", exist_ok=True)

    for i in range(20):  # 20 exemplos por classe
        t = np.linspace(0, DURATION, int(SAMPLE_RATE * DURATION))

        if cls == "normal":
            audio = np.random.randn(len(t)) * 0.15
        elif cls == "bronquite":
            audio = np.sin(2 * np.pi * 150 * t) * 0.4 + np.random.randn(len(t)) * 0.1
        else:  # pneumonia
            audio = np.sin(2 * np.pi * 80 * t) * 0.6 + np.random.randn(len(t)) * 0.2

        sf.write(f"data_raw/{cls}/sample_{i:03d}.wav", audio, SAMPLE_RATE)
        print(f"✅ {cls}/sample_{i:03d}.wav")

print("🎯 Dataset sintético criado em data_raw/")
