import librosa
import numpy as np
from pathlib import Path

SAMPLE_RATE = 16000
DURATION = 3.0
N_MELS = 128

def preprocess_cough_audio(file_path):
    audio, _ = librosa.load(file_path, sr=SAMPLE_RATE, mono=True)

    target_len = int(DURATION * SAMPLE_RATE)
    if len(audio) > target_len:
        audio = audio[:target_len]
    else:
        audio = np.pad(audio, (0, target_len - len(audio)))

    audio = audio / (np.max(np.abs(audio)) + 1e-6)

    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=SAMPLE_RATE,
        n_fft=1024,
        hop_length=512,
        n_mels=N_MELS,
        fmax=8000,
    )
    log_mel = librosa.power_to_db(mel, ref=np.max)
    log_mel = (log_mel - log_mel.mean()) / (log_mel.std() + 1e-6)

    return log_mel

def batch_process_real(input_root="data_raw/real", output_root="data_npy/real"):
    input_root = Path(input_root)
    output_root = Path(output_root)

    classes = ["normal", "bronquite", "pneumonia"]

    for cls in classes:
        in_dir = input_root / cls
        out_dir = output_root / cls
        out_dir.mkdir(parents=True, exist_ok=True)

        for wav_file in in_dir.glob("*.wav"):
            spec = preprocess_cough_audio(str(wav_file))
            np.save(out_dir / f"{wav_file.stem}.npy", spec)
            print(f"✅ {cls}: {wav_file.name} → {wav_file.stem}.npy")

if __name__ == "__main__":
    batch_process_real()
    print("🎯 Spectrogramas reais salvos em data_npy/real/")
