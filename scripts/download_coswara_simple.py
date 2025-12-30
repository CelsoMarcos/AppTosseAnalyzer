from datasets import load_dataset
from pathlib import Path
import soundfile as sf
import os

print("📥 Baixando Coswara (tosse real)")

# usa um split (por ex. 'train' ou 'test') conforme a versão que já estiveres a usar
ds = load_dataset("DynamiCSuperb/Coswara", split="test")

base_out = Path("data_raw") / "coswara"
out_normal = base_out / "normal"
out_disease = base_out / "disease"
out_normal.mkdir(parents=True, exist_ok=True)
out_disease.mkdir(parents=True, exist_ok=True)

count_normal, count_disease = 0, 0

for i, example in enumerate(ds):
    cough = example["cough"]
    if cough is None:
        continue

    # rótulo: covid_status == 'positive' → doença, senão normal
    covid_status = example["covid_status"]
    label = "disease" if covid_status == "positive" else "normal"

    audio_array = cough["array"]
    sr = cough["sampling_rate"]

    if label == "normal":
        out_path = out_normal / f"coswara_{i:05d}.wav"
        count_normal += 1
    else:
        out_path = out_disease / f"coswara_{i:05d}.wav"
        count_disease += 1

    sf.write(out_path, audio_array, sr)
    print(f"✅ {i}: {label} → {out_path}  (N={count_normal}, D={count_disease})")

    if i > 200:  # limite para teste, podes aumentar depois
        break

print("🎯 Coswara salvo em data_raw/coswara/normal e data_raw/coswara/disease")
