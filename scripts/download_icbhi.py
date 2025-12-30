from datasets import load_dataset
from pathlib import Path
import soundfile as sf

print("📥 Baixando ICBHI Respiratory (bronquite/pneumonia pronto!)")

# Carrega o dataset da ICBHI no Hugging Face
ds = load_dataset("DynamicSuperb/RespiratorySoundClassification_ICBHI2017")

# Mostra os splits disponíveis (deve aparecer só 'test')
print(ds)
print("Splits disponíveis:", list(ds.keys()))

# Vamos usar apenas o split 'test' (é o que existe)
for split in ["test"]:
    base_out = Path("data_raw") / split
    out_normal = base_out / "normal"
    out_disease = base_out / "disease"
    out_normal.mkdir(parents=True, exist_ok=True)
    out_disease.mkdir(parents=True, exist_ok=True)

    for i, example in enumerate(ds[split]):
        # rótulo binário: Normal vs doença
        label = "disease" if example["labels"][0] != "Normal" else "normal"

        # áudio em memória + taxa de amostragem
        audio_array = example["audio"]["array"]
        sr = example["audio"]["sampling_rate"]

        # caminho de saída
        if label == "normal":
            out_path = out_normal / f"{split}_{i:05d}.wav"
        else:
            out_path = out_disease / f"{split}_{i:05d}.wav"

        # grava WAV
        sf.write(out_path, audio_array, sr)
        print(f"✅ {i}: {label} → {out_path}")

        # limita para não baixar tudo enquanto testas
        if i > 50:
            break

print("🎯 Download ICBHI concluído (amostras salvas em data_raw/test/...)")
