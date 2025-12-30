from datasets import load_dataset
import os
from pathlib import Path

print("📥 Baixando ICBHI Respiratory (bronquite/pneumonia pronto!)")

ds = load_dataset("superb/icbhi-respiratory-sound", trust_remote_code=True)

# Cria estrutura
for split in ['train', 'test']:
    os.makedirs(f"data/raw/icbhi/{split}/normal", exist_ok=True)
    os.makedirs(f"data/raw/icbhi/{split}/disease", exist_ok=True)
    
    for i, example in enumerate(ds[split]):
        label = 'disease' if example['labels'][0] != 'Normal' else 'normal'
        print(f"✅ {i}: {label} - {example['audio']['path']}")
        
        if i > 50: break  # Teste rápido
