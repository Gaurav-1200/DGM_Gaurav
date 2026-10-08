# File for checking individual operation separately before integrating in code.

from datasets import load_dataset, Audio
import numpy as np, torch, soundfile as sf
from vocos import Vocos
from transformers import AutoFeatureExtractor, WavLMModel

def loading_dataset_from_dir():
    DATA_DIR = "/group-volume/g.gaurav0/expresso/read"
    
    ds = load_dataset(
        "parquet",
        data_files={
            "train": f"{DATA_DIR}/train-*.parquet",
        },
        split="train",
    )
    
    ds = ds.cast_column("audio", Audio(decode=False))
    
    print(ds)

def reconstruction_from_mel24():
    m = np.load("/group-volume/g.gaurav0/expresso/data/cache/mel24/ex01_confused_00002.npy")
    print(m.shape, m.dtype, m.min(), m.max())   # expect (100, 258), float16, min ≈ -11.51
    
    vocos = Vocos.from_pretrained("charactr/vocos-mel-24khz")
    wav = vocos.decode(torch.from_numpy(m).float().unsqueeze(0))
    sf.write("copysynth.wav", wav.squeeze().numpy(), 24000)


def load_wavlm_model():
    device = "cuda" if torch.cuda.is_available() else "cpu" 
    processor = AutoFeatureExtractor.from_pretrained("/group-volume/g.gaurav0/wavlm-large")
    model = WavLMModel.from_pretrained("/group-volume/g.gaurav0/wavlm-large").to(device).eval()
    print(processor)
    print(model)


# load_wavlm_model()
# reconstruction_from_mel24()
# loading_dataset_from_dir()