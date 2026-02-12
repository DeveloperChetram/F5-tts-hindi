import sys
import os
sys.path.append(os.path.abspath("."))

import torch
import yaml
import soundfile as sf

from f5_tts.infer.utils_infer import load_model, load_vocoder, infer_process
from f5_tts.model.backbones.dit import DiT

from core.controls import TTSControls as CTRL
# import torch


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

CKPT_DIR = "ckpts/hindi"
MODEL_PATH = f"{CKPT_DIR}/model_2500000.safetensors"
CONFIG_PATH = f"{CKPT_DIR}/config.yaml"

# ------------------------
# Load Config
# ------------------------

def split_text(text, max_chars):
    sentences = text.split("।")
    batches = []
    current = ""

    for s in sentences:
        if len(current) + len(s) < max_chars:
            current += s + "।"
        else:
            batches.append(current.strip())
            current = s + "।"

    if current:
        batches.append(current.strip())

    return batches


with open(CONFIG_PATH, "r") as f:
    config = yaml.safe_load(f)

model_cfg = config["model"]["arch"]

# ------------------------
# Load Acoustic Model
# ------------------------

print("Loading acoustic model...")

model = load_model(
    model_cls=DiT,
    model_cfg=model_cfg,
    ckpt_path=MODEL_PATH,
    vocab_file=f"{CKPT_DIR}/vocab.txt",
    device=DEVICE
)

# ------------------------
# Load Vocoder
# ------------------------

print("Loading vocoder...")

vocoder = load_vocoder(
    vocoder_name="vocos",
    is_local=False,
    device=DEVICE
)

# ------------------------
# Generate
# ------------------------

text = "Namaste, aap kaise hain?"
ref_audio_path = "inputs/rajesh_sir.mp3"
ref_text = "वो AFIS का जो साइट है ना, उसमें जो अपने वीडियो साइफर के जो वीडियोस चल रहे हैं"
gen_text = "नमस्कार, यह एक परीक्षण ऑडियो है जिसमें आवाज़ की स्पष्टता, गति और भावनाओं को परखा जा रहा है। आज का दिन शांत है लेकिन मेरे भीतर सपनों की हलचल है, और मैं हर सुबह एक नए उद्देश्य के साथ उठता हूँ। मेरी आवाज़ में आत्मविश्वास है और शब्दों में सच्चाई, क्योंकि मैं मानता हूँ कि तकनीक और इंसान के बीच की दूरी अब कम होती जा रही है। क्या मशीन वास्तव में भावनाओं को समझ सकती है, और क्या एक कृत्रिम आवाज़ इंसानी एहसास जगा सकती है? ज़िंदगी आसान नहीं होती, पर हौसला रखने वाले कभी हार नहीं मानते, क्योंकि एक छोटा कदम भी बड़े बदलाव की शुरुआत बन सकता है। धन्यवाद।"

print("Generating...")

# audio,_,__ = infer_process(
#     ref_audio=ref_audio_path,
#     ref_text=ref_text,
#     gen_text=gen_text,
#     model_obj=model,
#     vocoder=vocoder,
#     device=DEVICE
# )

if CTRL.enable_batching:
    text_batches = split_text(gen_text, CTRL.max_text_chars)
else:
    text_batches = [gen_text]

all_audios = []

for batch in text_batches:
    print(f"Generating batch: {batch[:50]}...")

    audio, _, __ = infer_process(
        ref_audio=ref_audio_path,
        ref_text=ref_text,
        gen_text=batch,
        model_obj=model,
        vocoder=vocoder,
        device=DEVICE
    )

    all_audios.append(torch.tensor(audio))

    if len(all_audios) == 1:
     final_audio = all_audios[0]
else:
    final_audio = all_audios[0]

    for next_audio in all_audios[1:]:
        if CTRL.enable_crossfade:
            fade = CTRL.fade_samples
            fade_out = torch.linspace(1, 0, fade)
            fade_in = torch.linspace(0, 1, fade)

            final_audio[-fade:] *= fade_out
            next_audio[:fade] *= fade_in

            final_audio = torch.cat([final_audio[:-fade], next_audio], dim=0)
        else:
            final_audio = torch.cat([final_audio, next_audio], dim=0)



# sf.write("output.wav", audio, 24000)
sf.write("output.wav", final_audio.cpu().numpy(), 24000)

print("Saved output.wav")
