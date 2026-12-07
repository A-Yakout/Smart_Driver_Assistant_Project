import numpy as np, torch
from transformers import CLIPModel, CLIPProcessor

M = "openai/clip-vit-base-patch32"
model = CLIPModel.from_pretrained(M).eval()
proc = CLIPProcessor.from_pretrained(M)
prompts = ["car accident on road", "normal traffic", "cars stopped at traffic lights"]
with torch.no_grad():
    t = proc(text=prompts, return_tensors="pt", padding=True)
    out = model.text_model(**t).pooler_output
    te = torch.nn.functional.normalize(model.text_projection(out), dim=-1).numpy()
    scale = float(model.logit_scale.exp())
np.savez("clip_text.npz", text=te, scale=scale)
print("scale:", scale)