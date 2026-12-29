import argparse
import os
import shutil
import subprocess
import sys
import torch
import torch.nn.functional as F
from PIL import Image
from huggingface_hub import hf_hub_download

REPO_ID = "Davit22419/tinyclip-distilled"
CKPT_FILENAME = "tinyclip_distilled.pt"
CREAM_COMMIT = "4a13c4091e78f9abd2160e7e01c02e48c1cf8fb9"


def ensure_tinyclip_src(cache_dir="./.tinyclip_cache"):
    cream_dir = os.path.join(cache_dir, "Cream")
    tiny_src = os.path.join(cream_dir, "TinyCLIP", "src")
    if not os.path.isdir(tiny_src):
        os.makedirs(cache_dir, exist_ok=True)
        shutil.rmtree(cream_dir, ignore_errors=True)
        git = ["git", "-C", cream_dir]
        subprocess.check_call(["git", "init", "-q", cream_dir])
        subprocess.check_call(git + ["remote", "add", "origin", "https://github.com/microsoft/Cream"])
        subprocess.check_call(git + ["sparse-checkout", "set", "TinyCLIP"])
        subprocess.check_call(git + ["fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", CREAM_COMMIT])
        subprocess.check_call(git + ["checkout", "-q", "FETCH_HEAD"])
    if tiny_src not in sys.path:
        sys.path.insert(0, tiny_src)
    import open_clip
    return open_clip


def load_model(device):
    open_clip = ensure_tinyclip_src()
    ckpt_path = hf_hub_download(repo_id=REPO_ID, filename=CKPT_FILENAME)
    model = open_clip.create_model("TinyCLIP-ViT-8M-16-Text-3M")
    state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model = model.to(device).eval()

    preprocess = open_clip.image_transform(
        224,
        is_train=False,
        mean=open_clip.OPENAI_DATASET_MEAN,
        std=open_clip.OPENAI_DATASET_STD,
    )
    return model, preprocess, open_clip.tokenize


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description="Run inference with distilled TinyCLIP ViT-8M/16")
    parser.add_argument("--image", required=True, help="Path to an image file")
    parser.add_argument("--texts", nargs="+", required=True, help="List of candidate captions/texts")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    model, preprocess, tokenize = load_model(device)

    image = preprocess(Image.open(args.image).convert("RGB")).unsqueeze(0).to(device)
    tokens = tokenize(args.texts).to(device)

    img_feat = F.normalize(model.encode_image(image).float(), dim=-1)
    txt_feat = F.normalize(model.encode_text(tokens).float(), dim=-1)

    logits = (model.logit_scale.exp() * (img_feat @ txt_feat.T)).squeeze(0)
    probs = logits.softmax(dim=-1).cpu().tolist()
    sims = (img_feat @ txt_feat.T).squeeze(0).cpu().tolist()

    print(f"\nResults on {device}:")
    for text, prob, sim in sorted(zip(args.texts, probs, sims), key=lambda x: -x[1]):
        print(f"  {prob * 100:5.1f}%  (cos={sim:.3f})  |  {text}")


if __name__ == "__main__":
    main()
