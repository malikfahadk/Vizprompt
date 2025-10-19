# ============================================
# 🚀 VIZPROMPT — CLIP EDITION (VS CODE VERSION)
# ============================================

import torch
import open_clip
from PIL import Image
import numpy as np
import gradio as gr

# ------------------------------
# 🧠 Load CLIP Model (High Accuracy)
# ------------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"
model_name = "ViT-H-14"
pretrained = "laion2b_s32b_b79k"
model, _, preprocess = open_clip.create_model_and_transforms(
    model_name, pretrained=pretrained
)
tokenizer = open_clip.get_tokenizer(model_name)
model.eval().to(device)
print(f"✅ CLIP model ready ({model_name} on {device})")

# ------------------------------
# 🧩 Prompt Banks
# ------------------------------
style_bank = [
    "cinematic lighting", "ultra-realistic", "hdr", "vibrant colors",
    "soft shadows", "studio lighting", "35mm lens", "depth of field",
    "youtube thumbnail style", "high contrast", "dramatic lighting",
    "neon lights", "golden hour", "macro lens", "wide angle"
]

tag_bank = [
    "microphone", "camera", "desk", "computer", "man", "woman",
    "studio", "background lights", "vlog setup", "portrait", "smiling",
    "dark theme", "colorful lights", "gaming chair", "headset", "broadcast"
]

text_bank = [
    "a cinematic photo of a person in a studio",
    "a studio portrait photo of a man or woman",
    "a person recording a video with professional lighting",
    "a colorful neon lighting scene of a creative space",
    "a man in front of a microphone in a broadcast setup",
    "a woman smiling for a youtube thumbnail photo",
    "a cinematic youtube thumbnail photo with dynamic lighting"
]

# ------------------------------
# ⚙️ Helper Functions
# ------------------------------
def rank_clip_terms(image_features, term_list, top_k=5):
    """Ranks style/tag terms based on similarity."""
    text_tokens = tokenizer(term_list).to(device)
    with torch.no_grad():
        text_feats = model.encode_text(text_tokens)
        text_feats /= text_feats.norm(dim=-1, keepdim=True)
        sims = (100.0 * image_features @ text_feats.T).softmax(dim=-1)
    top_indices = sims[0].topk(top_k).indices.tolist()
    return [term_list[i] for i in top_indices]

def fuse_prompt(caption, styles, tags):
    """Fuse caption + styles + tags into one coherent AI prompt."""
    style_str = ", ".join(styles)
    tag_str = ", ".join(tags)
    return (
        f"{caption}, {style_str}, featuring {tag_str}, "
        f"photorealistic, 16:9 aspect ratio, masterpiece composition"
    )

def analyze_image(image):
    """Core logic: Extract caption, styles, and tags."""
    if image is None:
        return "Please upload an image!", "", "", ""

    img_tensor = preprocess(image).unsqueeze(0).to(device)
    with torch.no_grad():
        image_features = model.encode_image(img_tensor)
        image_features /= image_features.norm(dim=-1, keepdim=True)

    # Caption
    text_tokens = tokenizer(text_bank).to(device)
    with torch.no_grad():
        text_feats = model.encode_text(text_tokens)
        text_feats /= text_feats.norm(dim=-1, keepdim=True)
        sims = (100.0 * image_features @ text_feats.T).softmax(dim=-1)
    caption = text_bank[sims[0].argmax().item()]

    # Styles + Tags
    top_styles = rank_clip_terms(image_features, style_bank, top_k=5)
    top_tags = rank_clip_terms(image_features, tag_bank, top_k=7)

    final_prompt = fuse_prompt(caption, top_styles, top_tags)
    return caption, ", ".join(top_styles), ", ".join(top_tags), final_prompt

# ------------------------------
# 🎨 Gradio UI
# ------------------------------
def main():
    with gr.Blocks(theme=gr.themes.Soft()) as app:
        gr.Markdown("## 🎯 VIZPROMPT — CLIP EDITION (Desktop Enhanced)\nUpload an image to generate a precise AI prompt.")

        with gr.Row():
            with gr.Column(scale=1):
                image_input = gr.Image(type="pil", label="Upload Image", image_mode="RGB")
                analyze_btn = gr.Button("✨ Generate Prompt")

            with gr.Column(scale=2):
                caption_output = gr.Textbox(label="🧠 CLIP Caption")
                style_output = gr.Textbox(label="🎨 Top Styles")
                tag_output = gr.Textbox(label="🏷️ Top Tags")
                final_prompt_output = gr.Textbox(label="🧩 Final AI Prompt")

        analyze_btn.click(
            fn=analyze_image,
            inputs=image_input,
            outputs=[caption_output, style_output, tag_output, final_prompt_output],
        )

    app.launch(server_name="0.0.0.0", server_port=7860, debug=True)

if __name__ == "__main__":
    main()
