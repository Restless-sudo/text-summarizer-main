import torch
import gradio as gr
from diffusers import DiffusionPipeline

# Load pipeline once (not every call)
device = "cuda" if torch.cuda.is_available() else "cpu"
pipe = DiffusionPipeline.from_pretrained(
    "Qwen/Qwen-Image",
    torch_dtype=torch.float16 if device == "cuda" else torch.float32
)
pipe.to(device)

def image_generation(prompt):
    image = pipe(
        prompt,
        negative_prompt="blurred, ugly",
        height=512,
        width=512,
        guidance_scale=7.5  # normal value
    ).images[0]
    return image

# Gradio interface
demo = gr.Interface(
    fn=image_generation,
    inputs=gr.Textbox(label="Enter your prompt", lines=2),
    outputs="image",
    title="AI Image Generator",
    description="Generate images using Qwen/Qwen-Image with Hugging Face Diffusers"
)

demo.launch()
