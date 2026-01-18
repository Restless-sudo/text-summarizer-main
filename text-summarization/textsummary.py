# Import PyTorch library (used internally by Hugging Face models)
import torch

# Import Gradio for creating simple web apps / interfaces
import gradio as gr

# (Not needed here, can be removed) - was importing description from accelerate
from accelerate.commands.config.config import description

# Import Hugging Face pipeline (used for tasks like summarization, translation, etc.)
from transformers import pipeline

# Path of the locally downloaded model (DistilBART for summarization)
model_path = "../.venv/model/models--sshleifer--distilbart-cnn-12-6/snapshots/a4f8f3ea906ed274767e9906dbaede7531d660ff"

# Create a summarization pipeline
# "torch_dtype=torch.bfloat16" defines the tensor type, but since CPU is used,
# you can also remove/change it to avoid warnings.
text_summary = pipeline("summarization", model=model_path, torch_dtype=torch.bfloat16)

# Define a function that takes user input text and returns summarized text
def summary(input):
    output = text_summary(input)          # Pass input to summarizer
    return output[0]['summary_text']      # Return only the summary text part

# Close any previously running Gradio apps (avoids "address already in use" error)
gr.close_all()

# Create a Gradio interface
demo = gr.Interface(
    fn=summary,                           # Function to call when user submits input
    inputs=gr.Textbox(                    # Input field (textbox for user text)
        label="Input text to summarize",  # Label shown above the input box
        lines=6                           # Number of lines (height of textbox)
    ),
    outputs=gr.Textbox(                   # Output field (textbox for summary)
        label="Summarized text",          # Label shown above output box
        lines=4                           # Number of lines (height of output box)
    ),
    title="GEN AI Project: Text Summarization",  # Title shown on top of UI
    description="THIS APPLICATION WILL BE USED TO SUMMARIZE TEXT"  # Small description
)

# Launch the Gradio web app (opens on localhost, e.g., http://127.0.0.1:7860)
demo.launch()
