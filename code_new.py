import gradio as gr
import numpy as np
from PIL import Image, ImageOps
from transformers import pipeline

# Load a pre-trained MNIST digit classifier from Hugging Face
classifier = pipeline("image-classification", model="farleyknight-org-username/vit-base-mnist")

def predict_digit(sketch):
    if sketch is None or sketch["composite"] is None:
        return {}
    
    # Extract the drawn image and convert to grayscale
    img = Image.fromarray(sketch["composite"]).convert("L")
    
    # MNIST expects white digits on a black background; Gradio draws black on white
    img = ImageOps.invert(img)
    img = img.resize((28, 28))
    
    # Run inference and return top 3 probabilities
    results = classifier(img)
    return {res["label"]: res["score"] for res in results[:3]}

# Create a web UI with a drawing pad
demo = gr.Interface(
    fn=predict_digit,
    inputs=gr.Sketchpad(type="numpy", label="Draw a digit (0–9)"),
    outputs=gr.Label(num_top_classes=3, label="Predicted Digit"),
    title="Handwritten Digit Recognizer"
)

demo.launch(share=True)