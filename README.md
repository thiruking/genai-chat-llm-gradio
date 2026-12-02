## Development and Deployment of a 'Chat with LLM' Application Using the Gradio Blocks Framework

**Name:** THIRUMALAI K  
**Reg No:** 212224240176  

### AIM:
To design and deploy a "Chat with LLM" application by leveraging the Gradio UI framework to create an interactive interface for seamless user interaction with a large language model.

### PROBLEM STATEMENT:
Interacting with Large Language Models (LLMs) solely through command-line scripts or raw API calls is inconvenient for end users and makes parameter tuning (such as controlling output token length) difficult. There is a need for an interactive web application that accepts natural-language prompts, lets users adjust generation length dynamically, and displays the LLM's generated response in real time.

### DESIGN STEPS:

#### STEP 1: Environment Setup and Authentication
Install the required libraries (`gradio`, `transformers`, `torch`) and import `AutoTokenizer`, `AutoModelForCausalLM`, `gradio`, and `getpass`. Prompt securely for the Hugging Face API token (`hf_api_key`) using `getpass()` so credentials remain masked.

#### STEP 2: LLM Loading and Text Generation Function
Load the pre-trained `Qwen/Qwen2.5-0.5B-Instruct` tokenizer and causal language model using the Hugging Face token. Implement `generate(input, slider)` to tokenize the user prompt, run `model.generate()` with `max_new_tokens=int(slider)` and sampling (`temperature=0.7`), and decode only the newly generated tokens.

#### STEP 3: Gradio Interface Construction and Deployment
Close any previously running Gradio server with `gr.close_all()`, build a `gr.Interface` containing a `Prompt` textbox, a `Max new tokens` slider (`1` to `1024`, default `20`), and a `Completion` output textbox with sample prompts (`examples`), then launch the web app using `demo.launch(share=True)`.

### PROGRAM:

```python
import os
import torch
import gradio as gr
from getpass import getpass
from transformers import AutoTokenizer, AutoModelForCausalLM

# Step 1: Securely read Hugging Face API key
hf_api_key = getpass("Enter HF API Key: ")

# Step 2: Load tokenizer and causal language model
model_id = "Qwen/Qwen2.5-0.5B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_id, token=hf_api_key)
model = AutoModelForCausalLM.from_pretrained(model_id, token=hf_api_key)
print("Model loaded!")


# Step 3: Define text generation function
def generate(input, slider):
    inputs = tokenizer(input, return_tensors="pt")
    outputs = model.generate(
        **inputs,
        max_new_tokens=int(slider),
        do_sample=True,
        temperature=0.7
    )
    return tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[1]:],
        skip_special_tokens=True
    )


# Step 4: Build and launch Gradio interface
gr.close_all()
demo = gr.Interface(
    fn=generate,
    inputs=[
        gr.Textbox(label="Prompt"),
        gr.Slider(label="Max new tokens", value=20, maximum=1024, minimum=1)
    ],
    outputs=[gr.Textbox(label="Completion")],
    title="Text Generation with Gradio",
    examples=[
        ["Explain Artificial Intelligence in one sentence."],
        ["Write a short poem about coding."]
    ]
)

demo.launch(share=True)
```

### OUTPUT:

**Model Initialization Output:**
```text
Enter HF API Key: ··········
Model loaded!
```

**Gradio Launch Output:**
```text
Colab notebook detected. To show errors in colab notebook, set debug=True in launch()
* Running on public URL: https://a08ef5defe203b828f.gradio.live
```
- Entered prompts in the **Prompt** textbox, adjusted **Max new tokens** with the slider, and received generated LLM completions in the **Completion** textbox.

### RESULT:
Thus, the Text Generation / Chat with LLM prototype using `Qwen/Qwen2.5-0.5B-Instruct` and the Gradio framework (`EX08.ipynb`) was successfully implemented, executed, and verified.
