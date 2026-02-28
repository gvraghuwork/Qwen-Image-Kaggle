# Qwen-Image: Dual-GPU Inference on Kaggle 2x T4
**Author:** Raghavendra Prasad G.V  
**Date:** 28-Feb-2026  
**License:** [Apache-2.0](https://www.apache.org)

## Project Background
Qwen-Image is a powerful diffusion model with a tightly coupled pipeline: **prompt → tokenizer → vector embeddings → denoising → VAE**. Running it on mid-range hardware is challenging due to this single pipeline design. While free cloud execution on Kaggle can be tricky, this notebook and Python code provide a streamlined method to run the model by partitioning its core components across multiple devices.

**This implementation is available as a standalone Python file within this repository**, optimized for both interactive notebooks and direct script execution.

# Steps to Run Code
## I. Run the code in Kaggle Notebook
1) Login on kaggle.
2) Load the Notebook in kaggle
3) Select accelerator as GPU T4x2
4) Run the first cell to load Model.
5) Run the Second cell to Start Gradio UI server.
6) copy and paste the public url in browser.
7) See the results.

## II. Run the Code in Python
1) Create python virtual environment.
2) install torch, diffusers, transformers, accelerate, bitsandbytes.
3) run the python script.


## Environment Specification
This project is engineered **specifically for the Kaggle environment**, targeting the **2x NVIDIA T4 (16 GB each)** hardware configuration. 

## Technical Implementation & GPU Splitting
The standard **QwenImagePipeline** has been modified and split across two GPUs to overcome the 16GB VRAM limit of a single T4. While the model typically requires **57GB** (unquantized) or **16.7GB** (4-bit), this implementation distributes the workload:

*   **GPU 1 (cuda:1):** Dedicated to the **Text Encoder** and **VAE (Decode)**.
*   **GPU 0 (cuda:0):** Dedicated to the **Transformer** (denoising, `output_type="latent"`).

### Critical Loading Logic
Due to the way Kaggle manages memory—staging models in GPU 0 before swapping to GPU 1—a specific sequence is enforced to avoid **CUDA Out of Memory (OOM)** errors:
1.  **Encoder & VAE** are loaded onto **GPU 1** first.
2.  **Transformer** is loaded onto **GPU 0** last.
*This sequence ensures that the 11GB Transformer doesn't block the staging area required for the other components.*

---

## Generation Pipeline (`QwenImageGen`)
The image generation process is divided into three distinct steps to manage VRAM and cross-device communication:

### STEP 1 — Encode Prompts (GPU 1)
Prompts are encoded on GPU 1 using `torch.inference_mode()`. This generates the `prompt_embeds` and `neg_embeds` required for the denoising process.

### STEP 2 — Denoising & Latent Generation (GPU 0)
Denoising is performed on `TRANS_DEVICE` (GPU 0). The pipeline takes the prompt embeddings and generates a packed latent tensor. Model hooks are managed via `maybe_free_model_hooks()` to ensure memory is released between stages.

### STEP 3 — Image Decoding (GPU 1)
The denoising and decoding stages share several tensors and should ideally be on the same GPU. However, due to VRAM constraints, they are loaded onto two GPUs. 
*   **Cross-GPU Transfer:** All necessary tensors (latents) are copied to GPU 1 from GPU 0 before decoding.
*   **VAE Decoding:** The latents are unpacked and decoded on `VAE_DEVICE` (GPU 1). 
*   **Reference:** This custom decoding logic is created based on the official `QwenImagePipeline` implementation.

---

## Interactive User Interface
A UI is created using **Gradio**, which can be accessed inline within the notebook or via a browser.

**Features:**
*   **Prompts:** Textboxes for both positive and negative prompts.
*   **Dimensions:** Sliders for Width and Height (128 to 1024, step 32).
*   **Settings:** Control over Guidance Scale, Inference Steps, and Manual Seed.
*   **Monitoring:** The UI prints real-time **GPU Peak Memory** usage for both GPU 0 and GPU 1 after each generation.

## Installation
```bash
!pip install -q "git+https://github.com"
!pip install -q transformers accelerate bitsandbytes sentencepiece