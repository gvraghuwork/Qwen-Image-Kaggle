# ================================================================
# Qwen-Image: Dual-GPU Inference on Kaggle 2x T4 (16 GB each)
#       Created by : Raghavendra Prasad G.V
#               Date : 28-Feb-2026        
#           Licensed under Apache-2.0 license
# GPU 1 (cuda:1) → Text Encoder
# GPU 0 (cuda:0) → Transformer (denoising, output_type="latent")
# GPU 1 (cuda:1) → VAE (decode)
#
# The model size typically 57GB with no quantization. 
# in 4-bit mode it requires 16.7GB, single GPU with 16GB RAM not 
# suppored. so need to use two GPUs.  
# INSTALL:
#   !pip install -q "git+https://github.com/huggingface/diffusers"
#   !pip install -q transformers accelerate bitsandbytes sentencepiece
# ================================================================

import torch
import gradio as gr
from diffusers import (
    QwenImagePipeline,
    AutoencoderKLQwenImage,
    PipelineQuantizationConfig,
)

assert torch.cuda.device_count() >= 2, "Need 2 GPUs"
for i in range(2):
    p = torch.cuda.get_device_properties(i)
    print(f"GPU {i}: {p.name}  {p.total_memory/1e9:.1f} GB")

MODEL_ID     = "Qwen/Qwen-Image"
ENC_DEVICE   = "cuda:1"
TRANS_DEVICE = "cuda:0"
VAE_DEVICE   = "cuda:1"

NF4_CONFIG = {
    "load_in_4bit": True,
    "bnb_4bit_quant_type": "nf4",
    "bnb_4bit_compute_dtype": torch.bfloat16,
    "bnb_4bit_use_double_quant": True,
}

# ================================================================
# Load Models into memory
# for Kaggle GPU T4 x 2 provides two GPUs with 16GB RAM each.
# if we want load some model into GPU1 the kaggle first loads
# model into GPU 0 and then swap into GPU1. so, first load encoder 
# and vae onto GPU1 then load transformer onto GPU 0.  if first
# transformer is loaded CUDA out of memory will be triggered as already 
# GPU holds 11GB for transformer, even the model is tried to load into GPU1
# ================================================================
# STEP 1 — Text encoder on GPU 1
# ================================================================
print(f"\n[1/3] Loading text encoder → {ENC_DEVICE}")

encoder_pipe = QwenImagePipeline.from_pretrained(
    MODEL_ID,
    transformer=None,
    vae=None,
    torch_dtype=torch.bfloat16,
    quantization_config=PipelineQuantizationConfig(
        quant_backend="bitsandbytes_4bit",
        quant_kwargs=NF4_CONFIG,
        components_to_quantize=["text_encoder"],
    ),
).to(ENC_DEVICE)

# ================================================================
# STEP 2 — Load VAE on GPU 1
# ================================================================
print(f"\n[2/3] Loading VAE → {VAE_DEVICE} ")

vae_pipe = QwenImagePipeline.from_pretrained(
            MODEL_ID,
            text_encoder=None,
            tokenizer=None,
            #vae=None,                   # no VAE on GPU 0
            transformer=None,
            torch_dtype=torch.bfloat16,
           ).to(VAE_DEVICE) 

print(f"  GPU 1 used: {torch.cuda.memory_allocated(1)/1e9:.2f} GB")


# ================================================================
# STEP 3 — Transformer on GPU 0 (no VAE), output_type="latent"
# ================================================================
print(f"\n[3/3] Loading transformer → {TRANS_DEVICE}")

trans_pipe = QwenImagePipeline.from_pretrained(
    MODEL_ID,
    text_encoder=None,
    tokenizer=None,
    vae=None,                   # no VAE on GPU 0
    torch_dtype=torch.bfloat16,
    quantization_config=PipelineQuantizationConfig(
        quant_backend="bitsandbytes_4bit",
        quant_kwargs={
            **NF4_CONFIG,
            "llm_int8_skip_modules": ["img_in", "proj_out", "norm_out"],
        },
        components_to_quantize=["transformer"],
    ),
).to(TRANS_DEVICE)

print(f"  GPU 0 used: {torch.cuda.memory_allocated(0)/1e9:.2f} GB")


# ================================================================
# Function to generate Image
# ================================================================
def QwenImageGen(prompt,neg_prompt,width,height,numofSteps,guidance,seed):    
    print(f"\n[1/3] Encoding prompts ...")
    # ================================================================
    # STEP 1 — Encode prompts on GPU 1
    # ================================================================
    print(f"\n[1/3] Encoding prompts ...")
    with torch.inference_mode():
        prompt_embeds, prompt_embeds_mask = encoder_pipe.encode_prompt(prompt=prompt)
        neg_embeds, neg_embeds_mask       = encoder_pipe.encode_prompt(prompt=neg_prompt)
    
    print(f"  prompt_embeds: {prompt_embeds.shape}  dtype={prompt_embeds.dtype}")

    trans_pipe.maybe_free_model_hooks()         

    # ================================================================
    # STEP 2 — Denoising the Image from prompt embeds and get latents
    # ================================================================

    print(f"\n[2/3] Denoising on {TRANS_DEVICE} ...")
    generator = torch.Generator(device=TRANS_DEVICE).manual_seed(seed)

    with torch.inference_mode():
        latents = trans_pipe(
            prompt_embeds=prompt_embeds.to(TRANS_DEVICE),
            prompt_embeds_mask=prompt_embeds_mask.to(TRANS_DEVICE),
            negative_prompt_embeds=neg_embeds.to(TRANS_DEVICE),
            negative_prompt_embeds_mask=neg_embeds_mask.to(TRANS_DEVICE),
            width=width,
            height=height,
            num_inference_steps=numofSteps,
            true_cfg_scale=guidance,
            generator=generator,
            output_type="latent",
        ).images   # packed latent tensor [B, seq, C]

    print(f"  raw latents: {latents.shape}  dtype={latents.dtype}")

    encoder_pipe.maybe_free_model_hooks()
    trans_pipe.maybe_free_model_hooks()

    # ================================================================
    # STEP 3 — Decode the Image from latents
    # The denoising and decoding share several tensors and should be 
    # ideally on same GPU,  due to VRAM constraints loaded onto two GPUs
    # all necessary tensors are copied on GPU1 from GPU0 before to decode
    # The code is created referenced from QwenImagePipeline.
    # ================================================================
    print(f"\n[3/3] Decoding image on {VAE_DEVICE} ...")
    latents_vae = latents.to(VAE_DEVICE)
    latents_unpack = vae_pipe._unpack_latents(latents=latents_vae, height=height, width=width, vae_scale_factor=vae_pipe.vae_scale_factor)
    latents_unpack = latents_unpack.to(vae_pipe.vae.dtype)
    latents_mean = (torch.tensor(vae_pipe.vae.config.latents_mean)
                    .view(1, vae_pipe.vae.config.z_dim, 1, 1, 1)
                    .to(latents_unpack.device, latents_unpack.dtype)
                    )
    latents_std = 1.0 / torch.tensor(vae_pipe.vae.config.latents_std).view(1, vae_pipe.vae.config.z_dim, 1, 1, 1).to(latents_unpack.device, latents_unpack.dtype)

    latents_unpack = latents_unpack / latents_std + latents_mean
    with torch.inference_mode():
        decoded = vae_pipe.vae.decode(latents_unpack, return_dict=False)[0][:, :, 0]

    images = vae_pipe.image_processor.postprocess(decoded.detach(), output_type="pil")
    image  = images[0]

    vae_pipe.maybe_free_model_hooks()

    print(f"  GPU 0 peak: {torch.cuda.max_memory_allocated(0)/1e9:.2f} GB")
    print(f"  GPU 1 peak: {torch.cuda.max_memory_allocated(1)/1e9:.2f} GB")

    return image
# ================================================================
# Create UI using gradio which can be accessed inline as well as in browser
# ================================================================
with gr.Blocks() as demo:
    gr.Markdown("Enter prompt to create an image")
    with gr.Row():
        prmpt = gr.Textbox(label="Enter Prompt below")
        negprmpt = gr.Textbox(label="Enter Negative Prompt below")
    with gr.Row():
        width = gr.Slider(label="Width",minimum=128,maximum=1024,step=32)
        height = gr.Slider(label="Width",minimum=128,maximum=1024,step=32)
    with gr.Row():
        guide_s = gr.Slider(label="Guidance Scale",minimum=1,maximum=10)
        numof_Steps = gr.Slider(label="Number of Steps",minimum=1,maximum=200,step=1)
        seed = gr.Slider(label="Manual Seed",minimum=1,maximum=200,step=1)
    with gr.Row():    
        btn = gr.Button("Submit")
    out = gr.Image()
    btn.click(fn=QwenImageGen,inputs=[prmpt,negprmpt,width,height,numof_Steps,guide_s,seed],outputs=out)

demo.launch(share=True)
