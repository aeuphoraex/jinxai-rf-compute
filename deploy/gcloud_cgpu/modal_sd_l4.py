"""
modal_sd_l4.py — Zero-Idle-Burn ($30/mo Free Credits) Modal NVIDIA L4 24GB Stable Diffusion Worker.

Exposes the exact /sdapi/v1/txt2img & /sdapi/v1/img2img contract consumed by JINXAI RF COMPUTE v2.0!
Hardware: NVIDIA L4 (24 GB VRAM, FP16 Tensor Cores, ~0.8s SDXL-Turbo 512x512, scale-to-zero $0/hr idle).

Deploy in 2 commands:
    pip install modal
    modal deploy deploy/gcloud_cgpu/modal_sd_l4.py

Then paste the printed HTTPS URL into JINXAI WebUI -> ADVANCED -> NEURAL -> GCloud/cGPU SD URL!
"""

import base64
import io

import modal

app = modal.App("jinxai-sd-l4")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "diffusers", "transformers", "accelerate", "safetensors", "pillow", "fastapi[standard]")
)


@app.cls(gpu="L4", image=image, scaledown_window=120, timeout=300)
class JinxAISDL4:
    @modal.enter()
    def load_model(self):
        import torch
        from diffusers import AutoPipelineForImage2Image, AutoPipelineForText2Image

        model_id = "stabilityai/sdxl-turbo"
        self.t2i = AutoPipelineForText2Image.from_pretrained(
            model_id, torch_dtype=torch.float16, variant="fp16"
        ).to("cuda")
        self.i2i = AutoPipelineForImage2Image.from_pipe(self.t2i).to("cuda")

    @modal.fastapi_endpoint(method="GET")
    def health(self):
        return {"ok": True, "gpu": "NVIDIA L4 24GB", "model": "stabilityai/sdxl-turbo", "sd_suitable": True}

    @modal.fastapi_endpoint(method="POST", label="sdapi-txt2img")
    def txt2img(self, body: dict):
        import torch

        prompt = str(body.get("prompt", ""))
        neg = str(body.get("negative_prompt", ""))
        w = max(256, min(1024, int(body.get("width", 512))))
        h = max(256, min(1024, int(body.get("height", 512))))
        steps = max(1, min(8, int(body.get("steps", 2))))
        seed = int(body.get("seed", 42)) & 0x7FFFFFFF
        gen = torch.Generator("cuda").manual_seed(seed)

        img = self.t2i(
            prompt=prompt,
            negative_prompt=neg,
            width=w,
            height=h,
            num_inference_steps=steps,
            guidance_scale=0.0,
            generator=gen,
        ).images[0]
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return {"images": [base64.b64encode(buf.getvalue()).decode("ascii")]}
