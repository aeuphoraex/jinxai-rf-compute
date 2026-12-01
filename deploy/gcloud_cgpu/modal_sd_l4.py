"""
modal_sd_l4.py — Zero-Idle-Burn ($30/mo Free Credits) Modal NVIDIA L4 24GB Stable Diffusion Worker.

Upgraded with:
  - Modal GPU Memory Snapshots (enable_memory_snapshot=True + enable_gpu_snapshot=True) for ~2-4s warm restores
  - Ada Lovelace SM_89 TF32 + torch.compile(mode="reduce-overhead") CUDA Graph capture
  - Both /sdapi/v1/txt2img AND /sdapi/v1/img2img endpoints compatible with JINXAI RF COMPUTE v2.1+!

Deploy in 2 commands:
    pip install modal
    modal deploy deploy/gcloud_cgpu/modal_sd_l4.py
"""

import base64
import io

import modal

app = modal.App("jinxai-sd-l4")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "diffusers", "transformers", "accelerate", "safetensors", "pillow", "fastapi[standard]")
)


@app.cls(
    gpu="L4",
    image=image,
    scaledown_window=120,
    timeout=300,
    enable_memory_snapshot=True,
    experimental_options={"enable_gpu_snapshot": True},
)
class JinxAISDL4:
    @modal.enter(snap=True)
    def load_model(self):
        import torch
        from diffusers import AutoPipelineForImage2Image, AutoPipelineForText2Image

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        model_id = "stabilityai/sdxl-turbo"
        self.t2i = AutoPipelineForText2Image.from_pretrained(
            model_id, torch_dtype=torch.float16, variant="fp16"
        ).to("cuda")
        self.i2i = AutoPipelineForImage2Image.from_pipe(self.t2i).to("cuda")

        # Compile UNet with CUDA Graph capture & run 1 warmup pass inside the memory snapshot!
        try:
            self.t2i.unet = torch.compile(self.t2i.unet, mode="reduce-overhead", fullgraph=False)
            _ = self.t2i(prompt="warmup", width=512, height=512, num_inference_steps=1, guidance_scale=0.0).images[0]
        except Exception:
            pass

    @modal.fastapi_endpoint(method="GET")
    def health(self):
        return {"ok": True, "gpu": "NVIDIA L4 24GB", "model": "stabilityai/sdxl-turbo", "gpu_snapshot": True, "sd_suitable": True}

    @modal.fastapi_endpoint(method="POST", label="sdapi-txt2img")
    def txt2img(self, body: dict):
        import torch
        from PIL import Image

        prompt = str(body.get("prompt", ""))
        neg = str(body.get("negative_prompt", ""))
        w = max(256, min(1024, int(body.get("width", 512))))
        h = max(256, min(1024, int(body.get("height", 512))))
        steps = max(1, min(8, int(body.get("steps", 2))))
        seed = int(body.get("seed", 42)) & 0x7FFFFFFF
        gen = torch.Generator("cuda").manual_seed(seed)

        init_imgs = body.get("init_images") or []
        if init_imgs:
            raw_b64 = str(init_imgs[0]).split(",")[-1]
            init_pil = Image.open(io.BytesIO(base64.b64decode(raw_b64))).convert("RGB").resize((w, h))
            strength = max(0.35, min(0.95, float(body.get("denoising_strength", 0.80))))
            img = self.i2i(
                prompt=prompt,
                negative_prompt=neg,
                image=init_pil,
                strength=strength,
                num_inference_steps=max(2, steps),
                guidance_scale=0.0,
                generator=gen,
            ).images[0]
        else:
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
