"""
modal_lora_trainer.py — JINXAI RF-AI COMPUTE SYSTEM Ephemeral Modal NVIDIA L4 (24 GB) LoRA Trainer.

POLICY: TRAINING ONLY (zero web endpoints, zero inference serving, $0 idle).
Spins up an ephemeral NVIDIA L4 GPU container on Modal for the duration of a single
SD 1.5 PEFT LoRA training run, caches base HF weights on a Modal Volume for fast
repeat starts, trains with the full arXiv acceleration stack (bf16 + Min-SNR-5 +
Logit-Normal t + LoRA+ 8x + optional B-LoRA), converts to Kohya-compatible
.safetensors, returns the LoRA bytes directly to local disk, and terminates cleanly.

Usage (invoked automatically by lora_studio.py for backend="modal_l4_lora"):
  python -m modal run jinxai_core/modal_lora_trainer.py ^
      --dataset-zip <path.zip> --output-path <out.safetensors> ^
      --trigger-word jinxai_style --rank 8 --steps 150 --lr 0.0001 --resolution 512
"""

from __future__ import annotations

import os
import pathlib
import sys
import time
import zipfile

import modal

APP_NAME = "jinxai-rf-lora-trainer-only"
CACHE_VOL_NAME = "jinxai-sd15-train-cache"

app = modal.App(APP_NAME)
cache_vol = modal.Volume.from_name(CACHE_VOL_NAME, create_if_missing=True)

train_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.5.1",
        "diffusers==0.31.0",
        "peft==0.13.2",
        "transformers==4.46.3",
        "accelerate==1.1.1",
        "safetensors==0.4.5",
        "pillow>=10.0.0",
        "huggingface_hub>=0.26.0",
    )
    .env({"HF_HOME": "/cache/hf", "PYTHONUNBUFFERED": "1"})
)


@app.function(
    image=train_image,
    gpu="L4",
    volumes={"/cache": cache_vol},
    timeout=1800,
)
def train_sd15_lora_on_l4(
    dataset_zip_bytes: bytes,
    trigger_word: str = "jinxai_style",
    rank: int = 8,
    alpha: int = 8,
    steps: int = 150,
    lr: float = 1e-4,
    resolution: int = 512,
    min_snr_gamma: float = 5.0,
    logit_normal: bool = True,
    loraplus_ratio: float = 8.0,
    blora: bool = False,
    base_model_id: str = "stable-diffusion-v1-5/stable-diffusion-v1-5",
) -> bytes:
    import io
    import math
    import random
    import tempfile

    import torch
    import torch.nn.functional as F
    from diffusers import DDPMScheduler, StableDiffusionPipeline
    from peft import LoraConfig
    from PIL import Image
    from safetensors.torch import save_file

    t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")
    dtype = torch.bfloat16

    print(f"[modal_l4] GPU: {torch.cuda.get_device_name(0)} | bf16+TF32 | TRAINING ONLY", flush=True)

    # 1. Extract active dataset zip (already filtered by active_manifest.json on host)
    work_dir = pathlib.Path(tempfile.mkdtemp(prefix="jinxai_modal_ds_"))
    with zipfile.ZipFile(io.BytesIO(dataset_zip_bytes), "r") as zf:
        zf.extractall(work_dir)

    img_exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
    samples = []
    for p in sorted(work_dir.rglob("*")):
        if p.is_file() and p.suffix.lower() in img_exts:
            txt_p = p.with_suffix(".txt")
            cap = txt_p.read_text(encoding="utf-8", errors="replace").strip() if txt_p.is_file() else trigger_word
            if trigger_word and trigger_word.lower() not in cap.lower():
                cap = f"{trigger_word}, {cap}" if cap else trigger_word
            samples.append((p, cap))
    if not samples:
        raise RuntimeError("No active training images found in uploaded dataset zip.")
    print(f"[modal_l4] Loaded {len(samples)} active captioned images (res={resolution}px, rank={rank}, steps={steps})", flush=True)

    # 2. Load SD 1.5 from persistent Modal Volume cache (fast repeat starts)
    local_sd15_dir = pathlib.Path("/cache/sd15_diffusers")
    if (local_sd15_dir / "model_index.json").is_file():
        print("[modal_l4] Loading SD 1.5 from persistent Modal Volume cache...", flush=True)
        pipe = StableDiffusionPipeline.from_pretrained(
            str(local_sd15_dir), torch_dtype=dtype, safety_checker=None
        )
    else:
        print(f"[modal_l4] First-run download of {base_model_id} into Modal Volume cache...", flush=True)
        pipe = StableDiffusionPipeline.from_pretrained(
            base_model_id, torch_dtype=dtype, safety_checker=None
        )
        local_sd15_dir.mkdir(parents=True, exist_ok=True)
        pipe.save_pretrained(str(local_sd15_dir))
        cache_vol.commit()

    vae = pipe.vae.to(device, dtype=dtype).eval()
    text_encoder = pipe.text_encoder.to(device, dtype=dtype).eval()
    tokenizer = pipe.tokenizer
    unet = pipe.unet.to(device, dtype=dtype)
    scheduler = DDPMScheduler.from_config(pipe.scheduler.config)
    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)
    unet.requires_grad_(False)

    # 3. Pre-encode all active images into VAE latents & CLIP embeddings (zero repeat overhead)
    print(f"[caching_latents] Encoding {len(samples)} active images on L4...", flush=True)
    cached = []
    with torch.no_grad():
        for img_path, caption in samples:
            im = Image.open(img_path).convert("RGB")
            w, h = im.size
            side = min(w, h)
            left = (w - side) // 2
            top = (h - side) // 2
            im = im.crop((left, top, left + side, top + side)).resize((resolution, resolution), Image.Resampling.LANCZOS)
            arr = torch.from_numpy(__import__("numpy").array(im, dtype="float32")) / 127.5 - 1.0
            px = arr.permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=dtype)
            lat = vae.encode(px).latent_dist.sample() * vae.config.scaling_factor

            toks = tokenizer(
                caption,
                padding="max_length",
                truncation=True,
                max_length=tokenizer.model_max_length,
                return_tensors="pt",
            ).input_ids.to(device)
            emb = text_encoder(toks)[0]
            cached.append((lat.detach(), emb.detach()))

    del vae, text_encoder, pipe
    torch.cuda.empty_cache()

    # 4. Attach PEFT LoRA (optional B-LoRA style blocks or full cross-attention)
    if blora:
        target_modules = [
            "up_blocks.0.attentions.1.transformer_blocks.0.attn1.to_q",
            "up_blocks.0.attentions.1.transformer_blocks.0.attn1.to_k",
            "up_blocks.0.attentions.1.transformer_blocks.0.attn1.to_v",
            "up_blocks.0.attentions.1.transformer_blocks.0.attn1.to_out.0",
            "up_blocks.0.attentions.1.transformer_blocks.0.attn2.to_q",
            "up_blocks.0.attentions.1.transformer_blocks.0.attn2.to_k",
            "up_blocks.0.attentions.1.transformer_blocks.0.attn2.to_v",
            "up_blocks.0.attentions.1.transformer_blocks.0.attn2.to_out.0",
            "up_blocks.1.attentions.0.transformer_blocks.0.attn1.to_q",
            "up_blocks.1.attentions.0.transformer_blocks.0.attn1.to_k",
            "up_blocks.1.attentions.0.transformer_blocks.0.attn1.to_v",
            "up_blocks.1.attentions.0.transformer_blocks.0.attn1.to_out.0",
            "up_blocks.1.attentions.0.transformer_blocks.0.attn2.to_q",
            "up_blocks.1.attentions.0.transformer_blocks.0.attn2.to_k",
            "up_blocks.1.attentions.0.transformer_blocks.0.attn2.to_v",
            "up_blocks.1.attentions.0.transformer_blocks.0.attn2.to_out.0",
        ]
    else:
        target_modules = ["to_k", "to_q", "to_v", "to_out.0"]

    lora_cfg = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        init_lora_weights="gaussian",
        target_modules=target_modules,
    )
    unet.add_adapter(lora_cfg)
    unet.train()

    # Cast trainable LoRA adapters to fp32 master weights + LoRA+ 8x param groups
    params_a, params_b = [], []
    for name, p in unet.named_parameters():
        if p.requires_grad:
            p.data = p.data.to(torch.float32)
            if "lora_B" in name:
                params_b.append(p)
            else:
                params_a.append(p)

    trainable_n = sum(p.numel() for p in params_a) + sum(p.numel() for p in params_b)
    opt = torch.optim.AdamW(
        [
            {"params": params_a, "lr": lr},
            {"params": params_b, "lr": lr * max(1.0, loraplus_ratio)},
        ],
        weight_decay=1e-2,
    )
    alphas_cumprod = scheduler.alphas_cumprod.to(device=device, dtype=torch.float32)
    T = int(scheduler.config.num_train_timesteps)

    print(
        f"[training] Modal L4 training {trainable_n:,} LoRA params for {steps} steps "
        f"(lr={lr}, LoRA+={loraplus_ratio}x, Min-SNR={min_snr_gamma}, logit_normal={logit_normal})...",
        flush=True,
    )
    t_train = time.time()
    ema = None
    for step in range(1, steps + 1):
        lat, emb = cached[(step - 1) % len(cached)]
        if random.random() < 0.5:
            lat = torch.flip(lat, dims=[-1])

        noise = torch.randn_like(lat)
        if logit_normal:
            u = torch.sigmoid(torch.randn((1,), device=device))
            ts = torch.clamp((u * (T - 1)).long(), 1, T - 1)
        else:
            ts = torch.randint(0, T, (1,), device=device).long()

        noisy = scheduler.add_noise(lat, noise, ts)
        with torch.amp.autocast("cuda", dtype=dtype):
            pred = unet(noisy, ts, encoder_hidden_states=emb).sample
            mse = F.mse_loss(pred.float(), noise.float(), reduction="none").mean(dim=[1, 2, 3])
            if min_snr_gamma > 0:
                ac = alphas_cumprod[ts]
                snr = ac / torch.clamp(1.0 - ac, min=1e-6)
                w_snr = torch.clamp(snr, max=min_snr_gamma) / torch.clamp(snr, min=1e-6)
                loss = (mse * w_snr).mean()
            else:
                loss = mse.mean()

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params_a + params_b, 1.0)
        opt.step()

        lv = float(loss.item())
        ema = lv if ema is None else (0.9 * ema + 0.1 * lv)
        if step == 1 or step % 10 == 0 or step == steps:
            elapsed = max(1e-3, time.time() - t_train)
            s_it = elapsed / step
            eta = s_it * (steps - step)
            print(f"step {step}/{steps} | loss={lv:.5f} (ema={ema:.5f}) | {s_it:.3f}s/it | ETA {eta:.1f}s", flush=True)

    # 5. Export Kohya-compatible .safetensors bytes (directly playable in sd-server.exe / ComfyUI!)
    print("[saving] Exporting Kohya-compatible .safetensors from Modal L4...", flush=True)
    kohya_sd = {}
    for k, v in unet.state_dict().items():
        if "lora_A" not in k and "lora_B" not in k:
            continue
        base_k = k.replace(".default", "")
        if ".lora_A.weight" in base_k:
            stem = base_k.replace(".lora_A.weight", "")
            kohya_prefix = "lora_unet_" + stem.replace(".", "_")
            kohya_sd[f"{kohya_prefix}.lora_down.weight"] = v.detach().to("cpu", dtype=torch.float16).contiguous()
            kohya_sd[f"{kohya_prefix}.alpha"] = torch.tensor(float(alpha), dtype=torch.float16)
        elif ".lora_B.weight" in base_k:
            stem = base_k.replace(".lora_B.weight", "")
            kohya_prefix = "lora_unet_" + stem.replace(".", "_")
            kohya_sd[f"{kohya_prefix}.lora_up.weight"] = v.detach().to("cpu", dtype=torch.float16).contiguous()

    out_tmp = work_dir / "out_lora.safetensors"
    save_file(
        kohya_sd,
        str(out_tmp),
        metadata={
            "ss_network_module": "networks.lora",
            "ss_network_dim": str(rank),
            "ss_network_alpha": str(alpha),
            "jinxai_trainer": "modal_l4_training_only",
            "jinxai_trigger_word": trigger_word,
            "jinxai_steps": str(steps),
            "jinxai_resolution": str(resolution),
        },
    )
    raw = out_tmp.read_bytes()
    print(f"[modal_l4] Training finished in {time.time() - t0:.1f}s ({len(raw) / 1024 / 1024:.2f} MB, {len(kohya_sd)} tensors).", flush=True)
    return raw


@app.local_entrypoint()
def main(
    dataset_zip: str,
    output_path: str,
    trigger_word: str = "jinxai_style",
    rank: int = 8,
    alpha: int = 8,
    steps: int = 150,
    lr: float = 1e-4,
    resolution: int = 512,
    min_snr_gamma: float = 5.0,
    logit_normal: bool = True,
    loraplus_ratio: float = 8.0,
    blora: bool = False,
):
    ds_bytes = pathlib.Path(dataset_zip).read_bytes()
    print(f"[modal_l4] Uploading active dataset zip ({len(ds_bytes) / 1024:.1f} KB) to Modal NVIDIA L4 (TRAINING ONLY)...", flush=True)
    lora_bytes = train_sd15_lora_on_l4.remote(
        dataset_zip_bytes=ds_bytes,
        trigger_word=trigger_word,
        rank=rank,
        alpha=alpha,
        steps=steps,
        lr=lr,
        resolution=resolution,
        min_snr_gamma=min_snr_gamma,
        logit_normal=logit_normal,
        loraplus_ratio=loraplus_ratio,
        blora=blora,
    )
    out_p = pathlib.Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_suffix(".safetensors.tmp")
    tmp_p.write_bytes(lora_bytes)
    os.replace(tmp_p, out_p)
    print(f"DONE: Saved Modal L4 LoRA to {out_p} ({len(lora_bytes) / 1024 / 1024:.2f} MB)", flush=True)
