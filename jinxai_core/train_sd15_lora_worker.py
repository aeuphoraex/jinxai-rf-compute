"""
train_sd15_lora_worker.py — Memory-Optimized Local SD 1.5 LoRA Trainer Subprocess for JINXAI RF COMPUTE.

Key 4 GB VRAM / Low-Memory Engineering:
  1. Loads the local SD 1.5 checkpoint directly via diffusers StableDiffusionPipeline.from_single_file()
     (zero multi-GB re-download when F:/COMFYUI/models/checkpoints/v1-5-pruned-emaonly-fp16.safetensors exists).
  2. Pre-encodes EVERY image in the embedded library through the VAE into latents AND every caption
     through CLIP into text embeddings ONCE, then deletes VAE + Text Encoder from RAM/VRAM before
     entering the UNet training loop (>60% peak VRAM reduction!).
  3. Trains only compact PEFT LoRA weights on UNet cross/self-attention projections
     (to_q, to_k, to_v, to_out.0) with UNet gradient checkpointing enabled.
  4. Saves the resulting adapter in universal Kohya .safetensors format
     (lora_unet_<name>.lora_down.weight / .lora_up.weight / .alpha) so stable-diffusion.cpp
     (sd-server.exe), ComfyUI, and A1111 load it immediately with zero conversion!
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple


def _emit(payload: Dict) -> None:
    print(json.dumps(payload, ensure_ascii=False), flush=True)


def _load_dataset(dataset_dir: Path, resolution: int, trigger_word: str) -> List[Tuple[Path, str]]:
    exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
    items: List[Tuple[Path, str]] = []
    for p in sorted(dataset_dir.iterdir()):
        if not p.is_file() or p.suffix.lower() not in exts:
            continue
        cap_file = p.with_suffix(".txt")
        caption = ""
        if cap_file.exists():
            try:
                caption = cap_file.read_text(encoding="utf-8", errors="replace").strip()
            except OSError:
                caption = ""
        if not caption:
            caption = trigger_word or p.stem.replace("_", " ")
        elif trigger_word and trigger_word.lower() not in caption.lower():
            caption = f"{trigger_word}, {caption}"
        items.append((p, caption))
    return items


def _save_kohya_safetensors(
    unet,
    out_path: Path,
    rank: int,
    alpha: float,
    meta: Dict[str, str],
) -> int:
    import torch
    from safetensors.torch import save_file

    state: Dict[str, torch.Tensor] = {}
    tensor_count = 0
    alpha_tensor = torch.tensor(float(alpha), dtype=torch.float32)

    for name, module in unet.named_modules():
        if not hasattr(module, "lora_A") or not hasattr(module, "lora_B"):
            continue
        if "default" not in module.lora_A or "default" not in module.lora_B:
            continue
        down = module.lora_A["default"].weight.detach().to("cpu", dtype=torch.float16).contiguous()
        up = module.lora_B["default"].weight.detach().to("cpu", dtype=torch.float16).contiguous()

        # Strip PEFT wrapper prefixes and convert dotted path to Kohya underscore key
        clean = name
        for prefix in ("base_model.model.", "unet."):
            if clean.startswith(prefix):
                clean = clean[len(prefix):]
        kohya_key = "lora_unet_" + clean.replace(".", "_")
        state[f"{kohya_key}.lora_down.weight"] = down
        state[f"{kohya_key}.lora_up.weight"] = up
        state[f"{kohya_key}.alpha"] = alpha_tensor
        tensor_count += 1

    if tensor_count == 0:
        raise RuntimeError("No PEFT LoRA layers were found on UNet during export.")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(state, str(out_path), metadata=meta)
    return tensor_count


def main() -> int:
    ap = argparse.ArgumentParser(description="JINXAI Memory-Optimized SD 1.5 LoRA Trainer")
    ap.add_argument("--dataset-dir", required=True)
    ap.add_argument("--output-path", required=True)
    ap.add_argument("--base-checkpoint", default="")
    ap.add_argument("--trigger-word", default="jinx_style")
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--alpha", type=float, default=8.0)
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--resolution", type=int, default=384)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    args = ap.parse_args()

    t0 = time.perf_counter()
    dataset_dir = Path(args.dataset_dir)
    output_path = Path(args.output_path)

    if not dataset_dir.exists():
        _emit({"event": "error", "message": f"Dataset dir not found: {dataset_dir}"})
        return 1

    items = _load_dataset(dataset_dir, args.resolution, args.trigger_word)
    if len(items) < 1:
        _emit({"event": "error", "message": "Image library has 0 images. Add at least 1 image (15-40 recommended)."})
        return 1

    _emit({"event": "status", "stage": "importing", "message": f"Loading PyTorch/Diffusers/PEFT for {len(items)} images..."})

    import numpy as np
    from PIL import Image
    import torch
    import torch.nn.functional as F
    from diffusers import DDPMScheduler, StableDiffusionPipeline
    from peft import LoraConfig

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    use_cuda = (args.device == "cuda") or (args.device == "auto" and torch.cuda.is_available())
    device = torch.device("cuda" if use_cuda else "cpu")
    dev_name = torch.cuda.get_device_name(0) if use_cuda else "CPU"
    # Note: GTX 1050 Ti (Pascal sm_61) has 4 GB VRAM; keep base UNet weights in fp16 on CUDA
    # and LoRA trainable adapters in fp32 so gradients never underflow!
    weight_dtype = torch.float16 if use_cuda else torch.float32
    _emit({
        "event": "status",
        "stage": "device",
        "device": str(device),
        "device_name": dev_name,
        "message": f"Device selected: {dev_name} ({'fp16-base/fp32-lora' if use_cuda else 'fp32-cpu'})",
    })

    # Load base SD 1.5 checkpoint
    ckpt = args.base_checkpoint.strip()
    _emit({"event": "status", "stage": "loading_model", "message": f"Loading base SD 1.5 checkpoint: {os.path.basename(ckpt) if ckpt else 'HF sd-legacy/stable-diffusion-v1-5'}..."})

    if ckpt and os.path.exists(ckpt):
        try:
            pipe = StableDiffusionPipeline.from_single_file(
                ckpt,
                torch_dtype=weight_dtype,
                safety_checker=None,
                requires_safety_checker=False,
                local_files_only=True,
            )
        except Exception:
            # Allow config fetch on first load if local HF cache doesn't yet have the 4 KB JSON config
            pipe = StableDiffusionPipeline.from_single_file(
                ckpt,
                torch_dtype=weight_dtype,
                safety_checker=None,
                requires_safety_checker=False,
            )
    else:
        pipe = StableDiffusionPipeline.from_pretrained(
            "sd-legacy/stable-diffusion-v1-5",
            torch_dtype=weight_dtype,
            safety_checker=None,
            requires_safety_checker=False,
        )

    vae = pipe.vae
    text_encoder = pipe.text_encoder
    tokenizer = pipe.tokenizer
    unet = pipe.unet
    noise_scheduler = DDPMScheduler.from_config(pipe.scheduler.config)
    del pipe
    gc.collect()

    # Step 1: Pre-encode all images with VAE and all captions with CLIP, then FREE VAE + CLIP!
    res = max(256, min(768, (int(args.resolution) // 64) * 64))
    _emit({"event": "status", "stage": "caching_latents", "message": f"Pre-encoding {len(items)} images ({res}x{res}) into VAE latents & CLIP embeddings..."})

    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)
    vae.eval()
    text_encoder.eval()
    vae.to(device)
    text_encoder.to(device)

    cached_samples: List[Tuple[torch.Tensor, torch.Tensor]] = []
    scale_factor = float(getattr(vae.config, "scaling_factor", 0.18215))

    with torch.no_grad():
        for idx, (img_path, caption) in enumerate(items):
            im = Image.open(img_path).convert("RGB")
            # Center-crop to square then resize cleanly to target resolution
            w, h = im.size
            side = min(w, h)
            left = (w - side) // 2
            top = (h - side) // 2
            im = im.crop((left, top, left + side, top + side)).resize((res, res), Image.Resampling.LANCZOS)
            arr = (np.asarray(im, dtype=np.float32) / 127.5) - 1.0
            pix = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=weight_dtype)

            latents = vae.encode(pix).latent_dist.sample() * scale_factor

            toks = tokenizer(
                caption,
                padding="max_length",
                truncation=True,
                max_length=tokenizer.model_max_length,
                return_tensors="pt",
            ).input_ids.to(device)
            enc_hidden = text_encoder(toks)[0]

            # Keep cached latents & embeddings on CPU RAM (tiny!)
            cached_samples.append((latents.detach().to("cpu", dtype=torch.float32), enc_hidden.detach().to("cpu", dtype=torch.float32)))

    # Release VAE & CLIP completely to reclaim VRAM for UNet LoRA training!
    del vae, text_encoder, tokenizer
    gc.collect()
    if use_cuda:
        torch.cuda.empty_cache()

    # Step 2: Attach compact PEFT LoRA to UNet with gradient checkpointing
    _emit({"event": "status", "stage": "attaching_lora", "message": f"Attaching rank-{args.rank} PEFT LoRA to UNet (gradient checkpointing ON)..."})
    unet.requires_grad_(False)
    unet.to(device, dtype=weight_dtype)
    if hasattr(unet, "enable_gradient_checkpointing"):
        unet.enable_gradient_checkpointing()

    lora_cfg = LoraConfig(
        r=max(2, min(64, int(args.rank))),
        lora_alpha=float(args.alpha),
        init_lora_weights="gaussian",
        target_modules=["to_k", "to_q", "to_v", "to_out.0"],
    )
    unet.add_adapter(lora_cfg)

    trainable_params = []
    for p in unet.parameters():
        if p.requires_grad:
            p.data = p.data.to(torch.float32)
            trainable_params.append(p)

    n_trainable = sum(p.numel() for p in trainable_params)
    _emit({
        "event": "status",
        "stage": "training",
        "trainable_params": n_trainable,
        "message": f"Training {n_trainable:,} LoRA params for {args.steps} steps (lr={args.lr}, res={res})...",
    })

    optimizer = torch.optim.AdamW(trainable_params, lr=float(args.lr), weight_decay=1e-2)
    total_steps = max(1, int(args.steps))
    warmup = max(1, min(20, total_steps // 10))
    unet.train()

    step_times: List[float] = []
    ema_loss = 0.0

    for step in range(1, total_steps + 1):
        ts = time.perf_counter()
        lat_cpu, emb_cpu = cached_samples[(step - 1) % len(cached_samples)]
        if step % len(cached_samples) == 0 and len(cached_samples) > 1:
            random.shuffle(cached_samples)

        lat = lat_cpu.to(device=device, dtype=weight_dtype)
        emb = emb_cpu.to(device=device, dtype=weight_dtype)
        noise = torch.randn_like(lat)
        bsz = lat.shape[0]
        timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (bsz,), device=device).long()
        noisy_latents = noise_scheduler.add_noise(lat, noise, timesteps)

        # Cosine LR with linear warmup
        if step <= warmup:
            lr_now = float(args.lr) * (step / warmup)
        else:
            prog = (step - warmup) / max(1, total_steps - warmup)
            lr_now = float(args.lr) * 0.5 * (1.0 + math.cos(math.pi * prog))
        for pg in optimizer.param_groups:
            pg["lr"] = max(1e-6, lr_now)

        optimizer.zero_grad(set_to_none=True)
        model_pred = unet(noisy_latents, timesteps, encoder_hidden_states=emb).sample
        loss = F.mse_loss(model_pred.float(), noise.float(), reduction="mean")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        optimizer.step()

        loss_val = float(loss.detach().item())
        ema_loss = loss_val if step == 1 else (0.9 * ema_loss + 0.1 * loss_val)
        dt = time.perf_counter() - ts
        step_times.append(dt)
        avg_dt = sum(step_times[-10:]) / len(step_times[-10:])
        eta_s = avg_dt * (total_steps - step)

        if step == 1 or step % 5 == 0 or step == total_steps:
            _emit({
                "event": "step",
                "step": step,
                "total": total_steps,
                "loss": round(loss_val, 5),
                "ema_loss": round(ema_loss, 5),
                "lr": round(lr_now, 7),
                "sec_per_step": round(avg_dt, 3),
                "eta_s": round(eta_s, 1),
            })

    # Step 3: Export universal Kohya .safetensors LoRA
    _emit({"event": "status", "stage": "saving", "message": f"Saving Kohya/SD.cpp compatible LoRA to {output_path}..."})
    meta = {
        "ss_network_module": "networks.lora",
        "ss_network_dim": str(args.rank),
        "ss_network_alpha": str(args.alpha),
        "ss_resolution": f"({res}, {res})",
        "ss_max_train_steps": str(total_steps),
        "ss_trigger_word": str(args.trigger_word),
        "ss_final_ema_loss": f"{ema_loss:.5f}",
        "jinxai_trainer": "jinxai-rf-compute-v2.2.0",
    }
    n_layers = _save_kohya_safetensors(unet, output_path, args.rank, args.alpha, meta)
    elapsed_s = time.perf_counter() - t0
    size_mb = output_path.stat().st_size / (1024 * 1024)
    _emit({
        "event": "done",
        "output_path": str(output_path),
        "filename": output_path.name,
        "layers_saved": n_layers,
        "size_mb": round(size_mb, 2),
        "final_loss": round(ema_loss, 5),
        "elapsed_s": round(elapsed_s, 1),
    })
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        _emit({"event": "error", "message": f"{type(exc).__name__}: {exc}"})
        raise SystemExit(1)
