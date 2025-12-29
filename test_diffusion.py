import argparse
import os
import random
from datetime import datetime
import numpy as np
import torch
from diffusers import StableDiffusionPipeline, UniPCMultistepScheduler
from sd_embed.embedding_funcs import get_weighted_text_embeddings_sd15

from hp_prompting_test import make_random_hp_prompt as make_random_hp_prompt_test

DEFAULT_MODEL_PATH = "models/checkpoint/majicmixRealistic_v7.safetensors"
# DEFAULT_LORA_PATH = "models/lora/HP Harry Potter Apparel_v1.0_Hp_v1.0.safetensors"
DEFAULT_LORA_PATH = "models/lora/pytorch_lora_weights_300_steps.safetensors"

# girl 
# DEFAULT_PROMPT = "(best quality, masterpiece, photorealistic:1.2), 8k, uhd, highres,gryffindor_uniform, 1girl, female student,beautiful detailed face, beautiful eyes, wavy hair,wearing black robe with scarlet lining, striped tie,standing in hogwarts courtyard, holding old book,soft natural sunlight, cinematic lighting, depth of field, bokeh, lens flare, looking at viewer, warm smile,<lora:pytorch_lora_weights:0.8>"
# DEFAULT_NEGATIVE_PROMPT = "(nsfw:1.3), (low quality, worst quality:1.4), bad anatomy, bad hands, text, error, missing fingers, extra digit, fewer digits, cropped, jpeg artifacts, signature, watermark, username, blurry, artist name, mutation, deformed, ugly, bad proportions"

# boy 
DEFAULT_PROMPT = "(best quality, masterpiece, realistic:1.2), 8k, intricate details,gryffindor_uniform, 1boy, male student,short messy hair, serious expression, focused,holding magic wand, casting spell, glowing magical particles, sparks,hogwarts library background, bookshelves, dim lighting, mysterious atmosphere, volumetric fog, upper body,<lora:pytorch_lora_weights:0.8>"
DEFAULT_NEGATIVE_PROMPT = "(nsfw:1.3), (low quality, worst quality:1.4), bad anatomy, bad hands, extra fingers, missing fingers, floating limbs, disconnected limbs, mutation, ugly, disgusting, blurry, amputation, 3d, cartoon, anime, sketch"

def _resolve_device(device: str | None) -> str:
    if device:
        return device
    return "cuda" if torch.cuda.is_available() else "cpu"


def _timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--negative-prompt", default=DEFAULT_NEGATIVE_PROMPT)
    parser.add_argument("--random-prompt-test", action="store_true")
    parser.add_argument("--prompt-seed", type=int, default=None)
    parser.add_argument("--lora", default=DEFAULT_LORA_PATH)
    parser.add_argument("--lora-scale", type=float, default=0.8) 
    
    parser.add_argument("--no-lora", action="store_true")
    parser.add_argument("--steps", type=int, default=40)
    
    parser.add_argument("--guidance", type=float, default=6.0) 
    
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=768)
    parser.add_argument("--seed", type=int, default=-1)
    parser.add_argument("--num-images", type=int, default=5)
    parser.add_argument("--device", default=None)
    parser.add_argument("--outdir", default="output/diffusion_test")
    parser.add_argument("--clip-skip", type=int, default=2)
    args = parser.parse_args()

    # Setup
    device = _resolve_device(args.device)
    dtype = torch.float16 if device == "cuda" else torch.float32
    os.makedirs(args.outdir, exist_ok=True)
    run_stamp = _timestamp()

    # Load Model
    print(f"🔄 Loading model: {args.model}")
    try:
        pipe = StableDiffusionPipeline.from_single_file(
            args.model,
            torch_dtype=dtype,
            use_safetensors=True,
            safety_checker=None,
            clip_skip=args.clip_skip
        )
    except Exception as e:
        print(f"❌ Lỗi khi load model: {e}")
        return

    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
    pipe.to(device)

    # Load LoRA
    if not args.no_lora and args.lora:
        print(f"✨ Loading LoRA: {args.lora} (Scale: {args.lora_scale})")
        pipe.load_lora_weights(args.lora)
        pipe.fuse_lora(lora_scale=args.lora_scale)

    # Chuẩn bị Random Generator
    rng = random.Random(args.prompt_seed) if args.prompt_seed is not None else random

    # Loop tạo ảnh
    for idx in range(args.num_images):
        # --- FIX 3: Logic Seed ---
        if args.seed == -1:
            current_seed = np.random.randint(0, 2**32)
        else:
            current_seed = args.seed + idx
            
        generator = torch.Generator(device=device).manual_seed(int(current_seed))

        # Tạo Prompt
        # if args.random_prompt_test:
        #     data = make_random_hp_prompt_test(rng=rng)
        #     prompt_text = data["positive"]
        #     negative_text = data["negative"]
            
        #     # In ra thông tin để debug
        #     print(f"\n[{idx+1}/{args.num_images}] Gender: {data['metadata']['gender']} ")
        #     # print(f"Prompt: {prompt_text[:100]}...") 
        # else:
        prompt_text = args.prompt
        negative_text = args.negative_prompt

        # Embeddings
        (prompt_embeds, prompt_neg_embeds) = get_weighted_text_embeddings_sd15(
            pipe, prompt=prompt_text, neg_prompt=negative_text
        )

        # Generate
        print(f"🎨 Generating seed {current_seed}...")
        image = pipe(
            prompt_embeds=prompt_embeds,
            negative_prompt_embeds=prompt_neg_embeds,
            num_inference_steps=args.steps,
            guidance_scale=args.guidance,
            width=args.width,
            height=args.height,
            generator=generator,
        ).images[0]

        # Save
        out_filename = f"hp_{run_stamp}_{idx:02d}.png" if args.random_prompt_test else f"300_steps_boy_img_{idx}.png"
        out_path = os.path.join(args.outdir, out_filename)
        image.save(out_path)
        print(f"Saved: {out_path}")
        print(f"Prompt: {prompt_text}")

if __name__ == "__main__":
    main()
