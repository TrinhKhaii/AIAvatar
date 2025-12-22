import argparse
import os
import random
from datetime import datetime

import torch
from diffusers import StableDiffusionPipeline, UniPCMultistepScheduler
from sd_embed.embedding_funcs import get_weighted_text_embeddings_sd15

from hp_prompting_test import make_random_hp_prompt as make_random_hp_prompt_test

DEFAULT_MODEL_PATH = "models/checkpoint/majicmixRealistic_v7.safetensors"
DEFAULT_LORA_PATH = "models/lora/HP Harry Potter Apparel_v1.0_Hp_v1.0.safetensors"

DEFAULT_PROMPT = "(best quality, masterpiece, ultra high res:1.2), (photorealistic:1.4), raw photo, 1girl, solo, looking at viewer, wearing hogwarts gryffindor school uniform, black robe with red lining, red and gold striped tie, white shirt, standing in hogwarts library, ancient bookshelves, magic books, (cinematic lighting:1.2), warm lights, depth of field, bokeh, detailed skin, 8k, fujifilm xt3"
DEFAULT_NEGATIVE_PROMPT = "(worst quality:2), (low quality:2), (normal quality:2), (extra fingers), (missing fingers), lowres, paintings, sketches, (monochrome), (grayscale), skin spots, acnes, skin blemishes, (bad anatomy, bad hands, missing fingers, extra digit, fewer digits:1.4), watermark, username, blurry, (3d, cartoon, anime, flat:1.2), plastic skin, man, boy, male, beard, muscular"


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
    parser.add_argument("--prompt-seed", type=int, default=0)
    parser.add_argument("--lora", default=DEFAULT_LORA_PATH)
    parser.add_argument("--lora-scale", type=float, default=0.5)
    parser.add_argument("--no-lora", action="store_true")
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--guidance", type=float, default=5.0)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=768)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None)
    parser.add_argument("--outdir", default="output/diffusion_test")
    args = parser.parse_args()

    device = _resolve_device(args.device)
    dtype = torch.float16 if device == "cuda" else torch.float32

    os.makedirs(args.outdir, exist_ok=True)
    out_path = os.path.join(args.outdir, f"txt2img_{_timestamp()}_seed{args.seed}.png")

    pipe = StableDiffusionPipeline.from_single_file(
        args.model,
        torch_dtype=dtype,
        use_safetensors=True,
        safety_checker=None,
    )
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
    pipe.to(device)

    if not args.no_lora and args.lora:
        pipe.load_lora_weights(args.lora)
        pipe.fuse_lora(lora_scale=args.lora_scale)

    prompt_text = args.prompt
    negative_text = args.negative_prompt
    if args.random_prompt_test:
        rng = random.Random(args.prompt_seed) if args.prompt_seed else random
        data = make_random_hp_prompt_test(rng=rng)
        prompt_text = data["positive"]
        if args.negative_prompt == DEFAULT_NEGATIVE_PROMPT:
            negative_text = data["negative"]
        print(data["metadata"])
        print(prompt_text)

    (prompt_embeds, prompt_neg_embeds) = get_weighted_text_embeddings_sd15(
        pipe, prompt=prompt_text, neg_prompt=negative_text
    )
    generator = torch.Generator(device=device).manual_seed(args.seed)
    image = pipe(
        prompt_embeds=prompt_embeds,
        negative_prompt_embeds=prompt_neg_embeds,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance,
        width=args.width,
        height=args.height,
        generator=generator,
    ).images[0]

    image.save(out_path)
    print(out_path)


if __name__ == "__main__":
    main()
