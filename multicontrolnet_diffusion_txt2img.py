import os
import gc
import subprocess
import cv2
import torch
import numpy as np
from PIL import Image
from controlnet_aux import OpenposeDetector
from face_segmentation import BiSeNetParser
from facenet_pytorch import MTCNN
from detection import FaceDetection
from diffusers import (
    StableDiffusionControlNetPipeline,
    ControlNetModel,
    UniPCMultistepScheduler
)


SOURCE_FACE_PATH = "input/IU2.jpg"
GENERATED_IMG_PATH = "output/final_multicontrolnet.png"
FINAL_RESULT_PATH = "output/final_swap_result.png"
ROOP_SOURCE_PATH = "output/roop_source_crop.jpg"
CONTROL_FACE_RGBA_PATH = "output/control_face_only.png"
CONTROL_BASE_PATH = "output/control_base.png"
CONTROL_POSE_PATH = "output/control_pose.png"
CONTROL_CANNY_PATH = "output/control_canny.png"
MODEL_PATH = "models/majicmixRealistic_v7.safetensors"
LORA_PATH  = "models/HP Harry Potter Apparel_v1.0_Hp_v1.0.safetensors"
LORA_SCALE = 0.5
TARGET_WIDTH = 512
TARGET_HEIGHT = 768


def ensure_dir(path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)


def make_face_only_rgba_from_crop(face_crop_rgb: Image.Image, parser: BiSeNetParser):
    mask = parser.get_face_only_mask(face_crop_rgb).convert("L")
    rgb = face_crop_rgb.convert("RGBA")

    rgba = Image.new("RGBA", rgb.size, (0, 0, 0, 0))
    rgba.paste(rgb, (0, 0), mask)
    return rgba


def create_control_base_from_face_rgba(
    face_rgba: Image.Image,
    target_width: int,
    target_height: int,
    face_height_ratio: float = 0.35,
    top_margin_ratio: float = 0.15,
    bg_color=(128, 128, 128)
):
    w, h = face_rgba.size
    aspect = w / max(1, h)

    new_h = int(target_height * face_height_ratio)
    new_w = int(new_h * aspect)

    max_face_w = int(target_width * 0.9)
    if new_w > max_face_w:
        new_w = max_face_w
        new_h = int(new_w / aspect)

    face_resized = face_rgba.resize((new_w, new_h), Image.Resampling.LANCZOS)

    canvas = Image.new("RGB", (target_width, target_height), bg_color)
    paste_x = (target_width - new_w) // 2
    paste_y = int(target_height * top_margin_ratio)

    canvas.paste(face_resized, (paste_x, paste_y), face_resized)
    return canvas


def prepare_control_images(control_base: Image.Image):
    processor_openpose = OpenposeDetector.from_pretrained("lllyasviel/Annotators")

    control_pose = processor_openpose(
        control_base,
        include_body=False,
        include_hand=False,
        include_face=True
    )

    base_np = np.array(control_base)
    gray = cv2.cvtColor(base_np, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 100, 200)
    edges_rgb = cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB)
    control_canny = Image.fromarray(edges_rgb)

    return control_pose, control_canny


def create_sd_controlnet_pipeline():
    controlnet_canny = ControlNetModel.from_pretrained(
        "lllyasviel/control_v11p_sd15_canny", torch_dtype=torch.float16
    )
    controlnet_openpose = ControlNetModel.from_pretrained(
        "lllyasviel/control_v11p_sd15_openpose", torch_dtype=torch.float16
    )

    pipe = StableDiffusionControlNetPipeline.from_single_file(
        MODEL_PATH,
        controlnet=[controlnet_openpose, controlnet_canny],
        torch_dtype=torch.float16,
        use_safetensors=True,
        safety_checker=None
    )

    pipe.load_lora_weights(LORA_PATH)
    pipe.fuse_lora(lora_scale=LORA_SCALE)

    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
    pipe.to("cuda")
    return pipe


def generate_hp_portrait(pipe, control_pose, control_canny):
    prompt = "(best quality, masterpiece, ultra high res:1.2), (photorealistic:1.4), raw photo, 1girl,  solo, looking at viewer, wearing hogwarts gryffindor school uniform, black robe with red lining, red and gold striped tie, white shirt, standing in hogwarts library, ancient bookshelves, magic books, (cinematic lighting:1.2), warm lights, depth of field, bokeh, detailed skin, 8k, fujifilm xt3"

    negative_prompt = "(worst quality:2), (low quality:2), (normal quality:2), (extra fingers), (missing fingers), lowres, paintings, sketches, (monochrome), (grayscale), skin spots, acnes, skin blemishes, (bad anatomy, bad hands, missing fingers, extra digit, fewer digits:1.4), watermark, username, blurry, (3d, cartoon, anime, flat:1.2), plastic skin, man, boy, male, beard, muscular"

    image = pipe(
        prompt=prompt,
        negative_prompt=negative_prompt,
        image=[control_pose, control_canny],
        controlnet_conditioning_scale=[1.0, 0.7],
        num_inference_steps=40,
        width=TARGET_WIDTH,
        height=TARGET_HEIGHT,
        guidance_scale=5.0
    ).images[0]

    ensure_dir(GENERATED_IMG_PATH)
    image.save(GENERATED_IMG_PATH)
    return image


def run_roop_swap(source_for_roop: str):
    command = [
        "python", "-m", "roop.core",
        "-s", source_for_roop,
        "-t", GENERATED_IMG_PATH,
        "-o", FINAL_RESULT_PATH,
        "--execution-provider", "cuda",
        "--frame-processor", "face_swapper", "face_enhancer",
        "--temp-frame-format", "png"
    ]

    print(f"Running roop swap with source: {source_for_roop} ...")
    torch.cuda.empty_cache()
    subprocess.run(command, check=True)
    print(f"Saved final swapped image to: {FINAL_RESULT_PATH}")


def main():
    ensure_dir("output/x.png")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    img = Image.open(SOURCE_FACE_PATH).convert("RGB")
    detector = FaceDetection(device=device, min_prob=0.70)

    bbox, prob = detector.detect_best_bbox(img)
    if bbox is None:
        raise RuntimeError(f"No confident face detected (prob={prob}).")

    roop_crop, roop_bbox = detector.crop_with_padding(
        img, bbox,
        pad_ratio=0.35,
        pad_top_ratio=0.35
    )
    roop_crop.save(ROOP_SOURCE_PATH, quality=95)
    print("Saved roop source crop:", ROOP_SOURCE_PATH)

    parser = BiSeNetParser(device=device)
    face_only_rgba = make_face_only_rgba_from_crop(roop_crop, parser)
    face_only_rgba.save(CONTROL_FACE_RGBA_PATH)
    print("Saved control face-only RGBA:", CONTROL_FACE_RGBA_PATH)

    control_base = create_control_base_from_face_rgba(
        face_only_rgba,
        TARGET_WIDTH,
        TARGET_HEIGHT,
        face_height_ratio=0.40,
        top_margin_ratio=0.15,
        bg_color=(128, 128, 128)
    )
    control_base.save(CONTROL_BASE_PATH)
    print("Saved control base:", CONTROL_BASE_PATH)

    control_pose, control_canny = prepare_control_images(control_base)
    control_pose.save(CONTROL_POSE_PATH)
    control_canny.save(CONTROL_CANNY_PATH)

    pipe = create_sd_controlnet_pipeline()
    _ = generate_hp_portrait(pipe, control_pose, control_canny)

    try:
        pipe.unfuse_lora()
    except Exception:
        pass
    del pipe
    gc.collect()
    torch.cuda.empty_cache()

    run_roop_swap(ROOP_SOURCE_PATH)


if __name__ == "__main__":
    main()
