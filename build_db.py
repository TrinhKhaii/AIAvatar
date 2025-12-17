import os
import torch
import numpy as np
import uuid
from PIL import Image
from diffusers import StableDiffusionPipeline, UniPCMultistepScheduler
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct, ScalarQuantization, ScalarQuantizationConfig, ScalarType
from insightface.app import FaceAnalysis
import random
from face_utils import *

DB_PATH = "storage/harry_potter_db"
MODEL_PATH = "models/checkpoint/majicmixRealistic_v7.safetensors"
LORA_FACE_PATH  = "models/lora/asianGirlsFace_v1.safetensors"
LORA_HP_PATH  = "models/lora/HP Harry Potter Apparel_v1.0_Hp_v1.0.safetensors"
QDRANT_HOST = "localhost" 
QDRANT_PORT = 6333
COLLECTION_NAME = "hp_faces_insightface_v1" 

VECTOR_SIZE = 215

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def init_pipeline():
    pipe = StableDiffusionPipeline.from_single_file(
        MODEL_PATH, 
        torch_dtype=torch.float16, 
        use_safetensors=True,
        safety_checker=None
    )
    try:
        pipe.load_lora_weights(LORA_HP_PATH, adapter_name="style_hp")
        pipe.set_adapters(["style_hp"], adapter_weights=[0.8])
    except Exception as e:
        print(f"LoRA style error: {e}")

    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
    pipe.to("cuda")
    return pipe

def main_build_db():
    ensure_dir(DB_PATH)
    
    client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)

    try:
        client.recreate_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
            quantization_config=ScalarQuantization(
                scalar=ScalarQuantizationConfig(
                    type=ScalarType.INT8,
                    quantile=0.99,
                    always_ram=True
                )
            )
        )
        print(f"Create Collection '{COLLECTION_NAME}' successful.")
    except Exception as e:
        print(f"Error: {e}")
        return

    pipe = init_pipeline()
    
    ethnicities = [
        "british woman, caucasian, pale skin", 
        "scottish woman, fair skin, freckles", 
        "mixed race woman, olive skin", 
        "french woman, elegant face",
        "scandinavian woman, bright skin"
    ]

    face_features = [
        "(round face:1.3), chubby cheeks, button nose",
        "(sharp oval face:1.3), high cheekbones, defined jawline",
        "(square face:1.2), strong jaw, intense eyes",
        "(heart shaped face:1.2), pointed chin, large eyes",
        "long face, narrow eyes, thin lips",
        "freckled face, sun-kissed skin, cute nose" 
    ]

    lightings = [
        "cinematic lighting, dramatic shadows, (volumetric lighting:1.2)", 
        "soft natural window light, morning sun", 
        "dark moody lighting, candlelight, magic glow, dim background",
        "studio lighting, rim light, backlighting",
        "foggy atmosphere, mysterious lighting, cool color tone"
    ]

    hairstyles = [
        "short bob hair, black hair",
        "long wavy brown hair, messy texture",
        "braided hair, twin braids, red hair",
        "ponytail, blonde hair, bangs",
        "straight long hair, platinum blonde"
    ]

    camera_angles = [
        "looking at viewer, front view, depth of field", 
        "looking away, profile view, bokeh", 
        "(from below:1.3), low angle, dynamic pose",
        "(dutch angle:1.2), action shot, wind blowing",
        "close up portrait, focus on eyes"
    ]

    lora_triggers = "hogwarts school uniform, wizard robe, open black robe, white shirt, gryffindor tie, striped necktie, cosplay"

    total_images = 10
    
    for i in range(total_images):
        ethnicity = random.choice(ethnicities)
        face = random.choice(face_features)
        hair = random.choice(hairstyles)
        angle = random.choice(camera_angles)
        light = random.choice(lightings)

        
        
        quality_tags = "(masterpiece, top quality, best quality, official art, beautiful and aesthetic:1.2), photoreal, realistic"
        
        subject_base = "1girl, solo, young woman, upper body, detailed face, detailed skin texture"
        
        environment = "(hogwarts library background:1.1), ancient bookshelves, magic books, depth of field, bokeh"

        final_prompt = f"{quality_tags}, {lora_triggers}, {subject_base}, {ethnicity}, {face}, {hair}, {angle}, {environment}, {light}"


        negative = (
        "(worst quality, low quality:2), monochrome, zombie, overexposure, watermark, text, "
        "bad anatomy, bad hand, extra hands, ((extra fingers)), too many fingers, fused fingers, "
        "((bad fingers)), bad arm, distorted arm, ((extra arms)), fused arms, extra legs, missing leg, "
        "disembodied leg, extra nipples, detached arm, liquid hand, inverted hand, disembodied limb, "
        "small breasts, loli, oversized head, extra body, completely nude, extra navel, EasyNegative, "
        "(hair between eyes), sketch, duplicate, ugly, huge eyes, text, logo, worst face, (blurry:2), "
        "horror, geometry, bad_prompt, (bad hands), (missing fingers), multiple limbs, bad anatomy, "
        "(interlocked fingers:1.2), Ugly Fingers, (extra digit and hands and fingers and legs and arms:1.4), "
        "(deformed fingers:1.2), (long fingers:1.2), bad-artist, bad hand, extra legs, (ng_deepnegative_v1_75t), "
        "(badhandv4:1.2), (By bad artist -neg), (bad-picture-chill-75v), exposed breasts, exposed nipples"
    )

        seed = np.random.randint(0, 2**32)
        generator = torch.Generator("cuda").manual_seed(seed)

        image = pipe(
            prompt=final_prompt, 
            negative_prompt=negative, 
            width=768, height=1024, 
            num_inference_steps=35, 
            guidance_scale=8.0,
            generator=generator
        ).images[0]
        filename = f"{uuid.uuid4()}.png"
        save_path = os.path.join(DB_PATH, filename)
        image.save(save_path)
        
        face_data = get_face_info(save_path)
        
        if face_data is not None:
            vector = face_data["search_vector"]
            client.upsert(
                collection_name=COLLECTION_NAME,
                points=[
                    PointStruct(
                        id=str(uuid.uuid4()),
                        vector=vector.tolist(),
                        payload={
                            "path": save_path,
                            "seed": int(seed),
                            "bbox": face_data["bbox"].tolist(),
                            "kps": face_data["kps"].tolist()
                        }
                    )
                ]
            )
        else:
            try:
                os.remove(save_path)
            except: pass
            print(f"No face detected.")


if __name__ == "__main__":
    main_build_db()
