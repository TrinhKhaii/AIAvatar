import os
import json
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

BACKUP_FILE = "backup_vectors.json"
DB_PATH = "storage/harry_potter_db"
MODEL_PATH = "models/checkpoint/majicmixRealistic_v7.safetensors"
LORA_FACE_PATH  = "models/lora/asianGirlsFace_v1.safetensors"
LORA_HP_PATH  = "models/lora/HP Harry Potter Apparel_v1.0_Hp_v1.0.safetensors"
QDRANT_HOST = "localhost" 
QDRANT_PORT = 6333
COLLECTION_NAME = "hp_faces_insightface_v1" 
LOCAL_BACKUP_PATH = os.path.join(DB_PATH, "vector_backup.jsonl")

VECTOR_SIZE = 215

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def append_local_backup(point: PointStruct):
    """Persist each vector+payload to a JSONL file so it can be restored if Qdrant is wiped."""
    data = {
        "id": point.id,
        "vector": point.vector,
        "payload": point.payload
    }
    with open(LOCAL_BACKUP_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(data))
        f.write("\n")


def init_pipeline():
    pipe = StableDiffusionPipeline.from_single_file(
        MODEL_PATH, 
        torch_dtype=torch.float16, 
        use_safetensors=True,
        safety_checker=None
    )
    try:
        pipe.load_lora_weights(LORA_HP_PATH, adapter_name="style_hp")
        pipe.set_adapters(["style_hp"], adapter_weights=[0.9])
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
    
    character_prompts = [
        "british woman, pale skin, round face, chubby cheeks, ginger braided hair",
        "scottish woman, freckles, sharp oval face, high cheekbones, blonde ponytail",
        "mixed race woman, olive skin, square jaw, intense eyes, messy brown curly hair",
        "french woman, heart shaped face, pointed chin, large eyes, straight black bob hair",
        "scandinavian woman, bright skin, long face, narrow eyes, platinum blonde hair",
    ]
    

    environments = [
        "(hogwarts library:1.1), floating candles, ancient bookshelves, spell books, warm glow",
        "(hogwarts great hall:1.1), floating candles, long tables, castle windows, misty light",
        "(hogwarts stone corridor:1.1), gothic arches, torches, mist, enchanted atmosphere",
        "(hogwarts classroom:1.1), potion bottles, spell books, chalkboard, dim candles"
    ]


    camera_angles = [
        "looking at viewer, front view, depth of field", 
        "looking away, profile view, bokeh", 
        "(from below:1.3), low angle, dynamic pose",
        "(dutch angle:1.2), action shot, wind blowing",
        "close up portrait, focus on eyes"
    ]

    hogwarts_houses = [
        {
            "name": "Gryffindor",
            "trigger": "hogwarts school uniform, (red and gold striped necktie:1.2), house emblem badge, robe, white shirt, grey skirt, wide sleeves"
        },
        {
            "name": "Slytherin",
            "trigger": "hogwarts school uniform, (green and silver striped necktie:1.2), house emblem badge, robe, white shirt, grey skirt, wide sleeves"
        },
        {
            "name": "Ravenclaw",
            "trigger": "hogwarts school uniform, (blue and bronze striped necktie:1.2), house emblem badge, robe, white shirt, grey skirt, wide sleeves"
        },
        {
            "name": "Hufflepuff",
            "trigger": "hogwarts school uniform, (yellow and black striped necktie:1.2), house emblem badge, robe, white shirt, grey skirt, wide sleeves"
        }
    ]

    negative = (
        "(worst quality, low quality:1.4), (zombie, sketch, interlocked fingers, comic), "
        "bad anatomy, deformed, disfigured, extra limbs, missing limbs, "
        "floating limbs, disconnected limbs, mutation, mutated, ugly, disgusting, "
        "blurry, watermark, text, logo, artist name, signature, "
        "modern clothes, jeans, t-shirt, crop top, cleavage, sexy, nsfw, (2girls:1.3), (multiple people:1.3)" 
    )


    total_images = 1000
    
    for i in range(total_images):
        house = random.choice(hogwarts_houses)
        char_desc = random.choice(character_prompts)
        angle = random.choice(camera_angles)

        quality = "best quality, masterpiece, photorealistic, 8k, raw photo, detailed skin, (film grain:1.1)"
        hp_triggers = "(hp harry potter apparel:1.2), (hogwarts student:1.2), (wizard robe:1.1), house crest badge, wand in hand"
        subject = "1girl, solo, (solo:1.5), (single person:1.2), (upper body:1.2), looking at viewer, mild smile, holding magic wand"
        environment = random.choice(environments)

        final_prompt = (
            f"{quality}, {hp_triggers}, {house['trigger']}, "
            f"{subject}, {char_desc}, {angle}, {environment}, depth of field, bokeh, soft lighting"
        )

  
        

        seed = np.random.randint(0, 2**32)
        generator = torch.Generator("cuda").manual_seed(seed)

        image = pipe(
            prompt=final_prompt, 
            negative_prompt=negative, 
            width=768, height=1024, 
            num_inference_steps=30, 
            guidance_scale=7.0,
            generator=generator
        ).images[0]
        filename = f"{uuid.uuid4()}.png"
        save_path = os.path.join(DB_PATH, filename)
        image.save(save_path)
        
        face_data = get_face_info(save_path)
        
        if face_data is not None:
            vector = face_data["search_vector"]
            point = PointStruct(
                id=str(uuid.uuid4()),
                vector=vector.tolist(),
                payload={
                    "path": save_path,
                    "seed": int(seed),
                    "bbox": face_data["bbox"].tolist(),
                    "kps": face_data["kps"].tolist()
                }
            )
            client.upsert(collection_name=COLLECTION_NAME, points=[point])
            append_local_backup(point)
        else:
            try:
                os.remove(save_path)
            except: pass
            print(f"No face detected.")


if __name__ == "__main__":
    main_build_db()
