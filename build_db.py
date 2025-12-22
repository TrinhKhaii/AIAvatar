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
from hp_prompting import HP_NEGATIVE_PROMPT, make_random_hp_prompt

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

    total_images = 1000
    
    for i in range(total_images):
        final_prompt, _ = make_random_hp_prompt(rng=random)

        seed = np.random.randint(0, 2**32)
        generator = torch.Generator("cuda").manual_seed(seed)

        image = pipe(
            prompt=final_prompt, 
            negative_prompt=HP_NEGATIVE_PROMPT,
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
