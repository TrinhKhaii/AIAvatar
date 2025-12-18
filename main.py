import numpy as np
from face_utils import get_face_info, normalize_vector
import roop.globals as rg
import roop.core as rc
from roop.processors.frame.core import get_frame_processors_modules
from qdrant_client import QdrantClient

QDRANT_HOST = "localhost"
QDRANT_PORT = 6333
COLLECTION_NAME = "hp_faces_insightface_v1"

def run_roop_swap(source_path: str, target_path: str, output_path: str) -> None:
    rg.source_path = source_path
    rg.target_path = target_path
    rg.output_path = output_path
    rg.frame_processors = ['face_swapper', 'face_enhancer']
    rg.headless = True
    rg.keep_fps = True
    rg.keep_frames = False
    rg.skip_audio = False
    rg.many_faces = False
    rg.reference_face_position = 0
    rg.reference_frame_number = 0
    rg.similar_face_distance = 0.85
    rg.temp_frame_format = 'png'
    rg.temp_frame_quality = 0
    rg.output_video_encoder = 'libx264'
    rg.output_video_quality = 35
    rg.execution_providers = rc.decode_execution_providers(['cuda', 'cpu'])
    rg.execution_threads = rc.suggest_execution_threads()

    if not rc.pre_check():
        raise RuntimeError("Roop pre-check failed (python>=3.9 or ffmpeg missing)")
    for fp in get_frame_processors_modules(rg.frame_processors):
        if not fp.pre_check() or not fp.pre_start():
            raise RuntimeError(f"{fp.__name__} pre-check failed")

    rc.limit_resources()
    rc.start()


def find_best_match(user_image: str) -> tuple[str | None, float]:
    face_data = get_face_info(user_image)
    if face_data is None:
        return None, 0.0
    
    query_vector = face_data["search_vector"].tolist()

    client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
    result = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=1,
        with_payload=True,
        score_threshold=0.5
    )

    if not result or not result.points:
        return None, 0.0

    top = result.points[0]
    
    best_path = top.payload.get("path") if top.payload else None
    return best_path, float(top.score)


if __name__ == "__main__":
    user_img = "input/s28.jpeg"

    best_match_path, score = find_best_match(user_img)
    
    if best_match_path:
        output_file = "output/result_final_roop.jpg"
        run_roop_swap(user_img, best_match_path, output_file)
        print(best_match_path)
        print("Done")
    else:
        print("False")
