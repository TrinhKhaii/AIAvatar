import cv2
import numpy as np
from insightface.app import FaceAnalysis


class FaceUtils:
    _instance = None
    @staticmethod
    def get_instance():
        if FaceUtils._instance is None:
            FaceUtils._instance = FaceAnalysis(
                name="buffalo_l",
                providers=['CUDAExecutionProvider', 'CPUExecutionProvider'],
                allowed_modules=['detection', 'landmark_2d_106', 'landmark_3d_68']
            )
            FaceUtils._instance.prepare(ctx_id=0, det_size=(640, 640))

        return FaceUtils._instance


def normalize_vector(v):
    norm = np.linalg.norm(v)
    if norm == 0: return v
    return v / norm


def get_face_info(image_source):
    if isinstance(image_source, str):
        img = cv2.imread(image_source)
    elif isinstance(image_source, np.ndarray):
        img = image_source
    else:
        return None 
    
    if img is None: return None
    app = FaceUtils.get_instance()
    faces = app.get(img)

    if len(faces) == 0:
        return None
    face = sorted(faces, key=lambda x: (x.bbox[2]-x.bbox[0]) * (x.bbox[3]-x.bbox[1]), reverse=True)[0]

    pose = np.array(face.pose, dtype="float32")

    landmarks = np.array(face.landmark_2d_106, dtype="float32")

    centroid = np.mean(landmarks, axis=0)
    centered = landmarks - centroid
    scale = np.sqrt(np.mean(np.sum(centered**2, axis=1)))
    if scale == 0: scale = 1.0
    normalized_landmarks = (centered / scale).flatten()

    search_vector = np.concatenate([pose * 2.0, normalized_landmarks])
    return {
        "search_vector": search_vector,
        "bbox": face.bbox,
        "kps": face.kps,
        "landmarks_106": landmarks,
        "score": face.det_score
    }


if __name__ == "__main__":
    input_path = "input/s2.jpeg"
    data = get_face_info(input_path)
    if data:
        print(data["search_vector"])
        img_debug = cv2.imread(input_path)
        bbox = data["bbox"].astype(int)
        landmarks = data["landmarks_106"].astype(int)
        kps = data["kps"].astype(int)

        cv2.rectangle(img_debug, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (0, 255, 0), 2)
        for i, point in enumerate(landmarks):
            cv2.circle(img_debug, (point[0], point[1]), 3, (0, 255, 255), -1)
        for point in kps:
            cv2.circle(img_debug, (point[0], point[1]), 3, (0,0,255), -1)

        margin = 50
        x1 = max(0, bbox[0] - margin)
        y1 = max(0, bbox[1] - margin)
        x2 = min(img_debug.shape[1], bbox[2] + margin)
        y2 = min(img_debug.shape[0], bbox[3] + margin)


        face_crop = img_debug[y1:y2, x1:x2]

        output_filename = "debug_face_result.jpg"
        cv2.imwrite(output_filename, face_crop)

        print(f"vector: {len(data['search_vector'])}")
        print(f"5 điểm kps cho Roop: {data['kps'].shape}")
    else:
        print("No face.")