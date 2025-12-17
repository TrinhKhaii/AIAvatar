from facenet_pytorch import MTCNN
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np
import torch


class FaceDetection:
    def __init__(self, device=None, min_prob=0.70):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.mtcnn = MTCNN(keep_all=True, device=self.device)
        self.min_prob = float(min_prob)

    def detect_best_bbox(self, img_pil: Image.Image):
        boxes, probs = self.mtcnn.detect(img_pil)
        if boxes is None or len(boxes) == 0:
            return None, None

        probs = np.array(probs, dtype=np.float32)
        best_idx = int(np.argmax(probs))
        best_prob = float(probs[best_idx])
        if best_prob < self.min_prob:
            return None, best_prob

        x1, y1, x2, y2 = boxes[best_idx]
        return (int(x1), int(y1), int(x2), int(y2)), best_prob
    
    def crop_with_padding(self, img_pil: Image.Image, bbox, pad_ratio=0.3, pad_top_ratio=None):
        W, H = img_pil.size
        x1, y1, x2, y2 = bbox
        bw = max(1, x2 - x1)
        bh = max(1, y2 - y1)

        pad_x = int(bw * pad_ratio)
        pad_y = int(bh * pad_ratio)
        if pad_top_ratio is not None:
            pad_top = int(bh * pad_top_ratio)
        else:
            pad_top = pad_y

        nx1 = max(0, x1 - pad_x)
        ny1 = max(0, y1 - pad_top)
        nx2 = min(W - 1, x2 + pad_x)
        ny2 = min(H - 1, y2 + pad_y)

        crop = img_pil.crop((nx1, ny1, nx2, ny2))
        return crop, (nx1, ny1, nx2, ny2)
        

    def detect_best_bbox_and_landmarks(self, img_pil: Image.Image):
        boxes, probs, points = self.mtcnn.detect(img_pil, landmarks=True)
        
        if boxes is None or len(boxes) == 0:
            return None, None, None

        probs = np.array(probs, dtype=np.float32)
        best_idx = int(np.argmax(probs))
        best_prob = float(probs[best_idx])
        
        if best_prob < self.min_prob:
            return None, best_prob, None

        x1, y1, x2, y2 = boxes[best_idx]
        bbox = (int(x1), int(y1), int(x2), int(y2))

        landmarks = points[best_idx] 
        return bbox, best_prob, landmarks
