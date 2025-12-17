import os
import cv2
import torch
import numpy as np
from PIL import Image
from torchvision import transforms
from facexlib.parsing import init_parsing_model
from facexlib.utils.misc import img2tensor


class BiSeNetParser:
    def __init__(self, device='cuda'):
        self.device = device
        print("--- Đang tải model BiSeNet (face-parsing.PyTorch) ---")
        self.net = init_parsing_model(model_name='bisenet', device=self.device)
        self.net.eval()

    def get_parsing_map(self, img_input):
        if isinstance(img_input, str):
            image = cv2.imread(img_input)
            if image is None: raise ValueError(f"Không tìm thấy ảnh: {img_input}")
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        elif isinstance(img_input, Image.Image):
            image = np.array(img_input)
        
        h, w, _ = image.shape
        img_resized = cv2.resize(image, (512, 512), interpolation=cv2.INTER_LINEAR)
        img_tensor = img2tensor(img_resized / 255., bgr2rgb=False, float32=True)
        
        normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        
        img_tensor = normalize(img_tensor).unsqueeze(0).to(self.device)

        with torch.no_grad():
            out = self.net(img_tensor)[0]

        parsing_map = out.squeeze(0).cpu().numpy().argmax(0)

        parsing_map_resized = cv2.resize(parsing_map.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
        
        return parsing_map_resized, image
    
    def get_face_only_mask(self, image_source):
        parsing_map, original_img = self.get_parsing_map(image_source)
        face_labels = [1,2,3,4,5,6,7,8,9,10,11,12,13]
        full_mask = np.zeros_like(parsing_map, dtype=np.uint8)
        for lb in face_labels:
            full_mask[parsing_map == lb] = 255

        full_mask = cv2.GaussianBlur(full_mask, (15,15), 0)
        return Image.fromarray(full_mask)


    def get_smart_mask(self, image_source):
        parsing_map, original_img = self.get_parsing_map(image_source)
        full_mask = np.zeros_like(parsing_map)
        parts_to_keep = [1,2,3,4,5,6,7,8,9,10,11,12,13,17]
        # 13 moi
        # 14 co 
        # 15 ??? 
        # 16 ao 
        for label in parts_to_keep:
            full_mask[parsing_map == label] = 255
            
        full_mask = cv2.GaussianBlur(full_mask.astype(np.uint8), (15, 15), 0)
        
        return Image.fromarray(full_mask)

    
# --- TEST CODE ---
if __name__ == "__main__":
    os.makedirs("output", exist_ok=True)
    input_path = "input/image copy 4.png" 
    
    if not os.path.exists(input_path):
        print(f"Error: File '{input_path}' not exist!")
    else:
        parser = BiSeNetParser(device='cuda')
        
        mask = parser.get_smart_mask(input_path)
        mask.save("output/debug_bisenet_mask.png")

        img_pil = Image.open(input_path).convert("RGBA")
        mask_l = mask.convert("L")
        clean_head = Image.new("RGBA", img_pil.size, (0, 0, 0, 0))
        clean_head.paste(img_pil, (0, 0), mask_l)
        clean_head.save("output/clean_input_for_controlnet.png")
