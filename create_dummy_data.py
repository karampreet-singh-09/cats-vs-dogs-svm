import cv2
import numpy as np
import os

def create_images(folder, num_images, base_color):
    os.makedirs(folder, exist_ok=True)
    for i in range(num_images):
        img = np.zeros((64, 64, 3), dtype=np.uint8)
        img[:] = base_color
        # add some noise
        noise = np.random.randint(0, 50, (64, 64, 3), dtype=np.uint8)
        img = cv2.add(img, noise)
        cv2.imwrite(os.path.join(folder, f"img_{i}.jpg"), img)

create_images('data/raw/Cat', 50, (200, 150, 100)) # brownish
create_images('data/raw/Dog', 50, (100, 150, 200)) # bluish
print("Generated 50 cat and 50 dog dummy images.")
