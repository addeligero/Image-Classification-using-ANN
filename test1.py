import os
import numpy as np
import pandas as pd
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import cv2


image_folder = '0-9'

image_filenames = ['9.PNG','8.PNG','7.PNG','6.PNG','5.PNG','4.PNG','3.PNG','2.PNG','1.PNG','0.PNG']

processed_images = []

for filename in image_filenames:
    img_path = os.path.join(image_folder, filename)
    
    # Load image in grayscale
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    
    # Resize 
    img = cv2.resize(img, (28, 28))
    
  
    # invert
    img = 255 - img

    # Flatten to 1D array 
    img_flattened = img.flatten()

    processed_images.append(img_flattened)


column_names = [f'pixel{i}' for i in range(784)]

# Create DataFrame with correct column names
df = pd.DataFrame(processed_images, columns=column_names)

# Save to CSV
df.to_csv('test1.csv', index=False)

print("✅ test1.csv created successfully with shape:", df.shape)
