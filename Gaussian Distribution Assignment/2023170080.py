from collections import Counter
from matplotlib.backends.backend_pdf import PdfPages

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd  
import cv2
import os

color_counter = Counter()
#TRIED many factors,1024th size is the best for this dataset

for i in range(31):
  data_path = f"train/masks/{i}.png"
  mask = cv2.imread(data_path)

  #downsample the mask to reduce the number of pixels to process, 1/(32*32) of the original size
  
  rgb_mask = cv2.cvtColor(mask, cv2.COLOR_BGR2RGB)[::32, ::32]

  unique_colors, counts = np.unique(
      rgb_mask.reshape(-1, 3), axis=0, return_counts=True
  )
  #filter out colors that are too similar (difference between max and min is less than 30)
  
  for color, count in zip(unique_colors, counts):
    if int(np.max(color)) - int(np.min(color)) > 30:
      rgb_tuple = tuple(int(c) for c in color)
      color_counter[rgb_tuple] += int(count)

top_5_colors = [color for color, _ in color_counter.most_common(5)]
ordered_colors = [
    top_5_colors[0],  # 1: road_surface (Blue)
    top_5_colors[2],  # 2: marking (Yellow)
    top_5_colors[4],  # 3: road_sign (Red)
    top_5_colors[3],  # 4: car (Orange)
    top_5_colors[1],  # 5: background (Purple)
]
color_to_class = {color: idx for idx, color in enumerate(ordered_colors, start=1)}
#print("Color to Class Mapping:", color_to_class)

#print("Top 5 Mask Colors:", top_5_colors)

#print(f"Total unique colors found: {set_of_colors}")

X_list = []
y_list = []

for i in range(31):
  # 1)reading both the image and its corresponding mask
  img_path = f"train/images/{i}.png"  
  mask_path = f"train/masks/{i}.png"

  img_rgb = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
  mask_rgb = cv2.cvtColor(cv2.imread(mask_path), cv2.COLOR_BGR2RGB)

  # 2) making a class mask based on the color mapping
  class_mask = np.zeros(mask_rgb.shape[:2], dtype=np.uint8)
  for color, class_id in color_to_class.items():
    class_mask[np.all(mask_rgb == color, axis=-1)] = class_id

  # 3) Extracting valid pixels (where class_id > 0) and appending to the lists
  # 0 -> background, so we only want pixels with class_id > 0 as we want everything except the background
  valid_pixels = class_mask > 0
  X_list.append(img_rgb[valid_pixels])
  y_list.append(class_mask[valid_pixels])

# 4) combining all the valid pixels from all images into a single training dataset
X_train = np.vstack(X_list)  # Shape: (Total_Pixels, 3)
y_train = np.concatenate(y_list)  # Shape: (Total_Pixels,)

#print("X_train shape:", X_train.shape)
#print("y_train shape:", y_train.shape)

#bayes rule: gaussian naive bayes
#priors
class_prior = Counter(y_train)
dict(class_prior)
class_prior = {k: v / len(y_train) for k, v in class_prior.items()}
class_prior = dict(sorted(class_prior.items()))  # Sort by class label

#means and variances for each class
means = {}
variances = {}

for class_id in range(1, 6):  
  class_pixels = X_train[y_train == class_id]
  means[class_id] = np.mean(class_pixels, axis=0)
  variances[class_id] = np.var(class_pixels, axis=0) # + 1e-6 #(to avoid division by zero)

print("Means per class:", means)
print("Variances per class:", variances)
print("Class Priors:", class_prior)


def gaussian_pdf(x, mean, var):
  coeff = 1 / np.sqrt(2 * np.pi * var)
  exponent = np.exp(-((x - mean) ** 2) / (2 * var))
  return coeff * exponent


#testing the model on test images
test_folder = "test"
test_files = sorted([
    f
    for f in os.listdir(test_folder)
    if f.lower().endswith((".png", ".jpg", ".jpeg", ".jfif"))
])



with PdfPages("2023170080.pdf") as pdf:
  for file_name in test_files:
    img_path = os.path.join(test_folder, file_name)
    test_img = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
    h, w, _ = test_img.shape
    X_test = test_img.reshape(-1, 3).astype(np.float64)

    scores = []
    for class_id in range(1, 6):
      prob = np.prod(
          gaussian_pdf(X_test, means[class_id], variances[class_id]), axis=1
      )
      scores.append(prob * class_prior[class_id])

    scores = np.column_stack(scores)
    predicted_mask = (np.argmax(scores, axis=1) + 1).reshape(h, w)
    road_output = np.where(predicted_mask == 1, 255, 0).astype(np.uint8)

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))

    axes[0].imshow(test_img)
    axes[0].set_title(f"Original: {file_name}", fontsize=12)
    axes[0].axis("off")

    axes[1].imshow(road_output, cmap="gray")
    axes[1].set_title(f"Road Segmentation: {file_name}", fontsize=12)
    axes[1].axis("off")

    plt.tight_layout()
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)