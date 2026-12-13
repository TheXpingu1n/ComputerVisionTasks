import numpy as np
import cv2
import matplotlib.pyplot as plt
from matplotlib.colors import rgb_to_hsv

# Each row = B, G, R, Label (1 = skin, 2 = non-skin)
data = np.loadtxt("Skin_NonSkin.txt", dtype=int)

BGR = data[:, :3]
labels = data[:, 3]

# Convert BGR -> RGB
RGB = BGR[:, [2, 1, 0]] / 255.0

# Convert RGB -> HSV and take only Hue
HSV = rgb_to_hsv(RGB.reshape(-1, 1, 3)).reshape(-1, 3)
hue = HSV[:, 0] * 360  # hue in degrees

# Prepare data for training
X = hue.astype(np.float32).reshape(-1, 1)
y = (labels == 1).astype(np.int32)  # 1 for skin, 0 for non-skin

print("Loaded dataset:", X.shape, "samples")

nb = cv2.ml.NormalBayesClassifier_create()
nb.train(X, cv2.ml.ROW_SAMPLE, y)

print("Model trained successfully.")

img = cv2.imread("face.png")
if img is None:
    raise FileNotFoundError("Could not read 'face.jpg'. Place an image in the same folder.")

H, W, _ = img.shape

# Convert to Hue channel
RGB = img[:, :, [2, 1, 0]] / 255.0
HSV = rgb_to_hsv(RGB)
hue_img = HSV[:, :, 0] * 360

# Flatten image hue into feature matrix
X_img = hue_img.reshape(-1, 1).astype(np.float32)

# Predict using trained classifier
_, y_pred = nb.predict(X_img)

# Reshape predictions back to image
mask = y_pred.reshape(H, W)

# ---------------------------------------------------
# 4. Display results
# ---------------------------------------------------
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.title("Original Image")
plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
plt.axis("off")

plt.subplot(1, 2, 2)
plt.title("Skin Mask (OpenCV Normal Bayes)")
plt.imshow(mask, cmap="gray")
plt.axis("off")
plt.show()
