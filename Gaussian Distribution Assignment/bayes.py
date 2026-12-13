import numpy as np
import cv2
from matplotlib.colors import rgb_to_hsv
import matplotlib.pyplot as plt



method = "hist"  # options: "gaussian" or "hist"
bins = 50            # for histogram mode
dataset_path = "Skin_NonSkin.txt"
test_image_path = "face.png"

print("Loading dataset...")
data = np.loadtxt(dataset_path, dtype=int)
BGR = data[:, :3]
labels = data[:, 3]

# Convert to HSV and extract hue
RGB = BGR[:, [2, 1, 0]] / 255.0
HSV = rgb_to_hsv(RGB.reshape(-1, 1, 3)).reshape(-1, 3)
hue = HSV[:, 0] * 360  # hue in degrees

# Labels: 1 = skin, 0 = non-skin
y = (labels == 1).astype(int)
X = hue.reshape(-1, 1)

print(f"Dataset loaded: {len(X)} samples")

print(f"Training using {method} likelihood...")

# Separate by class
skin_hue = X[y == 1].flatten()
nonskin_hue = X[y == 0].flatten()

if method == "gaussian":
    # Gaussian parameters
    model = {
        "skin": {
            "prior": len(skin_hue) / len(X),
            "mean": np.mean(skin_hue),
            "var": np.var(skin_hue)
        },
        "non_skin": {
            "prior": len(nonskin_hue) / len(X),
            "mean": np.mean(nonskin_hue),
            "var": np.var(nonskin_hue)
        }
    }

    def likelihood(x, mean, var):
        return (1 / np.sqrt(2 * np.pi * var)) * np.exp(- (x - mean)**2 / (2 * var))

elif method == "hist":
    # Histogram-based likelihoods
    hist_skin, edges_skin = np.histogram(skin_hue, bins=bins, range=(0, 360), density=True)
    hist_nonskin, edges_nonskin = np.histogram(nonskin_hue, bins=bins, range=(0, 360), density=True)
    centers = 0.5 * (edges_skin[:-1] + edges_skin[1:])

    model = {
        "skin": {"prior": len(skin_hue) / len(X), "hist": hist_skin, "centers": centers},
        "non_skin": {"prior": len(nonskin_hue) / len(X), "hist": hist_nonskin, "centers": centers}
    }

    def likelihood(x, hist, centers):
        # Find nearest histogram bin
        idx = np.searchsorted(centers, x, side="right") - 1
        return hist[idx]

else:
    raise ValueError("Invalid method. Choose 'gaussian' or 'hist'.")

# Visualizations
x_vals = np.linspace(0, 360, 500)

if method == "gaussian":
    p_skin = model["skin"]["prior"] * likelihood(x_vals, model["skin"]["mean"], model["skin"]["var"])
    p_nonskin = model["non_skin"]["prior"] * likelihood(x_vals, model["non_skin"]["mean"], model["non_skin"]["var"])
else:
    p_skin = model["skin"]["prior"] * likelihood(x_vals, model["skin"]["hist"], model["skin"]["centers"])
    p_nonskin = model["non_skin"]["prior"] * likelihood(x_vals, model["non_skin"]["hist"], model["non_skin"]["centers"])

plt.figure(figsize=(10, 5))
plt.plot(x_vals, p_skin, color="orange", label="Skin likelihood × prior")
plt.plot(x_vals, p_nonskin, color="blue", label="Non-skin likelihood × prior")
plt.title(f"P(x|C) × P(C) using {method.capitalize()} likelihoods")
plt.xlabel("Hue (degrees)")
plt.ylabel("Weighted Probability Density")
plt.legend()
plt.show()


img = cv2.imread(test_image_path)
H, W, _ = img.shape
RGB_img = img[:, :, [2, 1, 0]] / 255.0
HSV_img = rgb_to_hsv(RGB_img)
hue_img = HSV_img[:, :, 0] * 360
X_img = hue_img.flatten()

# Compute probabilities for each pixel
if method == "gaussian":
    p_skin_img = model["skin"]["prior"] * likelihood(X_img, model["skin"]["mean"], model["skin"]["var"])
    p_nonskin_img = model["non_skin"]["prior"] * likelihood(X_img, model["non_skin"]["mean"], model["non_skin"]["var"])
else:
    p_skin_img = model["skin"]["prior"] * likelihood(X_img, model["skin"]["hist"], model["skin"]["centers"])
    p_nonskin_img = model["non_skin"]["prior"] * likelihood(X_img, model["non_skin"]["hist"], model["non_skin"]["centers"])

# Classification: pick class with higher posterior (ignore P(x) denominator)
mask = (p_skin_img > p_nonskin_img).astype(np.uint8).reshape(H, W)

plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.title("Original Image")
plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
plt.axis("off")

plt.subplot(1, 2, 2)
plt.title(f"Skin Mask ({method.capitalize()} Naive Bayes)")
plt.imshow(mask, cmap="gray")
plt.axis("off")
plt.show()
