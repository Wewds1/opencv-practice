import os 
import cv2
import numpy as np
import random


INPUT_DIR = r"output_datasets/classification/5h"
OUTPUT_DIR = r"extracted_augmentations/5h_augmented"
TARGET_COUNT = 1000
os.makedirs(OUTPUT_DIR, exist_ok = True)


#========= AUGMENTATION FUNCTIIONS ============


def random_rotation(image):
    angle = random.randint(-180, 180)
    h, w = image.shape[:2]
    M = cv2.getRotationMatrix2D((w//2, h//2), angle, 1)
    return cv2.warpAffine(image, M, (w, h))

def random_flip(image):
    return cv2.flip(image, random.choice([-1, 0, 1]))

def random_brightness(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    factor = random.uniform(0.6 , 1.4)
    hsv[:,:,2] = np.clip(hsv[:,:,2] * factor, 0, 255)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

def random_contrast(image):
    alpha = random.uniform(0.6, 1.4)
    beta = random.randint(-30, 30)
    return cv2.convertScaleAbs(image, alpha=alpha, beta=beta)

def random_gamma(image):
    gamma = random.uniform(0.7, 1.5)
    invGamma = 1.0/ gamma
    table = np.array([((i / 255.0) ** invGamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
    return cv2.LUT(image, table)

def apply_clahe(image):
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l,a,b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    cl = clahe.apply(l)
    merged = cv2.merge((cl,a,b))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

def random_blur(image):
    if random.choice([True, False]):
        return cv2.GaussianBlur(image, (5,5), 0)
    else: 
        return cv2.medianBlur(image, 5)
    
def random_compression(image):
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), random.randint(30, 100)]
    _, enc = cv2.imencode('.jpg', image, encode_param)
    return cv2.imdecode(enc, 1)

def random_noise(image):
    noise = np.random.randint(0, 25, image.shape, dtype='uint8')
    return cv2.add(image, noise)

def random_crop_pad(image, target_size = (61, 47)):
    h, w = image.shape[:2]
    th, tw = target_size

    if h < th or w < tw:
        pad_h = max(0, th - h)
        pad_w = max(0, tw - w)

        image = cv2.copyMakeBorder(image, pad_h // 2, pad_h - pad_h//2, pad_w //2, pad_w - pad_w//2, cv2.BORDER_CONSTANT, value=[0,0,0] )
    image = cv2.resize(image, (tw,th))
    return image

AUGMENTATIONS = [
    random_rotation,
    random_flip,
    random_brightness,
    random_contrast,
    random_gamma,
    apply_clahe,
    random_blur,
    random_compression,
    random_noise,]

def augment(image):
    augs = random.sample(AUGMENTATIONS, k=random.randint(2,4))
    for aug in augs:
        image = aug(image)
    return random_crop_pad(image)

images = [f for f in os.listdir(INPUT_DIR)if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
count = 0
while count < TARGET_COUNT:
    image_file = random.choice(images)
    img = cv2.imread(os.path.join(INPUT_DIR, image_file))
    if img is None:
        continue
    aug_img = augment(img)
    cv2.imwrite(os.path.join(OUTPUT_DIR, f"aug_{count}.jpg"), aug_img)
    count +=1 

print(f"Generated {count} augmented images in {OUTPUT_DIR}")