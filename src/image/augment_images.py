import os
from tensorflow.keras.preprocessing.image import ImageDataGenerator, load_img, img_to_array

input_folder = "data/images/raw"
output_folder = "data/images/synthetic"

os.makedirs(output_folder, exist_ok=True)

datagen = ImageDataGenerator(
    rotation_range=25,
    width_shift_range=0.12,
    height_shift_range=0.12,
    shear_range=0.12,
    zoom_range=0.15,
    horizontal_flip=True,
    fill_mode="nearest"
)

for file in os.listdir(input_folder):
    if file.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
        img_path = os.path.join(input_folder, file)
        img = load_img(img_path, target_size=(128, 128))
        x = img_to_array(img)
        x = x.reshape((1,) + x.shape)

        count = 0
        for _ in datagen.flow(
            x,
            batch_size=1,
            save_to_dir=output_folder,
            save_prefix="aug",
            save_format="jpg"
        ):
            count += 1
            if count >= 10:
                break

print("Image augmentation complete.")