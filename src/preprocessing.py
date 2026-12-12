
import numpy as np
import torch

from PIL import Image


IMG_HEIGHT = 64


def preprocess_image(image_path):

    image = Image.open(image_path).convert("L")

    original_width, original_height = image.size

    new_width = max(
        1,
        int(original_width * IMG_HEIGHT / original_height)
    )

    image = image.resize(
        (new_width, IMG_HEIGHT),
        Image.Resampling.BILINEAR
    )

    image_array = np.array(image).astype(np.float32)

    image_array = (image_array / 127.5) - 1.0

    image_tensor = torch.from_numpy(image_array)

    image_tensor = image_tensor.unsqueeze(0).unsqueeze(0)

    padded_width = ((new_width + 3) // 4) * 4

    if padded_width > new_width:

        padding = torch.ones(
            (1, 1, IMG_HEIGHT, padded_width - new_width)
        )

        image_tensor = torch.cat(
            [image_tensor, padding],
            dim=3
        )

    return image_tensor, new_width
