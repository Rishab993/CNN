import base64
import binascii
import io

import numpy as np

from PIL import Image, ImageOps

MAX_IMAGE_BYTES = 1_000_000
MAX_IMAGE_PIXELS = 1_000_000


def preprocess_image(image_data):

    # Remove base64 header
    if "," in image_data:
        image_data = image_data.split(",", 1)[1]

    # Decode image
    try:
        image_bytes = base64.b64decode(
            image_data,
            validate=True
        )

    except (ValueError, binascii.Error):
        raise ValueError("Invalid image encoding")

    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise ValueError("Image is too large")

    with Image.open(io.BytesIO(image_bytes)) as source:

        if source.width * source.height > MAX_IMAGE_PIXELS:
            raise ValueError("Image dimensions are too large")

        image = source.convert("RGBA")

    # Composite transparent pixels onto black
    background = Image.new(
        "RGBA",
        image.size,
        (0, 0, 0, 255)
    )

    background.alpha_composite(image)

    # Convert to grayscale
    image = background.convert("L")

    # Support black writing on white backgrounds
    pixels = np.asarray(image)

    corners = [
        pixels[0, 0],
        pixels[0, -1],
        pixels[-1, 0],
        pixels[-1, -1]
    ]

    if np.mean(corners) > 127:
        image = ImageOps.invert(image)

    # Identify the handwritten character
    mask = image.point(
        lambda p: 255 if p > 30 else 0
    )

    bbox = mask.getbbox()

    if bbox is None:
        raise ValueError("Canvas is empty")

    # Remove unnecessary surrounding space
    image = image.crop(bbox)

    # Resize while maintaining aspect ratio
    width, height = image.size

    scale = 20.0 / max(width, height)

    new_width = max(1, round(width * scale))
    new_height = max(1, round(height * scale))

    image = image.resize(
        (new_width, new_height),
        Image.Resampling.LANCZOS
    )

    # Centre character on 28x28 image
    canvas = Image.new("L", (28, 28), 0)

    x = (28 - new_width) // 2
    y = (28 - new_height) // 2

    canvas.paste(image, (x, y))

    # Normalise pixel values
    array = np.asarray(
        canvas,
        dtype=np.float32
    ) / 255.0

    # Centre using pixel intensity
    total = array.sum()

    if total <= 0:
        raise ValueError("Canvas is empty")

    rows, cols = np.indices(array.shape)

    centre_y = (rows * array).sum() / total
    centre_x = (cols * array).sum() / total

    shift_x = round(13.5 - centre_x)
    shift_y = round(13.5 - centre_y)

    canvas = canvas.transform(
        (28, 28),
        Image.Transform.AFFINE,
        (1, 0, -shift_x, 0, 1, -shift_y),
        resample=Image.Resampling.BILINEAR,
        fillcolor=0
    )

    array = np.asarray(
        canvas,
        dtype=np.float32
    ) / 255.0

    # Shape: batch, height, width, channels
    model_input = array.reshape(
        1, 28, 28, 1
    )

    # Return preprocessed image for visualisation
    buffer = io.BytesIO()

    canvas.save(buffer, format="PNG")

    preview = base64.b64encode(
        buffer.getvalue()
    ).decode("utf-8")

    return model_input, preview