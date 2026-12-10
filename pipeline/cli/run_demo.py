"""
Runnable end-to-end demo.

Uses two placeholder hero images (since real product photos aren't wired
in yet) and runs the full pipeline on the mock backend, so there's
something to click through by Monday. To use real product photos:

    from PIL import Image
    hero_unopened = Image.open("path/to/unopened.jpg")
    hero_opened = Image.open("path/to/opened.jpg")

To point at a real backend once access is sorted out:

    export IMAGE_GEN_BACKEND=bedrock       # or databricks
    python run_demo.py
"""
import os

from PIL import Image, ImageDraw

from pipeline.images.orchestrator import ProductInput, run_pipeline


def _placeholder_hero(label: str, color) -> Image.Image:
    """Stand-in for a real product photo -- swap with Image.open(...) on real files."""
    img = Image.new("RGB", (800, 800), color)
    draw = ImageDraw.Draw(img)
    draw.rectangle([(40, 40), (760, 760)], outline="black", width=4)
    draw.text((60, 60), f"[SAMPLE PHOTO]\n{label}", fill="black")
    return img


def main():
    # Example product -- replace with the real title + product details dict
    product = ProductInput(
        title="Commercial Glue Stick, 12-Pack, Industrial Strength",
        details={
            "category": "glue",
            "dimensions": {"length": "6 in", "width": "2 in", "height": "2 in"},
            "features": [
                "Leak-proof cap",
                "Fast-drying formula",
                "Non-toxic, safe for classroom use",
            ],
        },
        hero_unopened=_placeholder_hero("Unopened", (232, 232, 232)),
        hero_opened=_placeholder_hero("Opened", (212, 227, 212)),
    )

    # skip_validation=True here because the placeholder photos above are flat
    # synthetic rectangles (zero real texture), which fails the sharpness
    # check by design -- that check is exactly what should reject a bad
    # source photo. Drop skip_validation once you're passing in real photos.
    result = run_pipeline(product, skip_validation=True)

    out_dir = "output"
    os.makedirs(out_dir, exist_ok=True)
    for name, img in result.as_dict().items():
        path = os.path.join(out_dir, f"{name}.png")
        img.save(path)
        print(f"saved {path}")


if __name__ == "__main__":
    main()
