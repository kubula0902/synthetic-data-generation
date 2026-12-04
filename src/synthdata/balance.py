"""Meeting 1: the two classical ways to add Egyptian Mau training examples.

Both functions are yours to write; `uv run synth-train --method oversample` or
`--method augment` uses them.
"""

import random
from PIL import Image
import torchvision.transforms.v2 as T


def oversample(
    minority_photos: list[str], budget: int, rng: random.Random
) -> list[str]:
    """Choose which Egyptian Mau training photos to repeat.

    Return a list of exactly `budget` names taken from `minority_photos`; names
    may repeat. Repeat the photos as evenly as possible and use `rng` for every
    random choice, so a run can be reproducible from its seed.
    """
    n = len(minority_photos)
    full_repeats = budget // n
    remainder = budget % n

    # Kopiujemy bazowe zdjęcia tyle razy, ile pełnych powtórzeń mieści się w budżecie
    chosen = minority_photos * full_repeats

    # Pozostałą część losujemy bez powtórzeń za pomocą przekazanego rng (dla powtarzalności seedów)
    if remainder > 0:
        chosen.extend(rng.sample(minority_photos, remainder))

    return chosen


# Zdefiniowane transformacje zgodne z torchvision v2
_augment_transform = T.Compose([
    T.RandomHorizontalFlip(p=0.5),
    T.RandomRotation(degrees=30),
    T.ColorJitter(brightness=0.35, contrast=0.35, saturation=0.35, hue=0.05),
    T.RandomResizedCrop(size=(224, 224), scale=(0.7, 1.0), antialias=True),
])


def augment(image: Image.Image) -> Image.Image:
    """Return a randomly transformed copy of one Egyptian Mau training photo.

    The training script calls this every time an added copy is loaded, so each
    epoch sees a new variant. Typical choices are crops, flips, rotations, and
    colour changes from `torchvision.transforms`. Keep the cat recognisable.
    """
    # torchvision v2 przyjmuje i zwraca obiekt PIL Image
    return _augment_transform(image)