from dataclasses import dataclass
from pathlib import Path

import numpy as np

from mini_vla_cl.config import RGB_SIZE
from mini_vla_cl.env.expert import RawTransition
from mini_vla_cl.model.encoder import Encoder


@dataclass
class EmbeddedTransition:
    image_emb: np.ndarray
    text_emb: np.ndarray
    action: int
    skill_id: str
    rgb: np.ndarray | None = None


def resize_rgb(rgb: np.ndarray, size: int = RGB_SIZE) -> np.ndarray:
    arr = np.asarray(rgb)
    if arr.shape == (size, size, 3) and arr.dtype == np.uint8:
        return arr
    from PIL import Image

    img = Image.fromarray(arr).convert("RGB").resize((size, size))
    return np.asarray(img, dtype=np.uint8)


def embed_transitions(
    raw: list[RawTransition], encoder: Encoder, batch_size: int = 16
) -> list[EmbeddedTransition]:
    out: list[EmbeddedTransition] = []
    for i in range(0, len(raw), batch_size):
        chunk = raw[i : i + batch_size]
        images = encoder.encode_images([t.rgb for t in chunk])
        texts = encoder.encode_texts([t.mission for t in chunk])
        for j, t in enumerate(chunk):
            out.append(
                EmbeddedTransition(
                    image_emb=np.asarray(images[j], dtype=np.float32),
                    text_emb=np.asarray(texts[j], dtype=np.float32),
                    action=t.action,
                    skill_id=t.skill_id,
                    rgb=resize_rgb(t.rgb),
                )
            )
    return out


def save_embedded(path: Path, rows: list[EmbeddedTransition]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        np.savez_compressed(
            path,
            image_emb=np.zeros((0, 0), dtype=np.float32),
            text_emb=np.zeros((0, 0), dtype=np.float32),
            action=np.zeros((0,), dtype=np.int64),
            skill_id=np.array([], dtype=object),
            rgb=np.zeros((0, RGB_SIZE, RGB_SIZE, 3), dtype=np.uint8),
        )
        return
    payload = dict(
        image_emb=np.stack([r.image_emb for r in rows]),
        text_emb=np.stack([r.text_emb for r in rows]),
        action=np.array([r.action for r in rows], dtype=np.int64),
        skill_id=np.array([r.skill_id for r in rows], dtype=object),
    )
    if all(r.rgb is not None for r in rows):
        payload["rgb"] = np.stack([r.rgb for r in rows])
    np.savez_compressed(path, **payload)


def load_embedded(path: Path) -> list[EmbeddedTransition]:
    data = np.load(path, allow_pickle=True)
    images = data["image_emb"]
    texts = data["text_emb"]
    actions = data["action"]
    skills = data["skill_id"]
    rgbs = data["rgb"] if "rgb" in data.files else None
    return [
        EmbeddedTransition(
            image_emb=np.asarray(images[i], dtype=np.float32),
            text_emb=np.asarray(texts[i], dtype=np.float32),
            action=int(actions[i]),
            skill_id=str(skills[i]),
            rgb=None if rgbs is None else np.asarray(rgbs[i], dtype=np.uint8),
        )
        for i in range(len(actions))
    ]
