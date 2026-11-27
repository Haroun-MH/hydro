"""Prototype NumPy du module de fusion intermédiaire."""

from __future__ import annotations

import numpy as np


def fuse(
    temporal: np.ndarray,
    image: np.ndarray,
    image_present: np.ndarray,
    delta_minutes: np.ndarray,
    missing_embedding: np.ndarray,
) -> np.ndarray:
    """Concatène les représentations temporelles et image avec leur masque."""
    temporal = np.asarray(temporal, dtype=np.float32)
    image = np.asarray(image, dtype=np.float32)
    image_present = np.asarray(image_present, dtype=bool).reshape(-1, 1)
    delta_minutes = np.asarray(delta_minutes, dtype=np.float32).reshape(-1, 1)
    missing_embedding = np.asarray(missing_embedding, dtype=np.float32)

    if temporal.ndim != 2 or image.ndim != 2:
        raise ValueError("Les représentations temporelle et image doivent être matricielles.")
    batch_size = temporal.shape[0]
    if temporal.shape[0] != batch_size or image.shape[0] != batch_size:
        raise ValueError("Les deux modalités doivent avoir la même taille de batch.")
    if temporal.shape[1] != missing_embedding.shape[0]:
        raise ValueError("La dimension temporelle doit correspondre à l'embedding absent.")
    if image.shape[1] != missing_embedding.shape[0]:
        raise ValueError("Les représentations temporelle et image doivent avoir 64 dimensions.")

    image_embedding = np.where(
        image_present,
        image,
        missing_embedding[np.newaxis, :],
    )
    delta_feature = np.clip(delta_minutes / 360.0, -1.0, 1.0)
    return np.concatenate([temporal, image_embedding, delta_feature], axis=1)
