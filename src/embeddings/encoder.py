"""Offline vector operations and the batched text-to-embedding handoff."""

import hashlib
import math
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field

from src.schemas.repository import SourceID
from src.schemas.retrieval import CodeChunk

Vector = tuple[float, ...]


def _finite_vector(values: Sequence[float]) -> Vector:
    if isinstance(values, (str, bytes, bytearray)) or not len(values):
        raise ValueError("a vector must be a nonempty numeric sequence")
    result = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (float, int)):
            raise TypeError("vector components must be real numbers")
        try:
            component = float(value)
        except OverflowError as exc:
            raise ValueError("vector component exceeds the finite float range") from exc
        if not math.isfinite(component):
            raise ValueError("vector components must be finite")
        result.append(component)
    return tuple(result)


def dot_product(left: Sequence[float], right: Sequence[float]) -> float:
    """Sum coordinate products for two finite vectors of the same dimension."""
    a, b = _finite_vector(left), _finite_vector(right)
    if len(a) != len(b):
        raise ValueError("vector dimensions must match")
    try:
        result = math.fsum(x * y for x, y in zip(a, b, strict=True))
    except (OverflowError, ValueError) as exc:
        raise ValueError("dot product exceeds the finite float range") from exc
    if not math.isfinite(result):
        raise ValueError("dot product exceeds the finite float range")
    return result


def magnitude(values: Sequence[float]) -> float:
    """Return the Euclidean length, including zero for a nonempty zero vector."""
    length = math.hypot(*_finite_vector(values))
    if not math.isfinite(length):
        raise ValueError("magnitude exceeds the finite float range")
    return length


def normalize(values: Sequence[float]) -> Vector:
    """Return a unit vector. Scaling first also handles subnormal components."""
    vector = _finite_vector(values)
    scale = max(map(abs, vector))
    if scale == 0:
        raise ValueError("a zero vector has no direction")
    scaled = tuple(value / scale for value in vector)
    length = math.hypot(*scaled)
    return tuple(value / length for value in scaled)


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    """Return the signed cosine, clamping rounding error at the unit endpoints."""
    similarity = dot_product(normalize(left), normalize(right))
    return min(1.0, max(-1.0, similarity))


@dataclass(frozen=True)
class EncoderSpec:
    """Identity shared by query and document vectors in this encoding space."""

    model: str
    revision: str
    dimension: int
    normalization: str = field(default="l2", init=False)

    def __post_init__(self) -> None:
        if not self.model.strip() or not self.revision.strip():
            raise ValueError("model and revision must be nonblank")
        if type(self.dimension) is not int or self.dimension < 1:
            raise ValueError("dimension must be a positive integer")


@dataclass(frozen=True)
class ChunkEmbedding:
    chunk_id: SourceID
    vector: Vector
    spec: EncoderSpec


class TextEncoder(ABC):
    """Providers declare their space and return one raw row per input, in order."""

    spec: EncoderSpec

    @abstractmethod
    def _encode_batch(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
        """Encode nonblank texts without changing their order."""

    def _vectors(self, texts: Sequence[str]) -> list[Vector]:
        if not texts:
            return []
        for text in texts:
            if not isinstance(text, str) or not text.strip():
                raise ValueError("encoder input must be nonblank text")
        rows = self._encode_batch(texts)
        if len(rows) != len(texts):
            raise ValueError("encoder must return one vector per input")
        vectors = []
        for row in rows:
            if len(row) != self.spec.dimension:
                raise ValueError(
                    "encoder output dimension differs from its specification"
                )
            vectors.append(normalize(row))
        return vectors

    def encode_text(self, text: str) -> Vector:
        """Encode a single query or document with the same policy as a batch."""
        return self._vectors([text])[0]

    def encode_chunks(self, chunks: Sequence[CodeChunk]) -> list[ChunkEmbedding]:
        """Encode one caller-sized batch. Keep its original order and chunk IDs."""
        vectors = self._vectors([chunk.text for chunk in chunks])
        return [
            ChunkEmbedding(chunk.chunk_id, vector, self.spec)
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]


class FakeEncoder(TextEncoder):
    """Hash all UTF-8 bytes with BLAKE2b-128. No tokenizer or truncation."""

    spec = EncoderSpec(model="fake-blake2b", revision="v1", dimension=16)

    def _encode_batch(self, texts: Sequence[str]) -> list[Vector]:
        rows = []
        for text in texts:
            digest = hashlib.blake2b(text.encode("utf-8"), digest_size=16).digest()
            # Odd signed coordinates guarantee a nonzero row for every digest.
            rows.append(tuple(float(2 * byte - 255) for byte in digest))
        return rows
