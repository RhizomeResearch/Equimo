import gzip
import hashlib
import html
import importlib.resources
import io
import itertools
import math
import os
from collections.abc import Sequence
from pathlib import Path
from urllib.parse import urlparse

import numpy as np

from meristax import _hub
from meristax._io import (
    atomic_file,
    copy_response,
    read_verified,
    require_sha256,
    response_sha256,
    validate_sha256,
    verify_cached_file,
    write_sha256_record,
)

# SentencePiece models are a few megabytes at most.
_MAX_TOKENIZER_BYTES = 64 * 1024 * 1024

_CLIP_VOCABULARY_FILE = "bpe_simple_vocab_16e6.txt.gz"
# The vocabulary file lists more merges than the 49,408 tokens CLIP uses:
# 512 byte symbols, 48,894 merges and the two special tokens.
_CLIP_MAX_MERGES = 49152 - 256 - 2
_CLIP_START_TOKEN = "<|startoftext|>"
_CLIP_END_TOKEN = "<|endoftext|>"
_CLIP_TOKEN_PATTERN = (
    r"<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d"
    r"|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+"
)


def _fetch_tokenizer(url: str, expected_sha256: str | None) -> tuple[Path, bytes]:
    """Return the cached path of the tokenizer at *url* and the bytes verified there."""
    if not (url.startswith(("http://", "https://"))):
        raise ValueError("Tokenizer URL must start with http:// or https://.")
    if expected_sha256 is not None:
        expected_sha256 = validate_sha256(expected_sha256, label="expected_sha256")

    fname = Path(urlparse(url).path).name
    # Key the cache by the full URL so a pinned repository revision never reuses
    # a same-named file downloaded from another revision or host.
    url_digest = hashlib.sha256(url.encode()).hexdigest()[:16]
    model_file_path = (
        Path("~/.cache/meristax/tokenizers").expanduser() / url_digest / fname
    )

    if model_file_path.exists():
        with model_file_path.open("rb") as handle:
            content = handle.read(_MAX_TOKENIZER_BYTES + 1)
        if len(content) <= _MAX_TOKENIZER_BYTES:
            if verify_cached_file(model_file_path, expected_sha256, content=content):
                return model_file_path, content
        elif expected_sha256 is None:
            # With a trusted digest an oversized file is stale like any other
            # mismatch; without one, nothing says what should replace it.
            raise ValueError(
                f"Cached tokenizer {model_file_path!s} exceeds the "
                f"{_MAX_TOKENIZER_BYTES}-byte size limit. Delete the file to "
                "download it again."
            )

    # Imported on first download so importing Meristax never pays for it.
    import httpx

    with httpx.stream("GET", url, follow_redirects=True, timeout=60) as response:
        response.raise_for_status()
        trusted_checksum = expected_sha256 or response_sha256(response)
        if trusted_checksum is None:
            raise ValueError(
                f"No trusted SHA-256 digest for {url}: the server sent no "
                "SHA-256 ETag. Pass expected_sha256."
            )
        buffer = io.BytesIO()
        actual_checksum = copy_response(
            response, buffer, _MAX_TOKENIZER_BYTES, label=f"Download for {url}"
        )
    require_sha256(actual_checksum, trusted_checksum, label=f"Tokenizer {url}")
    content = buffer.getvalue()

    with atomic_file(model_file_path) as temporary:
        temporary.write_bytes(content)
        write_sha256_record(model_file_path, actual_checksum, source=temporary)
    return model_file_path, content


def _require_tensorflow_text():
    try:
        import tensorflow as tf
        import tensorflow_text
    except ImportError as exc:
        raise ImportError(
            "`tensorflow` and `tensorflow_text` are required for language "
            "tokenizers. Install Meristax with the 'language' extra (for example, "
            'pip install "meristax[language]").'
        ) from exc
    return tf, tensorflow_text


def _require_clip():
    try:
        import ftfy
        import regex
    except ImportError as exc:
        raise ImportError(
            "`ftfy` and `regex` are required for the CLIP tokenizer. Install "
            "Meristax with the 'clip' extra (for example, "
            'pip install "meristax[clip]").'
        ) from exc
    return ftfy, regex


class SentencePieceTokenizer:
    """SentencePiece tokenizer wrapper used by Meristax language checkpoints."""

    def __init__(
        self,
        identifier: str | None = None,
        url: str | None = None,
        path: str | os.PathLike[str] | None = None,
        expected_sha256: str | None = None,
    ):
        """Load a published, downloaded or local SentencePiece model.

        Pass exactly one source:

        - *identifier*: a tokenizer this release publishes, such as
          ``"sentencepiece_tips"``. It is fetched into the Hugging Face cache
          at the commit this release pins and checked against the pinned
          SHA-256.
        - *url*: an ``http://`` or ``https://`` file, cached under
          ``~/.cache/meristax/tokenizers`` and checked against
          *expected_sha256*, else against the SHA-256 the server sends as its
          ETag.
        - *path*: a local file, checked against *expected_sha256* when given.

        Raises:
            ValueError: If not exactly one source is given, *expected_sha256*
                is given with *identifier*, *identifier* is not published in
                this release, or the file does not match its trusted SHA-256.
            FileNotFoundError: If *path* does not exist.
            ImportError: If the ``language`` extra is not installed.
        """
        sources = {"identifier": identifier, "url": url, "path": path}
        given = [name for name, value in sources.items() if value]
        if len(given) != 1:
            raise ValueError(
                "Pass exactly one of identifier, url or path; got "
                f"{', '.join(given) or 'none'}."
            )
        if identifier and expected_sha256 is not None:
            raise ValueError(
                "expected_sha256 applies to url= and path=: a published tokenizer "
                "is checked against the SHA-256 this release pins."
            )
        _, tensorflow_text = _require_tensorflow_text()

        if url:
            _, model = _fetch_tokenizer(url, expected_sha256)
        else:
            if identifier:
                # download_single_file checked the cached file, but it can
                # change before it is read, so the bytes loaded are hashed again.
                file, expected_sha256 = _hub.download_single_file(identifier)
                label = f"Tokenizer {identifier!r}"
            else:
                assert path is not None
                file, label = Path(path).expanduser(), f"Tokenizer {path!s}"
                if expected_sha256 is not None:
                    expected_sha256 = validate_sha256(
                        expected_sha256, label="expected_sha256"
                    )
            model = bytes(
                read_verified(
                    file, expected_sha256, max_bytes=_MAX_TOKENIZER_BYTES, label=label
                )
            )
        self.tokenizer = tensorflow_text.SentencepieceTokenizer(
            model=model, add_eos=False, add_bos=False
        )

    def download(self, url: str, expected_sha256: str | None = None) -> Path:
        """Download and cache the tokenizer file at *url*.

        The file must match ``expected_sha256`` or, without it, the SHA-256 the
        server sends as its ETag. A cached file that does not match
        ``expected_sha256`` is downloaded again; without it, the cached file
        must match the digest recorded when it was downloaded.
        """
        model_file_path, _ = _fetch_tokenizer(url, expected_sha256)
        return model_file_path

    def encode(self, input_text, max_length: int = 64, lowercase: bool = True):
        """Return ``(token_ids, padding_mask)`` arrays.

        ``padding_mask`` uses ``1`` for padding tokens and ``0`` for valid
        tokens, matching :class:`TextTransformerEncoder`.
        """
        tf, _ = _require_tensorflow_text()
        text = tf.strings.lower(input_text) if lowercase else input_text
        ragged_tokens = self.tokenizer.tokenize(text)
        token_lengths = ragged_tokens.row_lengths()
        tokens = ragged_tokens.to_tensor(default_value=0)
        curr_len = tokens.shape[1]
        if curr_len > max_length:
            tokens = tokens[:, :max_length]
        else:
            padding_len = max_length - curr_len
            tokens = tf.pad(tokens, [[0, 0], [0, padding_len]], constant_values=0)
        valid_lengths = tf.minimum(token_lengths, max_length)
        padding_mask = 1 - tf.sequence_mask(
            valid_lengths,
            maxlen=max_length,
            dtype=tf.int32,
        )
        return tokens.numpy(), padding_mask.numpy()


# The CLIP helpers below and ClipBpeTokenizer are adapted from OpenAI CLIP's
# clip/simple_tokenizer.py (https://github.com/openai/CLIP), MIT License,
# Copyright (c) 2021 OpenAI.
def _clip_byte_encoder() -> dict[int, str]:
    """Map every byte to a printable character, so BPE never sees whitespace."""
    printable = [
        *range(ord("!"), ord("~") + 1),
        *range(ord("¡"), ord("¬") + 1),
        *range(ord("®"), ord("ÿ") + 1),
    ]
    characters = printable[:]
    remapped = 0
    for byte in range(256):
        if byte not in printable:
            printable.append(byte)
            characters.append(256 + remapped)
            remapped += 1
    return dict(zip(printable, map(chr, characters), strict=True))


def _clip_symbol_pairs(word: tuple[str, ...]) -> set[tuple[str, str]]:
    return set(itertools.pairwise(word))


def _clip_merge_pair(word: tuple[str, ...], pair: tuple[str, str]) -> tuple[str, ...]:
    first, second = pair
    merged = []
    index = 0
    while index < len(word):
        if word[index : index + 2] == (first, second):
            merged.append(first + second)
            index += 2
        else:
            merged.append(word[index])
            index += 1
    return tuple(merged)


class ClipBpeTokenizer:
    """CLIP byte-level BPE tokenizer producing fixed-length token sequences.

    Reads the CLIP vocabulary shipped with Meristax, or the gzipped merges file at
    ``path``. Requires the ``clip`` extra.
    """

    def __init__(
        self, context_length: int = 32, path: str | os.PathLike[str] | None = None
    ):
        _, regex = _require_clip()
        vocabulary = (
            importlib.resources.files("meristax.language")
            / "data"
            / _CLIP_VOCABULARY_FILE
            if path is None
            else Path(path).expanduser()
        )
        lines = gzip.decompress(vocabulary.read_bytes()).decode("utf-8").split("\n")
        merges = [tuple(line.split()) for line in lines[1 : _CLIP_MAX_MERGES + 1]]

        self.context_length = context_length
        self._byte_encoder = _clip_byte_encoder()
        symbols = list(self._byte_encoder.values())
        symbols += [symbol + "</w>" for symbol in symbols]
        symbols += ["".join(merge) for merge in merges]
        symbols += [_CLIP_START_TOKEN, _CLIP_END_TOKEN]
        self._token_ids = {symbol: index for index, symbol in enumerate(symbols)}
        self._merge_ranks = {merge: rank for rank, merge in enumerate(merges)}
        self._bpe_cache = {
            _CLIP_START_TOKEN: [_CLIP_START_TOKEN],
            _CLIP_END_TOKEN: [_CLIP_END_TOKEN],
        }
        self._pattern = regex.compile(_CLIP_TOKEN_PATTERN, regex.IGNORECASE)

    def _bpe(self, token: str) -> list[str]:
        if token in self._bpe_cache:
            return self._bpe_cache[token]

        word = (*token[:-1], token[-1] + "</w>")
        pairs = _clip_symbol_pairs(word)
        while pairs:
            best = min(pairs, key=lambda pair: self._merge_ranks.get(pair, math.inf))
            if best not in self._merge_ranks:
                break
            word = _clip_merge_pair(word, best)
            pairs = _clip_symbol_pairs(word)

        self._bpe_cache[token] = list(word)
        return self._bpe_cache[token]

    def _encode_text(self, text: str) -> list[int]:
        ftfy, regex = _require_clip()
        text = html.unescape(html.unescape(ftfy.fix_text(text))).strip()
        text = regex.sub(r"\s+", " ", text).strip().lower()

        token_ids = []
        for token in self._pattern.findall(text):
            encoded = "".join(self._byte_encoder[b] for b in token.encode("utf-8"))
            token_ids.extend(self._token_ids[symbol] for symbol in self._bpe(encoded))
        return token_ids

    def encode(self, texts: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(token_ids, padding_mask)`` arrays of shape ``(N, context_length)``.

        ``padding_mask`` uses ``True`` for padding. Sequences carry the start and
        end tokens; longer texts are truncated with the end token kept.
        """
        if isinstance(texts, str):
            raise TypeError("encode expects a sequence of strings, not a single str.")

        start_id = self._token_ids[_CLIP_START_TOKEN]
        end_id = self._token_ids[_CLIP_END_TOKEN]
        token_ids = np.zeros((len(texts), self.context_length), dtype=np.int32)
        padding_mask = np.ones((len(texts), self.context_length), dtype=bool)
        for row, text in enumerate(texts):
            sequence = [start_id, *self._encode_text(text), end_id]
            if len(sequence) > self.context_length:
                sequence = [*sequence[: self.context_length - 1], end_id]
            token_ids[row, : len(sequence)] = sequence
            padding_mask[row, : len(sequence)] = False
        return token_ids, padding_mask
