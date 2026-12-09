import gzip
import hashlib
import json
from pathlib import Path

import httpx
import numpy as np
import pytest

from meristax.language import ClipBpeTokenizer, SentencePieceTokenizer
from support.hub import REVISION, install_fake_hub, use_manifest
from support.optional import require_extra


def _require_language_extra():
    for module in ("tensorflow", "tensorflow_text"):
        require_extra(module, "language")


def _require_clip_extra():
    for module in ("ftfy", "regex"):
        require_extra(module, "clip")


def test_sentencepiece_token_ids_truncation_and_padding():
    _require_language_extra()
    model_path = Path(__file__).parents[1] / "data" / "tiny_sentencepiece.model"
    tokenizer = SentencePieceTokenizer(path=str(model_path))

    token_ids, padding_mask = tokenizer.encode(["Hello world"], max_length=16)
    expected_ids = [17, 11, 15, 14, 14, 16, 17, 3, 16, 5, 14, 12]
    assert token_ids.tolist() == [expected_ids + [0, 0, 0, 0]]
    assert padding_mask.tolist() == [[0] * len(expected_ids) + [1, 1, 1, 1]]
    assert token_ids.dtype == np.int32
    assert padding_mask.dtype == np.int32

    truncated_ids, truncated_mask = tokenizer.encode(["Hello world"], max_length=4)
    assert truncated_ids.tolist() == [expected_ids[:4]]
    assert truncated_mask.tolist() == [[0, 0, 0, 0]]


def test_sentencepiece_unknown_id_is_not_treated_as_padding():
    _require_language_extra()
    model_path = Path(__file__).parents[1] / "data" / "tiny_sentencepiece.model"
    tokenizer = SentencePieceTokenizer(path=str(model_path))

    token_ids, padding_mask = tokenizer.encode(["☃"], max_length=8, lowercase=False)
    valid_length = int(np.sum(padding_mask[0] == 0))

    assert valid_length > 0
    assert 0 in token_ids[0, :valid_length]
    assert padding_mask[0, :valid_length].tolist() == [0] * valid_length


class _FakeResponse:
    def __init__(self, content: bytes, headers=None, history=()):
        self.content = content
        self.headers = headers or {}
        self.history = list(history)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def raise_for_status(self):
        pass

    def iter_bytes(self, chunk_size=None):
        for start in range(0, len(self.content), chunk_size):
            yield self.content[start : start + chunk_size]


def _downloader():
    # ``download`` does not use instance state; skip the TensorFlow-backed constructor.
    return object.__new__(SentencePieceTokenizer)


def _serve(monkeypatch, response):
    """Answer every ``httpx.stream`` request with *response*, recording its URL."""

    requests_made = []

    def stream(method, url, **kwargs):
        assert method == "GET"
        assert kwargs["follow_redirects"] is True
        requests_made.append(url)
        return response

    monkeypatch.setattr(httpx, "stream", stream)
    return requests_made


def test_tokenizer_cache_is_keyed_by_full_url(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    contents = {
        "https://example.test/rev-a/tok.model": b"revision a",
        "https://example.test/rev-b/tok.model": b"revision b",
    }
    monkeypatch.setattr(
        httpx, "stream", lambda method, url, **kwargs: _FakeResponse(contents[url])
    )

    paths = [
        _downloader().download(url, expected_sha256=hashlib.sha256(content).hexdigest())
        for url, content in contents.items()
    ]

    assert paths[0] != paths[1]
    assert [path.read_bytes() for path in paths] == list(contents.values())
    assert all(path.is_relative_to(tmp_path / ".cache" / "meristax") for path in paths)


@pytest.mark.parametrize(
    "source",
    [{"identifier": "sentencepiece_tips"}, {"url": "https://example.test/t.model"}],
)
def test_missing_language_extra_fails_before_downloading(tmp_path, monkeypatch, source):
    monkeypatch.setenv("HOME", str(tmp_path))

    def missing_extra():
        raise ImportError("language extra missing")

    def unexpected_download(*args, **kwargs):
        raise AssertionError("download attempted without the language extra")

    monkeypatch.setattr(
        "meristax.language.tokenizers._require_tensorflow_text", missing_extra
    )
    monkeypatch.setattr(httpx, "stream", unexpected_download)
    monkeypatch.setattr("meristax._hub.download_single_file", unexpected_download)

    with pytest.raises(ImportError, match="language extra missing"):
        SentencePieceTokenizer(**source)


class _FakeSentencepieceTokenizer:
    def __init__(self, model, **kwargs):
        self.model = model


@pytest.fixture
def fake_tensorflow_text(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    module = type("tensorflow_text", (), {})
    module.SentencepieceTokenizer = _FakeSentencepieceTokenizer
    monkeypatch.setattr(
        "meristax.language.tokenizers._require_tensorflow_text", lambda: (None, module)
    )


@pytest.mark.parametrize(
    ("source", "given"),
    [
        ({}, "none"),
        (
            {"identifier": "sentencepiece_tips", "url": "https://example.test/t.model"},
            "identifier, url",
        ),
        ({"url": "https://example.test/t.model", "path": "t.model"}, "url, path"),
    ],
)
def test_sentencepiece_takes_exactly_one_source(fake_tensorflow_text, source, given):
    with pytest.raises(
        ValueError, match=f"exactly one of identifier, url or path; got {given}"
    ):
        SentencePieceTokenizer(**source)


def _publish_tokenizer(tmp_path, monkeypatch, content: bytes, *, pinned: bytes):
    """Serve *content* as the ``text/sentencepiece.model`` of a fake Hub
    repository, and pin the SHA-256 of *pinned* for it in the manifest."""

    hub = install_fake_hub(tmp_path, monkeypatch)
    directory = tmp_path / "text"
    directory.mkdir(exist_ok=True)
    (directory / "sentencepiece.model").write_bytes(content)
    hub.publish("RhizomeResearch/tips", directory, subfolder="text")
    entry = {
        "repo_id": "RhizomeResearch/tips",
        "subfolder": "text",
        "revision": REVISION,
        "files": {"text/sentencepiece.model": hashlib.sha256(pinned).hexdigest()},
    }
    use_manifest(monkeypatch, tokenizers={"sentencepiece_tips": entry})
    return hub


def test_sentencepiece_identifier_loads_the_file_the_manifest_pins(
    fake_tensorflow_text, tmp_path, monkeypatch
):
    hub = _publish_tokenizer(tmp_path, monkeypatch, b"model", pinned=b"model")
    _serve(monkeypatch, _FakeResponse(b"never fetched by URL"))

    tokenizer = SentencePieceTokenizer(identifier="sentencepiece_tips")

    assert tokenizer.tokenizer.model == b"model"
    assert hub.downloads == [
        ("RhizomeResearch/tips", "text/sentencepiece.model", REVISION, False)
    ]


def test_sentencepiece_identifier_rejects_a_file_that_differs_from_its_pin(
    fake_tensorflow_text, tmp_path, monkeypatch
):
    _publish_tokenizer(tmp_path, monkeypatch, b"tampered", pinned=b"model")

    with pytest.raises(ValueError, match="does not match its trusted SHA-256"):
        SentencePieceTokenizer(identifier="sentencepiece_tips")


def test_sentencepiece_identifier_hashes_the_bytes_it_loads(
    fake_tensorflow_text, tmp_path, monkeypatch
):
    replaced = tmp_path / "sentencepiece.model"
    replaced.write_bytes(b"replaced after verification")
    monkeypatch.setattr(
        "meristax._hub.download_single_file",
        lambda name: (replaced, hashlib.sha256(b"model").hexdigest()),
    )

    with pytest.raises(ValueError, match="checksum mismatch"):
        SentencePieceTokenizer(identifier="sentencepiece_tips")


def test_sentencepiece_stale_pinned_cache_is_downloaded_again(
    fake_tensorflow_text, tmp_path, monkeypatch
):
    _publish_tokenizer(tmp_path, monkeypatch, b"old model", pinned=b"old model")
    SentencePieceTokenizer(identifier="sentencepiece_tips")

    hub = _publish_tokenizer(tmp_path, monkeypatch, b"new model", pinned=b"new model")
    tokenizer = SentencePieceTokenizer(identifier="sentencepiece_tips")

    assert tokenizer.tokenizer.model == b"new model"
    assert [force for *_, force in hub.downloads] == [False, True]


def test_sentencepiece_unpublished_identifier_fails_before_any_download(
    fake_tensorflow_text, tmp_path, monkeypatch
):
    hub = install_fake_hub(tmp_path, monkeypatch)
    use_manifest(monkeypatch)

    with pytest.raises(ValueError, match="'sentencepiece_tips' is not published"):
        SentencePieceTokenizer(identifier="sentencepiece_tips")
    assert hub.downloads == []


def test_sentencepiece_identifier_rejects_expected_sha256(fake_tensorflow_text):
    with pytest.raises(ValueError, match="expected_sha256 applies to url= and path="):
        SentencePieceTokenizer(
            identifier="sentencepiece_tips", expected_sha256="0" * 64
        )


def test_sentencepiece_download_without_a_trusted_digest_is_rejected(
    fake_tensorflow_text, monkeypatch
):
    _serve(monkeypatch, _FakeResponse(b"model", headers={"ETag": '"not-a-digest"'}))

    with pytest.raises(ValueError, match="expected_sha256"):
        SentencePieceTokenizer(url="https://example.com/tokenizer.model")
    assert not _cached_tokenizers()


def test_sentencepiece_download_verifies_and_reuses_its_cache(
    fake_tensorflow_text, monkeypatch
):
    url = "https://example.com/tokenizer.model"
    requests_made = _serve(monkeypatch, _FakeResponse(b"model"))

    tokenizer = SentencePieceTokenizer(
        url=url, expected_sha256=hashlib.sha256(b"model").hexdigest()
    )
    assert tokenizer.tokenizer.model == b"model"
    assert SentencePieceTokenizer(url=url).tokenizer.model == b"model"
    assert requests_made == [url]

    (cached,) = _cached_tokenizers()
    cached.write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum mismatch"):
        SentencePieceTokenizer(url=url)


def _cached_tokenizers():
    return list(Path("~/.cache/meristax/tokenizers").expanduser().rglob("*.model"))


def _seed_tokenizer_cache(url, content):
    # Download once with the digest, then drop the checksum record as an
    # earlier release, which kept none, would have left the cache.
    _downloader().download(url, expected_sha256=hashlib.sha256(content).hexdigest())
    (cached,) = _cached_tokenizers()
    cached.with_name(f"{cached.name}.sha256").unlink()
    return cached


def test_sentencepiece_cache_without_a_trusted_digest_is_rejected(
    fake_tensorflow_text, monkeypatch
):
    url = "https://example.com/tokenizer.model"
    requests_made = _serve(monkeypatch, _FakeResponse(b"model"))
    _seed_tokenizer_cache(url, b"model")

    with pytest.raises(ValueError, match="No trusted SHA-256.*expected_sha256"):
        SentencePieceTokenizer(url=url)
    assert requests_made == [url]


def test_sentencepiece_cache_verified_with_a_digest_is_trusted_without_one_later(
    fake_tensorflow_text, monkeypatch
):
    url = "https://example.com/tokenizer.model"
    requests_made = _serve(monkeypatch, _FakeResponse(b"model"))
    _seed_tokenizer_cache(url, b"model")

    digest = hashlib.sha256(b"model").hexdigest()
    assert SentencePieceTokenizer(url=url, expected_sha256=digest).tokenizer.model == (
        b"model"
    )
    assert SentencePieceTokenizer(url=url).tokenizer.model == b"model"
    assert requests_made == [url]


def test_sentencepiece_oversized_cache_is_downloaded_again_with_a_digest(
    fake_tensorflow_text, monkeypatch
):
    url = "https://example.com/tokenizer.model"
    _serve(monkeypatch, _FakeResponse(b"x" * 10))
    _downloader().download(url, expected_sha256=hashlib.sha256(b"x" * 10).hexdigest())
    monkeypatch.setattr("meristax.language.tokenizers._MAX_TOKENIZER_BYTES", 8)

    with pytest.raises(ValueError, match="size limit"):
        SentencePieceTokenizer(url=url)

    requests_made = _serve(monkeypatch, _FakeResponse(b"model"))
    tokenizer = SentencePieceTokenizer(
        url=url, expected_sha256=hashlib.sha256(b"model").hexdigest()
    )
    assert tokenizer.tokenizer.model == b"model"
    assert requests_made == [url]
    (cached,) = _cached_tokenizers()
    assert cached.read_bytes() == b"model"


def test_sentencepiece_loads_the_cached_bytes_it_verified(
    fake_tensorflow_text, monkeypatch
):
    from meristax.language import tokenizers

    url = "https://example.com/tokenizer.model"
    _serve(monkeypatch, _FakeResponse(b"model"))
    _downloader().download(url, expected_sha256=hashlib.sha256(b"model").hexdigest())
    verify = tokenizers.verify_cached_file

    def verify_then_replace(path, *args, **kwargs):
        verified = verify(path, *args, **kwargs)
        path.write_bytes(b"replaced after verification")
        return verified

    monkeypatch.setattr(tokenizers, "verify_cached_file", verify_then_replace)
    assert SentencePieceTokenizer(url=url).tokenizer.model == b"model"


def test_sentencepiece_download_enforces_size_limit(fake_tensorflow_text, monkeypatch):
    content = b"x" * 10
    _serve(
        monkeypatch,
        _FakeResponse(content, headers={"ETag": hashlib.sha256(content).hexdigest()}),
    )
    monkeypatch.setattr("meristax.language.tokenizers._MAX_TOKENIZER_BYTES", 4)

    with pytest.raises(ValueError, match="size limit"):
        SentencePieceTokenizer(url="https://example.com/tokenizer.model")
    assert not _cached_tokenizers()


@pytest.mark.parametrize("matches", [True, False])
def test_sentencepiece_local_path_is_checked_against_expected_sha256(
    fake_tensorflow_text, tmp_path, matches
):
    path = tmp_path / "tokenizer.model"
    path.write_bytes(b"local model")
    digest = hashlib.sha256(b"local model" if matches else b"other").hexdigest()

    if matches:
        tokenizer = SentencePieceTokenizer(path=str(path), expected_sha256=digest)
        assert tokenizer.tokenizer.model == b"local model"
    else:
        with pytest.raises(ValueError, match="checksum mismatch"):
            SentencePieceTokenizer(path=str(path), expected_sha256=digest)


@pytest.mark.parametrize("checked", [True, False])
def test_sentencepiece_local_path_is_bounded_by_the_size_limit(
    fake_tensorflow_text, tmp_path, monkeypatch, checked
):
    path = tmp_path / "tokenizer.model"
    path.write_bytes(b"local model")
    digest = hashlib.sha256(b"local model").hexdigest() if checked else None
    monkeypatch.setattr("meristax.language.tokenizers._MAX_TOKENIZER_BYTES", 4)

    with pytest.raises(ValueError, match="size limit"):
        SentencePieceTokenizer(path=str(path), expected_sha256=digest)


def test_sentencepiece_download_reads_the_digest_from_the_redirect(
    fake_tensorflow_text, monkeypatch
):
    redirect = _FakeResponse(
        b"",
        headers={"X-Linked-Etag": f'"{hashlib.sha256(b"model").hexdigest()}"'},
    )
    _serve(
        monkeypatch,
        _FakeResponse(b"model", headers={"ETag": f'"{"b" * 64}"'}, history=[redirect]),
    )

    tokenizer = SentencePieceTokenizer(url="https://example.com/tokenizer.model")
    assert tokenizer.tokenizer.model == b"model"


CLIP_START = 49406
CLIP_END = 49407
A_PHOTO_OF_A_CAT = [CLIP_START, 320, 1125, 539, 320, 2368, CLIP_END]


def test_clip_tokenizer_token_ids_and_padding_mask():
    _require_clip_extra()

    token_ids, padding_mask = ClipBpeTokenizer().encode(["a photo of a cat"])

    assert token_ids.shape == padding_mask.shape == (1, 32)
    assert token_ids.dtype == np.int32
    assert padding_mask.dtype == np.bool_
    assert token_ids[0].tolist() == A_PHOTO_OF_A_CAT + [0] * 25
    assert padding_mask[0].tolist() == [False] * 7 + [True] * 25


@pytest.mark.parametrize(
    "text",
    ["A PHOTO OF A CAT", "  a\tphoto\n of   a cat ", "a photo of a &#99;at"],
)
def test_clip_tokenizer_cleans_case_whitespace_and_html(text):
    _require_clip_extra()

    token_ids, _ = ClipBpeTokenizer().encode([text])

    assert token_ids[0, :7].tolist() == A_PHOTO_OF_A_CAT


def test_clip_tokenizer_encodes_accents_and_emoji():
    _require_clip_extra()

    token_ids, _ = ClipBpeTokenizer().encode(["Tom's Café &amp; 😀"])

    assert token_ids[0, :7].tolist() == [
        CLIP_START,
        2435,
        568,
        15304,
        261,
        7334,
        CLIP_END,
    ]


def test_clip_tokenizer_truncation_keeps_the_end_token():
    _require_clip_extra()
    tokenizer = ClipBpeTokenizer()

    token_ids, padding_mask = tokenizer.encode(["a " * 40, "cat"])

    assert token_ids[0].tolist() == [CLIP_START] + [320] * 30 + [CLIP_END]
    assert not padding_mask[0].any()
    assert padding_mask[1].tolist() == [False] * 3 + [True] * 29


def test_clip_tokenizer_marks_real_token_id_zero_as_valid():
    _require_clip_extra()

    token_ids, padding_mask = ClipBpeTokenizer().encode(["!@#$%^&*()"])

    valid = token_ids[0, ~padding_mask[0]]
    assert 0 in valid.tolist()
    assert valid[-1] == CLIP_END


def test_clip_tokenizer_reads_merges_from_path_and_honors_context_length(tmp_path):
    _require_clip_extra()
    path = tmp_path / "merges.txt.gz"
    path.write_bytes(gzip.compress(b"#version: 0.2\nc a\nca t</w>"))

    token_ids, padding_mask = ClipBpeTokenizer(context_length=5, path=str(path)).encode(
        ["cat"]
    )

    # 512 byte symbols, then the merges "ca" and "cat</w>", then the special tokens.
    assert token_ids[0].tolist() == [514, 513, 515, 0, 0]
    assert padding_mask[0].tolist() == [False, False, False, True, True]


def test_clip_tokenizer_rejects_a_single_string():
    _require_clip_extra()

    with pytest.raises(TypeError, match="sequence of strings"):
        ClipBpeTokenizer().encode("a photo of a cat")


def test_clip_tokenizer_matches_the_reference_ids():
    _require_clip_extra()
    data = Path(__file__).parents[1] / "data"
    reference = json.loads((data / "clip_tokenizer_reference.json").read_text())

    tokenizer = ClipBpeTokenizer(
        context_length=reference["context_length"],
        path=str(data / "tiny_clip_bpe.txt.gz"),
    )
    token_ids, padding_mask = tokenizer.encode(reference["corpus"])

    np.testing.assert_array_equal(token_ids, np.asarray(reference["ids"]))
    assert not padding_mask[:, 0].any()
