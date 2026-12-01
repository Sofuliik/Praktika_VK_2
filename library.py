import hashlib
import io
import json
import os
import re
import time
import zlib
from collections import Counter
from functools import cached_property
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np
import onnxruntime
import snowballstemmer
from docx import Document
from huggingface_hub import hf_hub_download
from pypdf import PdfReader
from tokenizers import Tokenizer


MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
REVISION = "e8f8c211226b894fcb81acc59f3b34ba3efd5f42"
SCHEMA = "regulations-1"
ALIAS = "docs"
CHUNK_TOKENS = 108
OVERLAP_TOKENS = 22
DATA = Path("data")
SUPPORTED = (".md", ".docx", ".pdf")
STEMMER = snowballstemmer.stemmer("russian")
STOP_WORDS = set(
    "а без бы был была были было в во вот все где для до его ее если и из или к как какой когда кто ли "
    "мне мы на над не него нет но о об он она они от по под при про с со так там то только тут у чем "
    "что это этот я".split()
)


def request(base_url, method, path, body=None, missing=False, timeout=25):
    data = None if body is None else json.dumps(body, ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = Request(base_url + path, data=data, headers=headers, method=method)
    try:
        with urlopen(req, timeout=timeout) as response:
            return json.load(response)
    except HTTPError as error:
        if missing and error.code == 404:
            return None
        details = error.read(1000).decode(errors="replace")
        raise RuntimeError(f"{method} {path}: HTTP {error.code}: {details}") from error


def qdrant(method, path, body=None, missing=False):
    response = request(os.environ["QDRANT_URL"], method, path, body, missing)
    return None if response is None else response["result"]


def wait_for_qdrant():
    for _ in range(25):
        try:
            qdrant("GET", "/collections")
            return
        except URLError:
            time.sleep(1)
    raise RuntimeError("Qdrant не ответил. Проверь docker compose logs qdrant")


class Encoder:
    @cached_property
    def tokenizer(self):
        tokenizer = Tokenizer.from_file(hf_hub_download(MODEL, "tokenizer.json", revision=REVISION))
        tokenizer.no_truncation()
        tokenizer.no_padding()
        return tokenizer

    @cached_property
    def onnx(self):
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 2
        path = hf_hub_download(MODEL, "onnx/model.onnx", revision=REVISION)
        return onnxruntime.InferenceSession(path, options, providers=["CPUExecutionProvider"])

    def vectors(self, texts):
        self.tokenizer.enable_truncation(128)
        self.tokenizer.enable_padding(pad_id=self.tokenizer.token_to_id("<pad>"), pad_token="<pad>")
        try:
            batch = self.tokenizer.encode_batch(texts)
        finally:
            self.tokenizer.no_padding()
            self.tokenizer.no_truncation()
        mask = np.array([item.attention_mask for item in batch], dtype=np.int64)
        inputs = {
            "input_ids": np.array([item.ids for item in batch], dtype=np.int64),
            "attention_mask": mask,
            "token_type_ids": np.array([item.type_ids for item in batch], dtype=np.int64),
        }
        actual = {item.name: inputs[item.name] for item in self.onnx.get_inputs()}
        hidden = self.onnx.run(["last_hidden_state"], actual)[0]
        means = (hidden * mask[:, :, None]).sum(axis=1) / mask.sum(axis=1, keepdims=True)
        lengths = np.linalg.norm(means, axis=1, keepdims=True)
        return (means / np.maximum(lengths, 1e-12)).tolist()

    def split(self, text):
        offsets = self.tokenizer.encode(text, add_special_tokens=False).offsets
        word_starts = {
            i for i, (left, _) in enumerate(offsets)
            if left == 0 or text[left - 1].isspace() or text[left:left + 1].isspace()
        }
        start = 0
        while start < len(offsets):
            end = min(start + CHUNK_TOKENS, len(offsets))
            if end < len(offsets):
                for i in range(end - 1, end - 18, -1):
                    if text[offsets[i][0]:offsets[i][1]] in {".", "!", "?", "…"}:
                        end = i + 1
                        break
                else:
                    end = next((i for i in range(end, end - 9, -1) if i in word_starts), end)
            yield text[offsets[start][0]:offsets[end - 1][1]].strip()
            if end == len(offsets):
                return
            overlap_start = end - OVERLAP_TOKENS
            start = next(
                (i for i in range(overlap_start, overlap_start - 9, -1) if i in word_starts),
                overlap_start,
            )


def normalize(lines):
    text = "\n".join(lines)
    text = re.sub(r"(?<=\w)\u00ad\s*\n\s*(?=\w)", "", text)
    return " ".join(text.replace("\u00ad", "").split())


def load_sources():
    """Читает все документы из data/docs и считает общий хеш версии."""
    folder = DATA / "docs"
    if not folder.is_dir():
        raise ValueError("Нет папки data/docs. См. README.md.")
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in SUPPORTED)
    if not files:
        raise ValueError("Положи документы (.md, .docx, .pdf) в data/docs/.")
    digest = hashlib.sha256()
    digest.update(f"{SCHEMA}:{REVISION}:{CHUNK_TOKENS}:{OVERLAP_TOKENS}".encode())
    documents = []
    for source in files:
        raw = source.read_bytes()
        digest.update(source.name.encode())
        digest.update(hashlib.sha256(raw).digest())
        documents.append((source.name, raw))
    return digest.hexdigest(), documents


def clean_markdown(line):
    line = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", line)   # [текст](ссылка) -> текст
    line = re.sub(r"^\s*[-*+]\s+", "", line)                 # маркер списка
    line = re.sub(r"[*`>]+", "", line)                       # **жирный**, `код`, цитаты
    return line.strip()


def markdown_passages(filename, text):
    """Режем markdown по заголовкам: H1 = название документа, остальные = разделы."""
    title = Path(filename).stem
    titled = False
    section = "Введение"
    lines = []
    for line in text.splitlines():
        match = re.match(r"^(#{1,6})\s+(.*\S)\s*$", line)
        if match:
            if lines:
                yield filename, title, section, normalize(lines)
            lines = []
            heading = clean_markdown(match.group(2))
            if len(match.group(1)) == 1 and not titled:
                title, titled = heading, True
                section = "Введение"
            else:
                section = heading
        else:
            cleaned = clean_markdown(line)
            if cleaned:
                lines.append(cleaned)
    if lines:
        yield filename, title, section, normalize(lines)


def docx_passages(filename, raw):
    title = Path(filename).stem
    section = "Введение"
    lines = []
    for paragraph in Document(io.BytesIO(raw)).paragraphs:
        if not paragraph.text.strip():
            continue
        if paragraph.style.name.startswith(("Heading", "Заголовок")):
            if lines:
                yield filename, title, section, normalize(lines)
            section = paragraph.text.strip()
            lines = []
        else:
            lines.append(paragraph.text)
    if lines:
        yield filename, title, section, normalize(lines)


def pdf_passages(filename, raw):
    title = Path(filename).stem
    for number, page in enumerate(PdfReader(io.BytesIO(raw)).pages, start=1):
        text = normalize((page.extract_text() or "").splitlines())
        if text:
            yield filename, title, number, text


def passages(filename, raw):
    """Возвращает (файл, название документа, раздел или страница, текст)."""
    suffix = Path(filename).suffix.lower()
    if suffix == ".md":
        yield from markdown_passages(filename, raw.decode("utf-8-sig"))
    elif suffix == ".docx":
        yield from docx_passages(filename, raw)
    elif suffix == ".pdf":
        yield from pdf_passages(filename, raw)
    else:
        raise ValueError(f"Неподдерживаемый формат {filename}")


def searchable(payload):
    """Текст для индексации: название документа и раздел помогают поиску."""
    place = payload["location"] if isinstance(payload["location"], str) else ""
    head = f"{payload['doc']}. {place}. " if place else f"{payload['doc']}. "
    return head + payload["text"]


def terms(text):
    clean = text.casefold().replace("ё", "е")
    words = re.findall(r"[^\W_]+", clean, flags=re.UNICODE)
    return STEMMER.stemWords([word for word in words if word not in STOP_WORDS])


def sparse_vector(stems, average_length=None):
    counts = Counter(zlib.crc32(stem.encode()) for stem in stems)
    ids = sorted(counts)
    if average_length is None:
        return {"indices": ids, "values": [1.0] * len(ids)}
    k1, b = 1.2, 0.75
    norm = k1 * (1 - b + b * len(stems) / max(average_length, 1))
    weights = [(k1 + 1) * counts[key] / (counts[key] + norm) for key in ids]
    return {"indices": ids, "values": weights}