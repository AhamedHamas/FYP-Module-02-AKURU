from __future__ import annotations

import itertools
import json
import math
import os
import re
import unicodedata
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import regex as regex_lib
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Hybrid scoring weights from the Module 02 proposal.
ALPHA = 0.20  # BiLSTM segmentation confidence
BETA = 0.25   # dictionary validity
GAMMA = 0.10  # corpus frequency
DELTA = 0.15  # error-correction similarity
EPSILON = 0.30  # unigram/bigram context plausibility

# Candidate controls.
SEGMENTATION_BEAM_WIDTH = 5
CORRECTION_TOP_N = 3
CANDIDATE_BEAM_WIDTH = 12
SPAN_REPAIR_BEAM_WIDTH = 5
SPAN_REPAIR_MAX_OOV_TOKENS = 5
SPAN_REPAIR_BONUS = 0.08
SPAN_REPAIR_UNKNOWN_PRESERVE_SCORE = 0.25
MIN_CANDIDATE_SEGMENTATION_CONFIDENCE = 0.20
SAFE_UNKNOWN_REPAIR_BONUS = 0.0
LOCAL_CORRECTION_WITH_OOV_PENALTY = 0.12
SHORT_FRAGMENT_CORRECTION_PENALTY = 0.18
SHORT_FRAGMENT_MAX_GRAPHEMES = 2
HIGH_FREQUENCY_CORRECTION_THRESHOLD = 1000
SPLIT_OPTION_PENALTY = 0.15
OBSERVED_CONTEXT_TRANSITION_BONUS = 0.35
CONTEXT_TRANSITION_STRENGTH_WEIGHT = 0.50
CONTEXT_REPAIR_TOP_N = 20
CONTEXT_REPAIR_MAX_EDIT_DISTANCE = 4.5
TOP_K_RESULTS = 3
MAX_EDIT_DISTANCE = 1.5
MIN_CORRECTION_SCORE = 0.05
UNRESOLVED_OOV_PENALTY = 0.30
ALL_VALID_BONUS = 0.0

DEFAULT_ASSET_ROOT = Path(__file__).resolve().parents[1] / "assets"
ASSET_ROOT = Path(
    os.environ.get("AKURU_ASSET_ROOT", str(DEFAULT_ASSET_ROOT))
).expanduser().resolve()

# Weighted edit-distance defaults.
INSERTION_COST = 1.0
DELETION_COST = 1.0
DEFAULT_SUBSTITUTION_COST = 1.0


def normalize_text(text: Any) -> str:
    """Apply Unicode NFC normalization used across Module 02 assets."""
    return unicodedata.normalize("NFC", str(text))


SINHALA_VOWEL_SIGNS = set("ාැෑිීුූෘෲෙේෛොෝෞ")


def remove_conflicting_sinhala_vowel_signs(text: str) -> str:
    """Keep the first dependent vowel sign in malformed Sinhala grapheme clusters."""
    cleaned_clusters: List[str] = []
    for cluster in regex_lib.findall(r"\X", normalize_text(text)):
        seen_vowel_sign = False
        cleaned_chars: List[str] = []
        for char in cluster:
            if char in SINHALA_VOWEL_SIGNS:
                if seen_vowel_sign:
                    continue
                seen_vowel_sign = True
            cleaned_chars.append(char)
        cleaned_clusters.append("".join(cleaned_chars))
    return normalize_text("".join(cleaned_clusters))


def clean_scriptio_input(text: str) -> str:
    """Normalize malformed Sinhala clusters and remove Scriptio Continua whitespace."""
    normalized = remove_conflicting_sinhala_vowel_signs(normalize_text(text))
    return re.sub(r"\s+", "", normalized)

def resolve_existing_path(relative_path: Union[str, Path]) -> Path:
    """Resolve one required runtime asset from the packaged asset directory."""
    relative_path = Path(relative_path)
    candidate = ASSET_ROOT / relative_path
    if candidate.is_file():
        return candidate

    raise FileNotFoundError(
        f"Required Module 02 runtime asset is missing: {relative_path}. "
        f"Expected file: {candidate}. "
        "Set AKURU_ASSET_ROOT to the directory containing the packaged assets."
    )


MODEL_PATH = resolve_existing_path("bilstm/bilstm_grapheme_best.pt")
VOCAB_PATH = resolve_existing_path("bilstm/grapheme_to_idx.json")
TAG_PATH = resolve_existing_path("bilstm/tag_to_idx.json")
CONFIG_PATH = resolve_existing_path("bilstm/model_config_grapheme.json")
DICTIONARY_SET_PATH = resolve_existing_path("dictionary/dictionary_set.json")
WORD_FREQUENCY_PATH = resolve_existing_path("dictionary/word_frequency.json")
CONTEXT_UNIGRAM_PATH = resolve_existing_path("context/unigram_frequency.json")
CONTEXT_BIGRAM_PATH = resolve_existing_path("context/bigram_frequency.json")
CONFUSION_MATRIX_PATH = resolve_existing_path("error_correction/confusion_matrix.json")


with VOCAB_PATH.open("r", encoding="utf-8") as f:
    grapheme_to_idx: Dict[str, int] = json.load(f)

with TAG_PATH.open("r", encoding="utf-8") as f:
    tag_to_idx: Dict[str, int] = json.load(f)

with CONFIG_PATH.open("r", encoding="utf-8") as f:
    model_config: Dict[str, Any] = json.load(f)

with DICTIONARY_SET_PATH.open("r", encoding="utf-8") as f:
    dictionary_words: List[str] = [normalize_text(word) for word in json.load(f)]

with WORD_FREQUENCY_PATH.open("r", encoding="utf-8") as f:
    word_frequency: Dict[str, int] = {
        normalize_text(word): int(freq)
        for word, freq in json.load(f).items()
    }

with CONTEXT_UNIGRAM_PATH.open("r", encoding="utf-8") as f:
    context_unigram_frequency: Dict[str, int] = {
        normalize_text(word): int(freq)
        for word, freq in json.load(f).items()
    }

with CONTEXT_BIGRAM_PATH.open("r", encoding="utf-8") as f:
    context_bigram_frequency: Dict[str, int] = {
        normalize_text(bigram): int(freq)
        for bigram, freq in json.load(f).items()
    }

dictionary_set = set(dictionary_words)
idx_to_tag = {int(index): tag for tag, index in tag_to_idx.items()}
idx_to_grapheme = {int(index): grapheme for grapheme, index in grapheme_to_idx.items()}
max_frequency = max(word_frequency.values()) if word_frequency else 1
max_context_unigram_frequency = max(context_unigram_frequency.values()) if context_unigram_frequency else 1
max_context_bigram_frequency = max(context_bigram_frequency.values()) if context_bigram_frequency else 1


SINHALA_DEPENDENT_SIGNS = set("්ාැෑිීුූෘෙේෛොෝෞෲෳංඃ")
JOINER_CHARS = {"\u200c", "\u200d"}


def fallback_sinhala_graphemes(text: str) -> List[str]:
    """Fallback tokenizer for Sinhala clusters if regex \\X is unavailable."""
    clusters: List[str] = []
    for char in normalize_text(text):
        if clusters and (char in SINHALA_DEPENDENT_SIGNS or char in JOINER_CHARS):
            clusters[-1] += char
        else:
            clusters.append(char)
    return clusters


def tokenize_graphemes(text: str) -> List[str]:
    """Normalize to NFC and preserve Sinhala grapheme clusters."""
    text = normalize_text(text)
    try:
        return regex_lib.findall(r"\X", text)
    except Exception:
        return fallback_sinhala_graphemes(text)


def tokenize_words(segmented_text: str) -> List[str]:
    """Split a segmented sentence after NFC normalization and whitespace cleanup."""
    segmented_text = re.sub(r"\s+", " ", normalize_text(segmented_text)).strip()
    return segmented_text.split(" ") if segmented_text else []



PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"


class BiLSTMSegmenter(nn.Module):
    """BiLSTM architecture matching the exported Module 02 training checkpoint."""

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 64,
        hidden_dim: int = 128,
        num_tags: int = 4,
        num_layers: int = 2,
        dropout: float = 0.3,
        pad_idx: int = 0,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_idx)
        self.dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            bidirectional=True,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.fc = nn.Linear(hidden_dim * 2, num_tags)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        embedded = self.dropout(self.embedding(x))
        packed = pack_padded_sequence(
            embedded,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        packed_out, _ = self.lstm(packed)
        lstm_out, _ = pad_packed_sequence(
            packed_out,
            batch_first=True,
            total_length=x.size(1),
        )
        return self.fc(self.dropout(lstm_out))


def load_model(model_path: Path = MODEL_PATH) -> BiLSTMSegmenter:
    """Load the trained BiLSTM checkpoint for inference only."""
    model = BiLSTMSegmenter(
        vocab_size=model_config.get("vocab_size", len(grapheme_to_idx)),
        embedding_dim=model_config.get("embedding_dim", 64),
        hidden_dim=model_config.get("hidden_dim", 128),
        num_tags=model_config.get("num_tags", len(tag_to_idx)),
        num_layers=model_config.get("num_layers", 2),
        dropout=model_config.get("dropout", 0.3),
        pad_idx=model_config.get("pad_idx", grapheme_to_idx.get(PAD_TOKEN, 0)),
    ).to(DEVICE)

    checkpoint = torch.load(model_path, map_location=DEVICE)
    state_dict = checkpoint.get("model_state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    model.load_state_dict(state_dict)
    model.eval()
    return model


model = load_model()

VALID_START_TAGS = {"B", "S"}
VALID_END_TAGS = {"E", "S"}
VALID_TRANSITIONS = {
    "B": {"I", "E"},
    "I": {"I", "E"},
    "E": {"B", "S"},
    "S": {"B", "S"},
}


def encode_raw_text(raw_text: str) -> Tuple[List[str], List[int]]:
    """Convert normalized Scriptio Continua text to graphemes and vocabulary ids."""
    graphemes = tokenize_graphemes(clean_scriptio_input(raw_text))
    unk_idx = grapheme_to_idx[UNK_TOKEN]
    ids = [grapheme_to_idx.get(grapheme, unk_idx) for grapheme in graphemes]
    return graphemes, ids


def segment_text(graphemes: Sequence[str], tags: Sequence[str]) -> List[str]:
    """Convert a BIES tag sequence into segmented words."""
    words: List[str] = []
    current_word = ""

    for grapheme, tag in zip(graphemes, tags):
        current_word += grapheme
        if tag in {"E", "S"}:
            words.append(current_word)
            current_word = ""

    if current_word:
        words.append(current_word)
    return words


def get_log_probs(raw_text: str, segmenter: BiLSTMSegmenter = model) -> Tuple[List[str], torch.Tensor]:
    """Run the BiLSTM once and return log probabilities over BIES tags."""
    graphemes, ids = encode_raw_text(raw_text)
    if not ids:
        raise ValueError("Input text is empty after whitespace removal.")

    x = torch.tensor([ids], dtype=torch.long, device=DEVICE)
    lengths = torch.tensor([len(ids)], dtype=torch.long, device=DEVICE)

    with torch.no_grad():
        logits = segmenter(x, lengths)
        log_probs = torch.log_softmax(logits[0, : len(ids)], dim=-1).cpu()
    return graphemes, log_probs


def top_k_bies_decode(log_probs: torch.Tensor, k: int = SEGMENTATION_BEAM_WIDTH) -> List[Dict[str, Any]]:
    """Decode the top-k valid BIES paths using dynamic programming."""
    seq_len, _ = log_probs.shape
    if seq_len == 0:
        return []

    dp: Dict[str, List[Dict[str, Any]]] = {tag: [] for tag in tag_to_idx}
    for tag in VALID_START_TAGS:
        tag_id = tag_to_idx[tag]
        dp[tag].append({"tags": [tag], "log_score": float(log_probs[0, tag_id])})

    for pos in range(1, seq_len):
        next_dp: Dict[str, List[Dict[str, Any]]] = {tag: [] for tag in tag_to_idx}
        for prev_tag, paths in dp.items():
            for path in paths:
                for curr_tag in VALID_TRANSITIONS[prev_tag]:
                    curr_id = tag_to_idx[curr_tag]
                    next_dp[curr_tag].append({
                        "tags": path["tags"] + [curr_tag],
                        "log_score": path["log_score"] + float(log_probs[pos, curr_id]),
                    })

        for tag in next_dp:
            next_dp[tag] = sorted(next_dp[tag], key=lambda item: item["log_score"], reverse=True)[:k]
        dp = next_dp

    completed: List[Dict[str, Any]] = []
    for tag in VALID_END_TAGS:
        completed.extend(dp[tag])

    completed = sorted(completed, key=lambda item: item["log_score"], reverse=True)[:k]
    for item in completed:
        item["avg_log_score"] = item["log_score"] / seq_len
        item["segmentation_confidence"] = math.exp(item["avg_log_score"])
    return completed


def predict_bies(raw_text: str, k: int = SEGMENTATION_BEAM_WIDTH) -> List[Dict[str, Any]]:
    """Predict ranked BIES tag sequences and segmented outputs."""
    graphemes, log_probs = get_log_probs(raw_text)
    decoded_paths = top_k_bies_decode(log_probs, k=k)

    hypotheses: List[Dict[str, Any]] = []
    for rank, path in enumerate(decoded_paths, start=1):
        tag_probabilities = [
            math.exp(float(log_probs[pos, tag_to_idx[tag]]))
            for pos, tag in enumerate(path["tags"])
        ]
        words = segment_text(graphemes, path["tags"])
        hypotheses.append({
            "segmentation_rank": rank,
            "graphemes": graphemes,
            "tags": path["tags"],
            "tag_probabilities": tag_probabilities,
            "words": words,
            "segmented_text": " ".join(words),
            "segmentation_confidence": float(path["segmentation_confidence"]),
            "log_score": float(path["log_score"]),
        })
    return hypotheses

def exists_in_dictionary(word: str) -> bool:
    """Return True when a normalized word exists in the clean Sarartha Sangrahaya dictionary."""
    return normalize_text(word) in dictionary_set


def get_word_frequency(word: str) -> int:
    """Return the corpus frequency for a dictionary word, or zero for OOV words."""
    return int(word_frequency.get(normalize_text(word), 0))


def get_normalized_frequency(word: str) -> float:
    """Log-normalize corpus frequency to the range 0-1."""
    if max_frequency <= 0:
        return 0.0
    return math.log1p(get_word_frequency(word)) / math.log1p(max_frequency)


def validate_words(words: Sequence[str]) -> List[Dict[str, Any]]:
    """Validate segmented words against the dictionary and attach frequency metadata."""
    validation_rows: List[Dict[str, Any]] = []
    for position, word in enumerate(words, start=1):
        normalized_word = normalize_text(word)
        is_valid = exists_in_dictionary(normalized_word)
        validation_rows.append({
            "position": position,
            "word": normalized_word,
            "exists": is_valid,
            "status": "Valid" if is_valid else "OOV",
            "frequency": get_word_frequency(normalized_word),
            "normalized_frequency": round(get_normalized_frequency(normalized_word), 6),
        })
    return validation_rows

def get_unigram_score(word: str) -> float:
    """Return normalized unigram plausibility from the context corpus."""
    if max_context_unigram_frequency <= 0:
        return 0.0
    count = context_unigram_frequency.get(normalize_text(word), 0)
    return math.log1p(count) / math.log1p(max_context_unigram_frequency)


def get_bigram_score(word1: str, word2: str) -> float:
    """Return normalized bigram plausibility from the context corpus."""
    if max_context_bigram_frequency <= 0:
        return 0.0
    key = f"{normalize_text(word1)} {normalize_text(word2)}"
    count = context_bigram_frequency.get(key, 0)
    return math.log1p(count) / math.log1p(max_context_bigram_frequency)


def score_context(words: Sequence[str]) -> float:
    """Score context using unigram strength, bigram strength, and bigram coverage."""
    words = [normalize_text(word) for word in words]
    if not words:
        return 0.0

    unigram_score = safe_mean(get_unigram_score(word) for word in words)
    if len(words) == 1:
        return unigram_score

    bigram_pairs = list(zip(words, words[1:]))
    bigram_score = safe_mean(get_bigram_score(left, right) for left, right in bigram_pairs)
    bigram_coverage = safe_mean(
        1.0 if context_bigram_frequency.get(f"{left} {right}", 0) > 0 else 0.0
        for left, right in bigram_pairs
    )
    return (
        (0.25 * unigram_score)
        + (0.45 * bigram_score)
        + (0.30 * bigram_coverage)
    )

VISUAL_CONFUSION_COSTS: Dict[Tuple[str, str], float] = {}
MODIFIER_CONFUSION_COSTS: Dict[Tuple[str, str], float] = {}


def add_visual_confusion(left: str, right: str, cost: float = 0.5) -> None:
    """Register a symmetric lower-cost substitution for visually similar Sinhala graphemes."""
    left = normalize_text(left)
    right = normalize_text(right)
    VISUAL_CONFUSION_COSTS[(left, right)] = float(cost)
    VISUAL_CONFUSION_COSTS[(right, left)] = float(cost)


def add_modifier_confusion(left: str, right: str, cost: float) -> None:
    """Register a symmetric modifier confusion applied to a shared grapheme base."""
    left = normalize_text(left)
    right = normalize_text(right)
    MODIFIER_CONFUSION_COSTS[(left, right)] = float(cost)
    MODIFIER_CONFUSION_COSTS[(right, left)] = float(cost)


with CONFUSION_MATRIX_PATH.open("r", encoding="utf-8") as f:
    confusion_matrix_config: Dict[str, Any] = json.load(f)

for confusion in confusion_matrix_config["pairs"]:
    add_visual_confusion(
        confusion["left"],
        confusion["right"],
        confusion["cost"],
    )

for confusion in confusion_matrix_config.get("modifier_pairs", []):
    add_modifier_confusion(
        confusion["left"],
        confusion["right"],
        confusion["cost"],
    )


def split_grapheme_base_and_modifiers(grapheme: str) -> Tuple[str, str]:
    """Separate base letters from combining marks in one NFC grapheme cluster."""
    decomposed = unicodedata.normalize("NFD", normalize_text(grapheme))
    base = "".join(char for char in decomposed if not unicodedata.category(char).startswith("M"))
    modifiers = "".join(char for char in decomposed if unicodedata.category(char).startswith("M"))
    return base, modifiers


def substitution_cost(source_grapheme: str, target_grapheme: str) -> float:
    """Return weighted substitution cost using the Sinhala visual similarity table."""
    source_grapheme = normalize_text(source_grapheme)
    target_grapheme = normalize_text(target_grapheme)
    if source_grapheme == target_grapheme:
        return 0.0
    direct_cost = VISUAL_CONFUSION_COSTS.get((source_grapheme, target_grapheme))
    if direct_cost is not None:
        return direct_cost

    source_base, source_modifiers = split_grapheme_base_and_modifiers(source_grapheme)
    target_base, target_modifiers = split_grapheme_base_and_modifiers(target_grapheme)
    if source_base == target_base:
        modifier_cost = MODIFIER_CONFUSION_COSTS.get((source_modifiers, target_modifiers))
        if modifier_cost is not None:
            return modifier_cost
    return DEFAULT_SUBSTITUTION_COST


@lru_cache(maxsize=200_000)
def weighted_edit_distance(noisy_word: str, dictionary_word: str) -> float:
    """Compute grapheme-level weighted Levenshtein distance."""
    source = tokenize_graphemes(noisy_word)
    target = tokenize_graphemes(dictionary_word)
    rows = len(source) + 1
    cols = len(target) + 1
    dp = [[0.0] * cols for _ in range(rows)]

    for i in range(1, rows):
        dp[i][0] = dp[i - 1][0] + DELETION_COST
    for j in range(1, cols):
        dp[0][j] = dp[0][j - 1] + INSERTION_COST

    for i in range(1, rows):
        for j in range(1, cols):
            delete = dp[i - 1][j] + DELETION_COST
            insert = dp[i][j - 1] + INSERTION_COST
            replace = dp[i - 1][j - 1] + substitution_cost(source[i - 1], target[j - 1])
            dp[i][j] = min(delete, insert, replace)
    return float(dp[-1][-1])


def grapheme_length(word: str) -> int:
    """Return grapheme-cluster length for candidate pruning."""
    return len(tokenize_graphemes(word))


@lru_cache(maxsize=1)
def context_bigrams_by_merged_length() -> Dict[int, List[Tuple[str, str, int]]]:
    """Index valid corpus bigrams by their whitespace-free grapheme length."""
    indexed: Dict[int, List[Tuple[str, str, int]]] = defaultdict(list)
    for bigram, frequency in context_bigram_frequency.items():
        parts = bigram.split()
        if len(parts) != 2 or not all(exists_in_dictionary(part) for part in parts):
            continue
        left, right = parts
        indexed[grapheme_length(left + right)].append((left, right, int(frequency)))
    return dict(indexed)


def build_length_index(words: Iterable[str]) -> Dict[int, List[str]]:
    """Index dictionary words by grapheme length to avoid scoring impossible candidates."""
    length_index: Dict[int, List[str]] = defaultdict(list)
    for word in words:
        length_index[grapheme_length(word)].append(word)
    return dict(length_index)


dictionary_by_length = build_length_index(dictionary_words)


def candidate_lengths_for_word(word: str, max_distance: float) -> range:
    length = grapheme_length(word)
    radius = max(1, math.ceil(max_distance))
    return range(max(1, length - radius), length + radius + 1)


def correction_similarity(distance: float, max_distance: float = MAX_EDIT_DISTANCE) -> float:
    """Normalize weighted edit distance so closer corrections receive higher scores."""
    if max_distance <= 0:
        return 1.0 if distance == 0 else 0.0
    return max(0.0, 1.0 - min(distance / max_distance, 1.0))


def generate_corrections(
    word: str,
    top_n: int = CORRECTION_TOP_N,
    max_distance: float = MAX_EDIT_DISTANCE,
) -> List[Dict[str, Any]]:
    """Return top correction candidates using weighted edit distance and frequency ranking."""
    word = normalize_text(word)

    if exists_in_dictionary(word):
        return [{
            "candidate": word,
            "weighted_edit_distance": 0.0,
            "frequency": get_word_frequency(word),
            "normalized_frequency": get_normalized_frequency(word),
            "correction_score": 1.0,
            "exact_match": True,
        }]

    source_length = grapheme_length(word)
    candidates: List[Dict[str, Any]] = []
    for candidate_length in candidate_lengths_for_word(word, max_distance):
        for candidate in dictionary_by_length.get(candidate_length, []):
            distance = weighted_edit_distance(word, candidate)
            score = correction_similarity(distance, max_distance=max_distance)
            if distance < max_distance and score > MIN_CORRECTION_SCORE:
                candidates.append({
                    "candidate": candidate,
                    "weighted_edit_distance": round(distance, 4),
                    "frequency": get_word_frequency(candidate),
                    "normalized_frequency": get_normalized_frequency(candidate),
                    "length_difference": abs(source_length - grapheme_length(candidate)),
                    "correction_score": score,
                    "exact_match": False,
                })

    candidates = sorted(
        candidates,
        key=lambda item: (
            item["weighted_edit_distance"],
            -item["frequency"],
            item["length_difference"],
            item["candidate"],
        ),
    )
    return candidates[:top_n]

def split_part_options(part: str, allow_unknown_preserved: bool = False) -> List[Dict[str, Any]]:
    """Return valid, confidently corrected, or optionally preserved options for one split part."""
    part = normalize_text(part)
    if exists_in_dictionary(part):
        return [{
            "word": part,
            "distance": 0.0,
            "correction_score": 1.0,
            "is_correction": False,
            "status": "Valid",
            "exact_dictionary_match": True,
        }]

    corrections = generate_corrections(part, top_n=1, max_distance=MAX_EDIT_DISTANCE)
    options: List[Dict[str, Any]] = []
    if corrections:
        best = corrections[0]
        if best["correction_score"] > MIN_CORRECTION_SCORE:
            options.append({
                "word": best["candidate"],
                "distance": float(best["weighted_edit_distance"]),
                "correction_score": float(best["correction_score"]),
                "is_correction": best["candidate"] != part,
                "status": "Corrected",
                "exact_dictionary_match": False,
            })

    if allow_unknown_preserved and not options:
        options.append({
            "word": part,
            "distance": MAX_EDIT_DISTANCE,
            "correction_score": 0.0,
            "is_correction": False,
            "status": "Unknown-Preserved",
            "exact_dictionary_match": False,
        })

    return options


def split_oov_compound(word: str) -> List[Dict[str, Any]]:
    """Generate strong two-word split options for an OOV token such as වතුරබොන්න."""
    word = normalize_text(word)
    if exists_in_dictionary(word):
        return []

    graphemes = tokenize_graphemes(word)
    split_options: List[Dict[str, Any]] = []

    for split_at in range(1, len(graphemes)):
        left_raw = "".join(graphemes[:split_at])
        right_raw = "".join(graphemes[split_at:])
        left_exact = exists_in_dictionary(left_raw)
        right_exact = exists_in_dictionary(right_raw)
        left_options = split_part_options(left_raw, allow_unknown_preserved=right_exact)
        right_options = split_part_options(right_raw, allow_unknown_preserved=left_exact)

        for left in left_options:
            for right in right_options:
                has_exact_anchor = bool(left["exact_dictionary_match"] or right["exact_dictionary_match"])
                has_known_or_corrected = bool(left["status"] != "Unknown-Preserved" or right["status"] != "Unknown-Preserved")
                if not (has_exact_anchor and has_known_or_corrected):
                    continue

                output_words = [left["word"], right["word"]]
                split_options.append({
                    "source_word": word,
                    "word": " ".join(output_words),
                    "words": output_words,
                    "is_correction": left["is_correction"] or right["is_correction"] or output_words != [left_raw, right_raw],
                    "is_split": True,
                    "distance": float(left["distance"] + right["distance"]),
                    "correction_score": (float(left["correction_score"]) + float(right["correction_score"])) / 2,
                    "split_parts": [left_raw, right_raw],
                    "statuses": [left["status"], right["status"]],
                })

    return sorted(
        split_options,
        key=lambda item: (
            -item["correction_score"],
            -sum(get_word_frequency(part) for part in item["words"]),
            item["word"],
        ),
    )


def repaired_word_status(word: str) -> str:
    """Classify a word produced by span repair without mutating the dictionary."""
    return "Valid" if exists_in_dictionary(word) else "Unknown-Preserved"


def span_repair_score(words: Sequence[str], segmentation_confidence: float) -> float:
    """Score repaired OOV spans while allowing preserved unknown words."""
    if not words:
        return 0.0
    status_scores = [
        1.0 if exists_in_dictionary(word) else SPAN_REPAIR_UNKNOWN_PRESERVE_SCORE
        for word in words
    ]
    return safe_mean(status_scores) * float(segmentation_confidence)


def find_adjacent_oov_runs(words: Sequence[str]) -> List[Tuple[int, int]]:
    """Return [start, end) ranges for consecutive OOV tokens."""
    runs: List[Tuple[int, int]] = []
    start: Optional[int] = None

    for index, word in enumerate(words):
        if not exists_in_dictionary(word):
            if start is None:
                start = index
        elif start is not None:
            if index - start >= 2:
                runs.append((start, index))
            start = None

    if start is not None and len(words) - start >= 2:
        runs.append((start, len(words)))
    return runs


def repair_adjacent_oov_spans(words: Sequence[str]) -> List[Dict[str, Any]]:
    """Merge adjacent OOV runs and re-decode them to repair boundary errors."""
    repairs: List[Dict[str, Any]] = []

    for start, end in find_adjacent_oov_runs(words):
        source_words = [normalize_text(word) for word in words[start:end]]
        if len(source_words) > SPAN_REPAIR_MAX_OOV_TOKENS:
            continue

        merged_text = "".join(source_words)
        try:
            repaired_hypotheses = predict_bies(merged_text, k=SPAN_REPAIR_BEAM_WIDTH)
        except Exception:
            repaired_hypotheses = []

        for repair_rank, hypothesis in enumerate(repaired_hypotheses, start=1):
            repaired_words = [normalize_text(word) for word in hypothesis["words"]]
            if repaired_words == source_words or len(repaired_words) < 2:
                continue

            statuses = [repaired_word_status(word) for word in repaired_words]
            repairs.append({
                "source_word": " ".join(source_words),
                "source_words": source_words,
                "source_start": start,
                "source_end": end,
                "word": " ".join(repaired_words),
                "words": repaired_words,
                "is_correction": False,
                "is_split": False,
                "is_span_repair": True,
                "distance": 0.0,
                "correction_score": span_repair_score(repaired_words, hypothesis["segmentation_confidence"]),
                "statuses": statuses,
                "repair_rank": repair_rank,
                "repair_segmentation_confidence": hypothesis["segmentation_confidence"],
            })

    return sorted(
        repairs,
        key=lambda item: (
            item["source_start"],
            -item["correction_score"],
            item["repair_rank"],
        ),
    )


def repair_contextual_bigrams(words: Sequence[str]) -> List[Dict[str, Any]]:
    """Jointly correct adjacent tokens using observed corpus bigrams."""
    repairs: List[Dict[str, Any]] = []
    indexed_bigrams = context_bigrams_by_merged_length()
    length_radius = math.ceil(CONTEXT_REPAIR_MAX_EDIT_DISTANCE)

    for start in range(len(words) - 1):
        source_words = [normalize_text(words[start]), normalize_text(words[start + 1])]
        if all(exists_in_dictionary(word) for word in source_words):
            continue
        unresolved_source_words = [
            word
            for word in source_words
            if not exists_in_dictionary(word)
            and not generate_corrections(
                word,
                top_n=1,
                max_distance=MAX_EDIT_DISTANCE,
            )
        ]
        if not unresolved_source_words:
            continue

        merged_source = "".join(source_words)
        source_length = grapheme_length(merged_source)
        local_repairs: List[Dict[str, Any]] = []

        for target_length in range(max(1, source_length - length_radius), source_length + length_radius + 1):
            for left, right, frequency in indexed_bigrams.get(target_length, []):
                target_words = [left, right]
                if target_words == source_words:
                    continue

                distance = weighted_edit_distance(merged_source, left + right)
                if distance > CONTEXT_REPAIR_MAX_EDIT_DISTANCE:
                    continue

                similarity = correction_similarity(
                    distance,
                    max_distance=CONTEXT_REPAIR_MAX_EDIT_DISTANCE,
                )
                bigram_score = get_bigram_score(left, right)
                left_boundary_observed = (
                    start > 0
                    and context_bigram_frequency.get(f"{normalize_text(words[start - 1])} {left}", 0) > 0
                )
                right_boundary_observed = (
                    start + 2 < len(words)
                    and context_bigram_frequency.get(f"{right} {normalize_text(words[start + 2])}", 0) > 0
                )
                has_external_neighbor = start > 0 or start + 2 < len(words)
                if not has_external_neighbor:
                    continue
                if not (left_boundary_observed or right_boundary_observed):
                    continue
                local_repairs.append({
                    "source_word": " ".join(source_words),
                    "source_words": source_words,
                    "source_start": start,
                    "source_end": start + 2,
                    "word": f"{left} {right}",
                    "words": target_words,
                    "is_correction": True,
                    "is_split": False,
                    "is_span_repair": False,
                    "is_context_repair": True,
                    "distance": round(float(distance), 4),
                    "correction_score": (0.50 * similarity) + (0.50 * bigram_score),
                    "statuses": ["Context-Corrected", "Context-Corrected"],
                    "context_bigram_frequency": frequency,
                    "left_boundary_observed": left_boundary_observed,
                    "right_boundary_observed": right_boundary_observed,
                })

        local_repairs = sorted(
            local_repairs,
            key=lambda item: (
                -int(item["left_boundary_observed"]),
                -int(item["right_boundary_observed"]),
                item["distance"],
                -item["context_bigram_frequency"],
                item["word"],
            ),
        )[:CONTEXT_REPAIR_TOP_N]
        repairs.extend(local_repairs)

    return repairs


def index_span_repairs(span_repairs: Sequence[Dict[str, Any]]) -> Dict[int, List[Dict[str, Any]]]:
    """Group multi-token repair options by their source start index."""
    indexed: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for repair in span_repairs:
        indexed[int(repair["source_start"])].append(repair)
    return indexed


def build_word_options(
    word: str,
    correction_lookup: Dict[str, List[Dict[str, Any]]],
    include_oov_fallback: bool = True,
) -> List[Dict[str, Any]]:
    """Build replacement options for one segmented word."""
    word = normalize_text(word)
    if exists_in_dictionary(word):
        return [{
            "source_word": word,
            "word": word,
            "words": [word],
            "is_correction": False,
            "is_split": False,
            "distance": 0.0,
            "correction_score": 1.0,
            "statuses": ["Valid"],
        }]

    options: List[Dict[str, Any]] = split_oov_compound(word)[:CORRECTION_TOP_N]
    for item in correction_lookup.get(word, []):
        candidate_word = normalize_text(item["candidate"])
        options.append({
            "source_word": word,
            "word": candidate_word,
            "words": [candidate_word],
            "is_correction": candidate_word != word,
            "is_split": False,
            "distance": float(item["weighted_edit_distance"]),
            "correction_score": float(item.get("correction_score", 0.0)),
            "statuses": ["Corrected"],
        })

    if include_oov_fallback:
        options.append({
            "source_word": word,
            "word": word,
            "words": [word],
            "is_correction": False,
            "is_split": False,
            "distance": MAX_EDIT_DISTANCE,
            "correction_score": 0.0,
            "statuses": ["Unknown-Preserved"],
        })

    # Deduplicate options, keeping the strongest correction score for each output word sequence.
    deduped: Dict[Tuple[str, ...], Dict[str, Any]] = {}
    for option in options:
        key = tuple(option["words"])
        current = deduped.get(key)
        if current is None or option["correction_score"] > current["correction_score"]:
            deduped[key] = option

    return sorted(
        deduped.values(),
        key=lambda item: (
            -item["correction_score"],
            -sum(get_word_frequency(part) for part in item["words"]),
            item["word"],
        ),
    )


def generate_sentence_candidates(
    words: Sequence[str],
    correction_lookup: Dict[str, List[Dict[str, Any]]],
    span_repairs: Optional[Sequence[Dict[str, Any]]] = None,
    context_repairs: Optional[Sequence[Dict[str, Any]]] = None,
    beam_width: int = CANDIDATE_BEAM_WIDTH,
) -> List[Dict[str, Any]]:
    """Generate sentence hypotheses from token-level and adjacent-span repair options."""
    span_repairs_by_start = index_span_repairs(span_repairs or [])
    context_repairs_by_start = index_span_repairs(context_repairs or [])
    beam: List[Dict[str, Any]] = [{"words": [], "word_options": [], "pre_score": 0.0, "position": 0}]
    completed: List[Dict[str, Any]] = []

    while beam:
        expanded: List[Dict[str, Any]] = []

        for partial in beam:
            position = int(partial["position"])
            if position >= len(words):
                completed.append(partial)
                continue

            options = []
            options.extend(context_repairs_by_start.get(position, []))
            options.extend(span_repairs_by_start.get(position, []))
            options.extend(build_word_options(words[position], correction_lookup))

            for option in options:
                option_words = option["words"]
                candidate_words = partial["words"] + option_words
                candidate_options = partial["word_options"] + [option]
                option_dictionary_score = sum(1.0 if exists_in_dictionary(part) else 0.0 for part in option_words) / len(option_words)
                option_frequency_score = sum(get_normalized_frequency(part) for part in option_words) / len(option_words)
                span_repair_bonus = (
                    SPAN_REPAIR_BONUS
                    if option.get("is_span_repair") and option_dictionary_score == 1.0
                    else 0.0
                )
                source_end = int(option.get("source_end", position + 1))
                context_transitions: List[Tuple[str, str]] = list(zip(option_words, option_words[1:]))
                if partial["words"]:
                    context_transitions.insert(0, (partial["words"][-1], option_words[0]))
                if source_end < len(words):
                    context_transitions.append((option_words[-1], normalize_text(words[source_end])))
                observed_transition_count = sum(
                    1
                    for left, right in context_transitions
                    if context_bigram_frequency.get(f"{left} {right}", 0) > 0
                )
                context_transition_strength = sum(
                    get_bigram_score(left, right)
                    for left, right in context_transitions
                )
                local_score = (
                    option["correction_score"]
                    + option_frequency_score
                    + option_dictionary_score
                    - (SPLIT_OPTION_PENALTY if option.get("is_split") else 0.0)
                    + span_repair_bonus
                    + (OBSERVED_CONTEXT_TRANSITION_BONUS * observed_transition_count)
                    + (CONTEXT_TRANSITION_STRENGTH_WEIGHT * context_transition_strength)
                )
                expanded.append({
                    "words": candidate_words,
                    "word_options": candidate_options,
                    "pre_score": partial["pre_score"] + local_score,
                    "position": source_end,
                })

        beam = sorted(expanded, key=lambda item: item["pre_score"], reverse=True)[:beam_width]

    for candidate in completed:
        candidate["sentence"] = " ".join(candidate["words"])
    return sorted(completed, key=lambda item: item["pre_score"], reverse=True)[:beam_width]

def safe_mean(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def option_final_status(option: Optional[Dict[str, Any]]) -> str:
    """Summarize how a source OOV token was handled in a selected candidate."""
    if option is None:
        return "Not-Selected"
    statuses = option.get("statuses", [])
    if option.get("is_context_repair"):
        return "Context-Repair"
    if option.get("is_span_repair"):
        if "Unknown-Preserved" in statuses:
            return "Span-Repair-With-Unknown-Preserved"
        return "Span-Repair"
    if option.get("is_split"):
        if "Unknown-Preserved" in statuses:
            return "Split-With-Unknown-Preserved"
        if "Corrected" in statuses:
            return "Split-Corrected"
        return "Split"
    if option.get("is_correction"):
        return "Corrected"
    if "Unknown-Preserved" in statuses:
        return "Unknown-Preserved"
    return "Valid"


def has_safe_unknown_repair(candidate: Dict[str, Any]) -> bool:
    """Return True when a split/span repair preserves unknown text instead of forcing a dictionary word."""
    safe_statuses = {
        "Split-With-Unknown-Preserved",
        "Span-Repair-With-Unknown-Preserved",
    }
    return any(
        option_final_status(option) in safe_statuses
        for option in candidate.get("word_options", [])
    )


def suspicious_short_fragment_corrections(candidate: Dict[str, Any]) -> int:
    """Count risky corrections from tiny source fragments to frequent dictionary words."""
    count = 0
    for option in candidate.get("word_options", []):
        if not option.get("is_correction") or option.get("is_span_repair") or option.get("is_split"):
            continue
        source_word = normalize_text(option.get("source_word", ""))
        output_words = option.get("words", [])
        if (
            grapheme_length(source_word) <= SHORT_FRAGMENT_MAX_GRAPHEMES
            and output_words
            and get_word_frequency(output_words[0]) >= HIGH_FREQUENCY_CORRECTION_THRESHOLD
        ):
            count += 1
    return count


def passes_candidate_confidence_filter(candidate: Dict[str, Any]) -> bool:
    """Filter very low-confidence candidate paths unless repaired safely."""
    if float(candidate.get("segmentation_confidence", 0.0)) >= MIN_CANDIDATE_SEGMENTATION_CONFIDENCE:
        return True
    return bool(has_safe_unknown_repair(candidate))


def score_candidate(
    candidate: Dict[str, Any],
    alpha: float = ALPHA,
    beta: float = BETA,
    gamma: float = GAMMA,
    delta: float = DELTA,
    epsilon: float = EPSILON,
) -> Dict[str, Any]:
    """Compute hybrid score and return transparent component scores."""
    words = candidate["words"]
    weights_total = alpha + beta + gamma + delta + epsilon
    if weights_total <= 0:
        raise ValueError("At least one hybrid scoring weight must be positive.")

    segmentation_confidence = float(candidate["segmentation_confidence"])
    dictionary_score = safe_mean(1.0 if exists_in_dictionary(word) else 0.0 for word in words)
    frequency_score = safe_mean(get_normalized_frequency(word) for word in words)
    context_score = score_context(words)
    error_correction_score = safe_mean(
        float(option.get("correction_score", 0.0))
        for option in candidate["word_options"]
    )

    unresolved_oov_rate = safe_mean(0.0 if exists_in_dictionary(word) else 1.0 for word in words)
    all_words_valid = unresolved_oov_rate == 0.0
    has_span_repair = any(option.get("is_span_repair") for option in candidate["word_options"])
    safe_unknown_repair = has_safe_unknown_repair(candidate)
    local_correction_count = sum(
        1
        for option in candidate["word_options"]
        if option.get("is_correction") and not option.get("is_span_repair")
    )
    short_fragment_correction_count = suspicious_short_fragment_corrections(candidate)

    final_score = (
        alpha * segmentation_confidence
        + beta * dictionary_score
        + gamma * frequency_score
        + delta * error_correction_score
        + epsilon * context_score
    ) / weights_total
    final_score = final_score - (UNRESOLVED_OOV_PENALTY * unresolved_oov_rate)
    if has_span_repair and not safe_unknown_repair:
        final_score += SPAN_REPAIR_BONUS
    if safe_unknown_repair:
        final_score += SAFE_UNKNOWN_REPAIR_BONUS
    if local_correction_count and unresolved_oov_rate > 0:
        final_score -= LOCAL_CORRECTION_WITH_OOV_PENALTY * local_correction_count
    if short_fragment_correction_count:
        final_score -= SHORT_FRAGMENT_CORRECTION_PENALTY * short_fragment_correction_count
    if all_words_valid:
        final_score += ALL_VALID_BONUS
    final_score = max(0.0, min(1.0, final_score))

    scored = dict(candidate)
    scored.update({
        "segmentation_confidence": segmentation_confidence,
        "dictionary_score": dictionary_score,
        "word_frequency_score": frequency_score,
        "context_score": context_score,
        "error_correction_score": error_correction_score,
        "final_score": final_score,
        "unresolved_oov_rate": unresolved_oov_rate,
        "all_words_valid": all_words_valid,
        "has_span_repair": has_span_repair,
        "safe_unknown_repair": safe_unknown_repair,
        "short_fragment_correction_count": short_fragment_correction_count,
        "valid_word_count": sum(1 for word in words if exists_in_dictionary(word)),
        "oov_word_count": sum(1 for word in words if not exists_in_dictionary(word)),
        "corrections_applied": [
            {
                "from": option["source_word"],
                "to": option["word"],
                "distance": option["distance"],
                "operation": (
                    "context_repair"
                    if option.get("is_context_repair")
                    else (
                        "span_repair"
                        if option.get("is_span_repair")
                        else ("split" if option.get("is_split") else "correction")
                    )
                ),
                "status": option_final_status(option),
            }
            for option in candidate["word_options"]
            if option["is_correction"] or option.get("is_split") or option.get("is_span_repair")
        ],
    })
    return scored

def build_correction_lookup(words: Sequence[str]) -> Dict[str, List[Dict[str, Any]]]:
    """Generate correction candidates for unique OOV words only."""
    lookup: Dict[str, List[Dict[str, Any]]] = {}
    for word in sorted({normalize_text(word) for word in words}):
        if not exists_in_dictionary(word):
            lookup[word] = generate_corrections(
                word,
                top_n=CORRECTION_TOP_N,
                max_distance=MAX_EDIT_DISTANCE,
            )
    return lookup


def rank_candidates(segmentation_hypotheses: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Expand segmentation hypotheses with corrections, score them, and rank unique outputs."""
    scored_by_sentence: Dict[str, Dict[str, Any]] = {}

    for segmentation in segmentation_hypotheses:
        correction_lookup = build_correction_lookup(segmentation["words"])
        span_repairs = repair_adjacent_oov_spans(segmentation["words"])
        context_repairs = repair_contextual_bigrams(segmentation["words"])
        generated = generate_sentence_candidates(
            segmentation["words"],
            correction_lookup,
            span_repairs=span_repairs,
            context_repairs=context_repairs,
            beam_width=CANDIDATE_BEAM_WIDTH,
        )

        for sentence_candidate in generated:
            merged = dict(sentence_candidate)
            merged.update({
                "source_segmented_text": segmentation["segmented_text"],
                "source_tags": segmentation["tags"],
                "source_tag_probabilities": segmentation["tag_probabilities"],
                "segmentation_rank": segmentation["segmentation_rank"],
                "segmentation_confidence": segmentation["segmentation_confidence"],
            })
            scored = score_candidate(merged)
            if not passes_candidate_confidence_filter(scored):
                continue
            existing = scored_by_sentence.get(scored["sentence"])
            if existing is None or scored["final_score"] > existing["final_score"]:
                scored_by_sentence[scored["sentence"]] = scored

    ranked = sorted(
        scored_by_sentence.values(),
        key=lambda item: (
            item["final_score"],
            item["segmentation_confidence"],
            item["dictionary_score"],
            item["word_frequency_score"],
            item.get("context_score", 0.0),
        ),
        reverse=True,
    )

    for rank, item in enumerate(ranked, start=1):
        item["rank"] = rank
    return ranked


def build_unknown_word_log_rows(
    initial_oov_words: Sequence[str],
    correction_lookup: Dict[str, List[Dict[str, Any]]],
    split_lookup: Dict[str, List[Dict[str, Any]]],
    span_repair_lookup: Dict[str, List[Dict[str, Any]]],
    rank1_result: Optional[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Build review rows for repeated OOVs so the dictionary can be improved later."""
    rank1_options = rank1_result.get("word_options", []) if rank1_result else []
    rows: List[Dict[str, Any]] = []

    for word in sorted(set(initial_oov_words)):
        selected_option = next(
            (option for option in rank1_options if option.get("source_word") == word),
            None,
        )
        split_options = split_lookup.get(word, [])
        span_repair_options = span_repair_lookup.get(word, [])
        correction_options = correction_lookup.get(word, [])
        rows.append({
            "word": word,
            "count": int(initial_oov_words.count(word)),
            "initial_segmentation": rank1_result.get("source_segmented_text", "") if rank1_result else "",
            "suggested_span_repair": span_repair_options[0]["word"] if span_repair_options else "",
            "suggested_split": split_options[0]["word"] if split_options else "",
            "suggested_correction": correction_options[0]["candidate"] if correction_options else "",
            "final_status": option_final_status(selected_option),
        })
    return rows

def run_pipeline(input_text: str) -> Dict[str, Any]:
    """Run the complete Module 02 inference pipeline for one Scriptio Continua sequence."""
    raw_input = clean_scriptio_input(input_text)
    segmentation_hypotheses = predict_bies(raw_input, k=SEGMENTATION_BEAM_WIDTH)
    if not segmentation_hypotheses:
        raise RuntimeError("BiLSTM did not return any valid BIES segmentation.")

    initial_segmentation = segmentation_hypotheses[0]
    validation = validate_words(initial_segmentation["words"])
    initial_oov_words = [row["word"] for row in validation if not row["exists"]]
    correction_lookup = build_correction_lookup(initial_segmentation["words"])
    split_lookup: Dict[str, List[Dict[str, Any]]] = {}
    for word in initial_oov_words:
        split_options = split_oov_compound(word)
        if split_options:
            split_lookup[word] = split_options
    span_repairs = repair_adjacent_oov_spans(initial_segmentation["words"])
    span_repair_lookup: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for repair in span_repairs:
        for source_word in repair.get("source_words", []):
            span_repair_lookup[source_word].append(repair)

    ranked_candidates = rank_candidates(segmentation_hypotheses)
    top_results = ranked_candidates[:TOP_K_RESULTS]
    unknown_word_log_rows = build_unknown_word_log_rows(
        initial_oov_words=initial_oov_words,
        correction_lookup=correction_lookup,
        split_lookup=split_lookup,
        span_repair_lookup=span_repair_lookup,
        rank1_result=top_results[0] if top_results else None,
    )

    return {
        "input": raw_input,
        "initial_segmentation": initial_segmentation,
        "dictionary_validation": validation,
        "candidate_corrections": correction_lookup,
        "candidate_splits": split_lookup,
        "candidate_span_repairs": dict(span_repair_lookup),
        "initial_oov_words": initial_oov_words,
        "unknown_word_log_rows": unknown_word_log_rows,
        "all_ranked_candidates": ranked_candidates,
        "top_results": top_results,
    }


def get_top3_results(input_text: str) -> List[Dict[str, Any]]:
    """Return the top-3 ranked segmented outputs for the given continuous Sinhala input."""
    return run_pipeline(input_text)["top_results"]
