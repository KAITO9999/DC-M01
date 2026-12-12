"""Deterministic byte-fallback BPE and unigram tokenizers for DC-M01.

The first 260 IDs are identical to ByteTokenizer. Learned pieces are appended,
so every Unicode string remains representable even when it was absent in training.
"""
from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable
from itertools import pairwise

from src.ai.native.model import (
    EOS_ID,
    PAD_ID,
    SEP_ID,
    SPECIAL_COUNT,
    UNK_ID,
    ByteTokenizer,
)

_BASE = ByteTokenizer().id_to_char
_RESERVED = {"<pad>", "<eos>", "<sep>", "<unk>"}
_NATIVE_CORE = None


def _native_core():
    global _NATIVE_CORE
    if _NATIVE_CORE is None:
        try:
            from src.rust_core import RustControlCore
            _NATIVE_CORE = RustControlCore()
        except (ImportError, OSError):
            return None
    return _NATIVE_CORE


def _texts(values: Iterable[str]) -> list[bytes]:
    result = []
    for value in values:
        if not isinstance(value, str):
            raise TypeError("training texts must contain only strings")
        if value:
            result.append(value.encode("utf-8"))
    if not result:
        raise ValueError("at least one non-empty training text is required")
    return result


def _validate_vocab_size(vocab_size: int) -> None:
    if isinstance(vocab_size, bool) or not isinstance(vocab_size, int) or not 261 <= vocab_size <= 65536:
        raise ValueError("vocab_size must be an integer in [261, 65536]")


def _byte_id(piece: bytes) -> int | None:
    return SPECIAL_COUNT + piece[0] if len(piece) == 1 else None


class ByteBPETokenizer:
    """Byte-level BPE with merge-rank encoding and lossless UTF-8 byte fallback."""

    algorithm = "byte_bpe"
    version = 1
    byte_fallback = True

    def __init__(self, merges: list[tuple[bytes, bytes]], manual_tokens: Iterable[str] = ()):
        self.merges = list(merges)
        self.id_to_char = list(_BASE)
        self.pieces: list[bytes] = []
        known = {bytes([value]) for value in range(256)}
        for left, right in self.merges:
            if not isinstance(left, bytes) or not isinstance(right, bytes) or not left or not right:
                raise ValueError("BPE merges must contain non-empty byte pieces")
            if left not in known or right not in known:
                raise ValueError("BPE merge references a piece that has not been defined")
            merged = left + right
            if merged in known or len(merged) > 256:
                raise ValueError("BPE merge creates a duplicate or oversized piece")
            self.pieces.append(merged)
            known.add(merged)
            self.id_to_char.append(f"<bpe:{left.hex()}:{right.hex()}>")
        self.manual_pieces: list[bytes] = []
        self.manual_tokens_used: list[str] = []
        seen_manual: set[bytes] = set()
        for token in manual_tokens:
            if not isinstance(token, str) or len(token) < 2 or any(ord(char) < 32 or ord(char) == 127 for char in token):
                raise ValueError("manual BPE tokens must be non-empty printable strings")
            piece = token.encode("utf-8")
            if piece in seen_manual:
                continue
            seen_manual.add(piece)
            if piece in known:
                self.manual_tokens_used.append(token)
                continue
            self.manual_pieces.append(piece)
            self.manual_tokens_used.append(token)
            self.id_to_char.append(f"<bpe-manual:{piece.hex()}>")
        self.manual_match_pieces = sorted(self.manual_pieces, key=lambda piece: (-len(piece), piece))
        self.vocab_size = len(self.id_to_char)
        self.char_to_id = {token: index for index, token in enumerate(self.id_to_char)}
        self.piece_to_id = {piece: SPECIAL_COUNT + 256 + index for index, piece in enumerate(self.pieces)}
        self.manual_token_to_id = {
            piece: SPECIAL_COUNT + 256 + len(self.pieces) + index
            for index, piece in enumerate(self.manual_pieces)
        }
        self.merge_ranks = {pair: rank for rank, pair in enumerate(self.merges)}
        piece_ids = {bytes([value]): value for value in range(256)}
        self.native_merge_pairs: list[tuple[int, int]] = []
        for rank, (left, right) in enumerate(self.merges):
            if left not in piece_ids or right not in piece_ids:
                raise ValueError("BPE merge order references an undefined piece")
            self.native_merge_pairs.append((piece_ids[left], piece_ids[right]))
            piece_ids[left + right] = 256 + rank

    @classmethod
    def train(
        cls, texts: Iterable[str], *, vocab_size: int = 1024,
        min_frequency: int = 2, max_piece_bytes: int = 256,
        manual_tokens: Iterable[str] = (),
    ) -> ByteBPETokenizer:
        raw_rows = _texts(texts)
        sequences = [[bytes([value]) for value in row] for row in raw_rows]
        _validate_vocab_size(vocab_size)
        if isinstance(min_frequency, bool) or not isinstance(min_frequency, int) or min_frequency < 2:
            raise ValueError("min_frequency must be an integer >= 2")
        if isinstance(max_piece_bytes, bool) or not isinstance(max_piece_bytes, int) or not 2 <= max_piece_bytes <= 256:
            raise ValueError("max_piece_bytes must be in [2, 256]")
        active_manual = []
        seen_manual = set()
        for token in manual_tokens:
            if not isinstance(token, str) or len(token) < 2 or any(ord(char) < 32 or ord(char) == 127 for char in token):
                raise ValueError("manual BPE tokens must be non-empty printable strings")
            encoded = token.encode("utf-8")
            if encoded not in seen_manual and any(encoded in row for row in raw_rows):
                active_manual.append(token)
                seen_manual.add(encoded)
        active_manual = active_manual[:max(0, vocab_size - SPECIAL_COUNT - 256 - 1)]
        merges: list[tuple[bytes, bytes]] = []
        known = {bytes([value]) for value in range(256)}
        merge_budget = max(0, vocab_size - SPECIAL_COUNT - 256 - len(active_manual))
        core = _native_core()
        native_ids = None
        if core is not None and core.bpe_available and 0 < merge_budget <= 65_536:
            native_ids = core.bpe_train_merges(
                raw_rows, max_merges=merge_budget,
                min_frequency=min_frequency, max_piece_bytes=max_piece_bytes,
            )
        if native_ids is not None:
            pieces = [bytes([value]) for value in range(256)]
            for left_id, right_id in native_ids:
                if left_id >= len(pieces) or right_id >= len(pieces):
                    raise RuntimeError("native BPE trainer returned an invalid piece reference")
                left, right = pieces[left_id], pieces[right_id]
                merged = left + right
                if merged in known or len(merged) > max_piece_bytes:
                    raise RuntimeError("native BPE trainer violated merge invariants")
                merges.append((left, right))
                pieces.append(merged)
                known.add(merged)
        else:
            while SPECIAL_COUNT + 256 + len(merges) + len(active_manual) < vocab_size:
                counts: Counter[tuple[bytes, bytes]] = Counter()
                for sequence in sequences:
                    counts.update(pairwise(sequence))
                eligible = [
                    (pair, count) for pair, count in counts.items()
                    if count >= min_frequency and len(pair[0]) + len(pair[1]) <= max_piece_bytes
                    and pair[0] + pair[1] not in known
                ]
                if not eligible:
                    break
                pair, _ = min(eligible, key=lambda item: (-item[1], item[0][0], item[0][1]))
                left, right = pair
                merged = left + right
                rebuilt = []
                for sequence in sequences:
                    output: list[bytes] = []
                    index = 0
                    while index < len(sequence):
                        if index + 1 < len(sequence) and sequence[index] == left and sequence[index + 1] == right:
                            output.append(merged)
                            index += 2
                        else:
                            output.append(sequence[index])
                            index += 1
                    rebuilt.append(output)
                sequences = rebuilt
                merges.append(pair)
                known.add(merged)
        if not merges and not active_manual:
            raise ValueError("BPE training found no mergeable byte pairs at the configured frequency")
        return cls(merges, active_manual)

    @classmethod
    def from_vocab(cls, vocab: list[str], *, approved_tokens: Iterable[str] = ()) -> ByteBPETokenizer:
        if not isinstance(vocab, list) or vocab[:len(_BASE)] != _BASE:
            raise ValueError("BPE vocabulary must preserve the 260 byte-token IDs")
        merges = []
        manual_tokens = []
        for marker in vocab[len(_BASE):]:
            if not isinstance(marker, str) or not marker.endswith(">"):
                raise ValueError("invalid BPE vocabulary marker")
            if marker.startswith("<bpe-manual:"):
                try:
                    manual_tokens.append(bytes.fromhex(marker[12:-1]).decode("utf-8"))
                except (ValueError, UnicodeDecodeError) as exc:
                    raise ValueError("invalid manual BPE token marker") from exc
                continue
            if not marker.startswith("<bpe:"):
                raise ValueError("invalid BPE vocabulary marker")
            parts = marker[5:-1].split(":")
            if len(parts) != 2:
                raise ValueError("invalid BPE merge marker")
            try:
                merges.append((bytes.fromhex(parts[0]), bytes.fromhex(parts[1])))
            except ValueError as exc:
                raise ValueError("invalid BPE merge bytes") from exc
        tokenizer = cls(merges, manual_tokens)
        known_pieces = set(tokenizer.piece_to_id) | set(tokenizer.manual_token_to_id)
        tokenizer.manual_tokens_used = list(dict.fromkeys([
            *tokenizer.manual_tokens_used,
            *(token for token in approved_tokens if isinstance(token, str) and token.encode("utf-8") in known_pieces),
        ]))
        return tokenizer

    def _encode_bpe_segment(self, data: bytes) -> list[int]:
        core = _native_core()
        if core is not None and core.bpe_available and len(self.native_merge_pairs) <= 65_536:
            native_ids = core.bpe_encode_segment(data, self.native_merge_pairs)
            if native_ids is not None:
                return [SPECIAL_COUNT + token_id for token_id in native_ids]
        sequence = [bytes([value]) for value in data]
        while len(sequence) > 1:
            candidates = [
                (self.merge_ranks[(sequence[i], sequence[i + 1])], i,
                 (sequence[i], sequence[i + 1]))
                for i in range(len(sequence) - 1)
                if (sequence[i], sequence[i + 1]) in self.merge_ranks
            ]
            if not candidates:
                break
            _, _, pair = min(candidates)
            merged = pair[0] + pair[1]
            output = []
            index = 0
            while index < len(sequence):
                if index + 1 < len(sequence) and (sequence[index], sequence[index + 1]) == pair:
                    output.append(merged)
                    index += 2
                else:
                    output.append(sequence[index])
                    index += 1
            sequence = output
        result = []
        for piece in sequence:
            base = _byte_id(piece)
            result.append(base if base is not None else self.piece_to_id[piece])
        return result

    def encode(self, text: str) -> list[int]:
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        data = text.encode("utf-8")
        if not self.manual_pieces:
            return self._encode_bpe_segment(data)
        result = []
        buffer = bytearray()
        index = 0
        while index < len(data):
            matched = next((piece for piece in self.manual_match_pieces if data.startswith(piece, index)), None)
            if matched is None:
                buffer.append(data[index])
                index += 1
                continue
            if buffer:
                result.extend(self._encode_bpe_segment(bytes(buffer)))
                buffer.clear()
            result.append(self.manual_token_to_id[matched])
            index += len(matched)
        if buffer:
            result.extend(self._encode_bpe_segment(bytes(buffer)))
        return result

    def decode(self, ids: Iterable[int]) -> str:
        payload = bytearray()
        for token_id in ids:
            if token_id == EOS_ID:
                break
            if token_id in (PAD_ID, SEP_ID):
                continue
            if SPECIAL_COUNT <= token_id < SPECIAL_COUNT + 256:
                payload.append(token_id - SPECIAL_COUNT)
            elif SPECIAL_COUNT + 256 <= token_id < SPECIAL_COUNT + 256 + len(self.pieces):
                payload.extend(self.pieces[token_id - SPECIAL_COUNT - 256])
            elif SPECIAL_COUNT + 256 + len(self.pieces) <= token_id < self.vocab_size:
                payload.extend(self.manual_pieces[token_id - SPECIAL_COUNT - 256 - len(self.pieces)])
            elif token_id == UNK_ID:
                payload.extend("�".encode())
            else:
                raise ValueError(f"token ID outside BPE vocabulary: {token_id}")
        return payload.decode("utf-8", errors="replace")


class ByteUnigramTokenizer:
    """Unigram-probability segmentation with deterministic byte fallback.

    Piece scores are estimated from substring counts (one-pass unigram fitting),
    then Viterbi chooses the highest log-probability segmentation. This is a
    lightweight baseline, not a claim of SentencePiece's EM training procedure.
    """

    algorithm = "byte_unigram"
    version = 1
    byte_fallback = True

    def __init__(self, scored_pieces: list[tuple[bytes, float]], manual_tokens: Iterable[str] = ()):
        self.id_to_char = list(_BASE)
        self.pieces: list[bytes] = []
        self.scores: list[float] = []
        seen = {bytes([value]) for value in range(256)}
        for piece, score in scored_pieces:
            if not isinstance(piece, bytes) or len(piece) < 2 or piece in seen or len(piece) > 256:
                raise ValueError("invalid or duplicate unigram piece")
            if not math.isfinite(float(score)) or float(score) >= 0:
                raise ValueError("unigram piece scores must be finite and negative")
            self.pieces.append(piece)
            self.scores.append(float(score))
            self.id_to_char.append(f"<uni:{float(score):.17g}:{piece.hex()}>")
            seen.add(piece)
        self.vocab_size = len(self.id_to_char)
        self.char_to_id = {token: index for index, token in enumerate(self.id_to_char)}
        self.by_first_byte: dict[int, list[tuple[bytes, float, int]]] = {}
        for index, (piece, score) in enumerate(zip(self.pieces, self.scores)):
            self.by_first_byte.setdefault(piece[0], []).append((piece, score, index))
        for candidates in self.by_first_byte.values():
            candidates.sort(key=lambda item: (-len(item[0]), item[0]))
        selected_bytes = set(self.pieces)
        self.manual_tokens_used = [
            token for token in manual_tokens
            if isinstance(token, str) and token.encode("utf-8") in selected_bytes
        ]
        self.byte_scores = [math.log(1.0 / 256.0)] * 256

    @classmethod
    def train(
        cls, texts: Iterable[str], *, vocab_size: int = 1024,
        min_frequency: int = 2, max_piece_bytes: int = 16,
        manual_tokens: Iterable[str] = (),
    ) -> ByteUnigramTokenizer:
        rows = _texts(texts)
        _validate_vocab_size(vocab_size)
        if isinstance(min_frequency, bool) or not isinstance(min_frequency, int) or min_frequency < 1:
            raise ValueError("min_frequency must be a positive integer")
        if isinstance(max_piece_bytes, bool) or not isinstance(max_piece_bytes, int) or not 2 <= max_piece_bytes <= 256:
            raise ValueError("max_piece_bytes must be in [2, 256]")
        counts: Counter[bytes] = Counter()
        for row in rows:
            for start in range(len(row)):
                for width in range(2, min(max_piece_bytes, len(row) - start) + 1):
                    counts[row[start:start + width]] += 1
        active_manual = []
        forced = set()
        for token in manual_tokens:
            if not isinstance(token, str) or len(token) < 2 or any(ord(char) < 32 or ord(char) == 127 for char in token):
                raise ValueError("manual unigram tokens must be non-empty printable strings")
            encoded = token.encode("utf-8")
            if encoded not in forced and any(encoded in row for row in rows):
                active_manual.append(token)
                forced.add(encoded)
                counts[encoded] = max(counts.get(encoded, 0), sum(row.count(encoded) for row in rows), 1)
        candidates = [
            (piece, count) for piece, count in counts.items()
            if count >= min_frequency or piece in forced
        ]
        candidates.sort(key=lambda item: (
            0 if item[0] in forced else 1,
            -item[1] * (len(item[0]) - 1), -item[1], -len(item[0]), item[0]
        ))
        selected = candidates[:max(0, vocab_size - SPECIAL_COUNT - 256)]
        if not selected:
            raise ValueError("Unigram training found no subword pieces at the configured frequency")
        byte_counts = Counter(value for row in rows for value in row)
        total = max(1, sum(count for _, count in selected) + sum(byte_counts.values()))
        return cls([(piece, math.log(count / total)) for piece, count in selected], active_manual)

    @classmethod
    def from_vocab(cls, vocab: list[str], *, approved_tokens: Iterable[str] = ()) -> ByteUnigramTokenizer:
        if not isinstance(vocab, list) or vocab[:len(_BASE)] != _BASE:
            raise ValueError("Unigram vocabulary must preserve the 260 byte-token IDs")
        pieces = []
        for marker in vocab[len(_BASE):]:
            if not isinstance(marker, str) or not marker.startswith("<uni:") or not marker.endswith(">"):
                raise ValueError("invalid unigram vocabulary marker")
            parts = marker[5:-1].split(":", 1)
            if len(parts) != 2:
                raise ValueError("invalid unigram piece marker")
            try:
                pieces.append((bytes.fromhex(parts[1]), float(parts[0])))
            except ValueError as exc:
                raise ValueError("invalid unigram piece marker") from exc
        tokenizer = cls(pieces)
        known_pieces = set(tokenizer.pieces)
        tokenizer.manual_tokens_used = list(dict.fromkeys([
            *tokenizer.manual_tokens_used,
            *(token for token in approved_tokens if isinstance(token, str) and token.encode("utf-8") in known_pieces),
        ]))
        return tokenizer

    def encode(self, text: str) -> list[int]:
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        data = text.encode("utf-8")
        length = len(data)
        best = [-math.inf] * (length + 1)
        previous: list[tuple[int, int] | None] = [None] * (length + 1)
        best[0] = 0.0
        for start in range(length):
            if best[start] == -math.inf:
                continue
            byte_id = data[start]
            candidate_score = best[start] + self.byte_scores[byte_id]
            if candidate_score > best[start + 1]:
                best[start + 1] = candidate_score
                previous[start + 1] = (start, SPECIAL_COUNT + byte_id)
            for piece, score, piece_index in self.by_first_byte.get(byte_id, ()):
                end = start + len(piece)
                if end <= length and data.startswith(piece, start):
                    candidate_score = best[start] + score
                    if candidate_score > best[end]:
                        best[end] = candidate_score
                        previous[end] = (start, SPECIAL_COUNT + 256 + piece_index)
        result = []
        cursor = length
        while cursor:
            step = previous[cursor]
            if step is None:
                raise RuntimeError("unigram Viterbi path is incomplete")
            cursor, token_id = step
            result.append(token_id)
        result.reverse()
        return result

    def decode(self, ids: Iterable[int]) -> str:
        payload = bytearray()
        for token_id in ids:
            if token_id == EOS_ID:
                break
            if token_id in (PAD_ID, SEP_ID):
                continue
            if SPECIAL_COUNT <= token_id < SPECIAL_COUNT + 256:
                payload.append(token_id - SPECIAL_COUNT)
            elif SPECIAL_COUNT + 256 <= token_id < self.vocab_size:
                payload.extend(self.pieces[token_id - SPECIAL_COUNT - 256])
            elif token_id == UNK_ID:
                payload.extend("�".encode())
            else:
                raise ValueError(f"token ID outside unigram vocabulary: {token_id}")
        return payload.decode("utf-8", errors="replace")


__all__ = ["ByteBPETokenizer", "ByteUnigramTokenizer"]
