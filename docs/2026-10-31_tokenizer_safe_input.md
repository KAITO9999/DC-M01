# 2026-10-31 — Tokenizer-safe memory input

The train and validation JSONL corpus contains 22 distinct characters, producing 26 vocabulary IDs including the four special tokens.

The earlier memory-reasoning formatter inserted Japanese role labels and newline separators that were not in this alphabet. Those characters were converted to UNK IDs, so adding memory could silently make the model input less faithful.

Changes:
- History examples are now serialized as `question + space + answer`; the space is present in the training alphabet.
- Every retrieved history record is checked against the active tokenizer. OOV history is excluded from model input but remains in the Markdown cache.
- The user's prompt is checked before inference. If it contains OOV characters, model inference is skipped and the runtime reports known ratio, unknown count and token count.
- The original prompt and host-generated notice are still persisted as Markdown.
- OOV corrections are rejected before online learning.
- The runtime response includes an input_coverage object for the client.

This is a data-integrity gate, not a tokenizer expansion. The model remains restricted to the 22-character training alphabet and cannot be treated as a general Japanese language model.
