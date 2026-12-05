from collections.abc import Iterator

from transformers import AutoTokenizer


class SimpleChunker:
    def __init__(self, model_name: str, max_tokens: int = 300):
        if max_tokens < 1:
            raise ValueError("max_tokens deve ser positivo.")
        self.max_tokens = max_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)

    def create_chunks(self, text_content: str) -> list[str]:
        chunks = []
        current = ""

        for line in text_content.splitlines():
            paragraph = line.strip()
            if not paragraph:
                continue

            candidate = f"{current}\n\n{paragraph}" if current else paragraph
            if self._token_count(candidate) <= self.max_tokens:
                current = candidate
            elif current and self._token_count(paragraph) <= self.max_tokens:
                chunks.append(current)
                current = paragraph
            else:
                parts = list(self._split_text(candidate))
                chunks.extend(parts[:-1])
                current = parts[-1]

        if current:
            chunks.append(current)
        return chunks

    def _split_text(self, text: str) -> Iterator[str]:
        while text:
            offsets = self.tokenizer(
                text,
                add_special_tokens=False,
                return_offsets_mapping=True,
                verbose=False,
            )["offset_mapping"]
            if len(offsets) <= self.max_tokens:
                yield text
                return

            split_at = offsets[self.max_tokens - 1][1]
            if split_at < len(text) and not text[split_at].isspace():
                word_boundary = text.rfind(" ", 0, split_at)
                if word_boundary > 0:
                    split_at = word_boundary

            while split_at and self._token_count(text[:split_at]) > self.max_tokens:
                split_at -= 1
            if not split_at:
                raise ValueError("O limite de tokens é insuficiente para dividir o texto.")

            yield text[:split_at].rstrip()
            text = text[split_at:].lstrip()

    def _token_count(self, text: str) -> int:
        return len(self.tokenizer.encode(text, add_special_tokens=False, verbose=False))
