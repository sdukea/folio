"""Stream text token by token without ever sending half a character."""

from __future__ import annotations

REPLACEMENT = "�"  # what decode() shows for bytes that aren't a complete character yet


class IncrementalDetokenizer:
    """Turns one request's tokens into text deltas.

    Some characters (emoji, Chinese) span several tokens. Decoding a partial character gives
    the replacement mark, so we wait until the character is complete. Decoding a few tokens of
    context, not just the newest one, also keeps leading spaces right.
    """

    def __init__(self, tokenizer, prompt_ids: list[int] | None = None, window: int = 5) -> None:
        self.tok = tokenizer
        self.ids: list[int] = list(prompt_ids[-window:]) if prompt_ids else []  # some context
        self.prefix_offset = 0  # start of the context already turned into text
        self.read_offset = len(self.ids)  # end of the text already returned

    def _decode(self, ids: list[int]) -> str:
        return self.tok.decode(ids, skip_special_tokens=True)

    def add(self, token_id: int) -> str:
        """Append one generated token; return the newly completed text (possibly empty)."""
        self.ids.append(token_id)
        prefix_text = self._decode(self.ids[self.prefix_offset : self.read_offset])
        new_text = self._decode(self.ids[self.prefix_offset :])
        if new_text.endswith(REPLACEMENT):
            return ""  # a character is still incomplete: wait for more tokens
        delta = new_text[len(prefix_text) :]
        self.prefix_offset = self.read_offset
        self.read_offset = len(self.ids)
        return delta
