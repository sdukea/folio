"""When does a sequence stop, and how much of its text is safe to stream so far?"""

from __future__ import annotations

from folio.interfaces import SamplingParams, SequenceStatus

EOS_IDS = frozenset({151645, 151643})  # <|im_end|> and <|endoftext|>


class StopChecker:
    """Feed it one token at a time. It returns the text that may be shown, and when to stop.

    With stop strings, the last (longest stop string - 1) characters are held back: they
    might be the start of a stop string, which must never reach the user.
    """

    def __init__(self, params: SamplingParams, eos_ids: frozenset[int] = EOS_IDS) -> None:
        self.params = params
        self.eos_ids = eos_ids
        self.text = ""  # all generated text so far (EOS excluded)
        self.emitted = 0  # how many characters of self.text were already returned
        self.hold = max((len(s) for s in params.stop), default=1) - 1

    def update(
        self, token_id: int, token_text: str, num_output_tokens: int
    ) -> tuple[str, SequenceStatus | None]:
        """Returns (text to emit now, finish status or None if the sequence continues)."""
        if token_id in self.eos_ids and not self.params.ignore_eos:
            return self._flush(len(self.text)), SequenceStatus.FINISHED_STOPPED
        self.text += token_text
        found = [i for i in (self.text.find(s) for s in self.params.stop) if i != -1]
        if found:
            return self._flush(min(found)), SequenceStatus.FINISHED_STOPPED
        if num_output_tokens >= self.params.max_tokens:
            return self._flush(len(self.text)), SequenceStatus.FINISHED_LENGTH
        return self._flush(max(self.emitted, len(self.text) - self.hold)), None

    def _flush(self, upto: int) -> str:
        """Return the not-yet-emitted text up to character `upto`, and remember it was sent."""
        out = self.text[self.emitted : upto]
        self.emitted = max(self.emitted, upto)
        return out
