"""Explore the Qwen2.5 tokenizer: ids, tokens, special tokens and the chat template.

Run: python scripts/explore_tokenizer.py
"""

from transformers import AutoTokenizer

MODEL = "models/Qwen2.5-0.5B-Instruct"
SAMPLES = [
    "Hello, world!",
    "unbelievably",
    "12345678",
    "hello",
    " hello",
    "Bonjour, je m'appelle Folio.",
]


def show(tok, text: str) -> None:
    """Print the token count, ids and token strings for `text`, and check the round trip."""
    ids = tok.encode(text, add_special_tokens=False)
    tokens = tok.convert_ids_to_tokens(ids)
    print(f"{text!r:32} {len(ids):2} tokens  ids={ids}")
    print(f"{'':32}           pieces={tokens}")
    assert tok.decode(ids) == text, f"round trip failed for {text!r}"


def main() -> None:
    tok = AutoTokenizer.from_pretrained(MODEL)
    print(f"vocabulary size: {len(tok)}\n")

    for text in SAMPLES:
        show(tok, text)

    print("\nspecial tokens:")
    for name in ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]:
        print(f"  {name:15} id {tok.convert_tokens_to_ids(name)}")

    messages = [{"role": "user", "content": "Hello!"}]
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    with_template = len(tok.encode(text, add_special_tokens=False))
    bare = len(tok.encode("Hello!", add_special_tokens=False))
    print("\nchat template output:")
    print(text)
    print(f"'Hello!' alone is {bare} tokens; with the chat template it is {with_template} tokens.")


if __name__ == "__main__":
    main()
