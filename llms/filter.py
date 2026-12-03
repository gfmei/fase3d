"""Post-processing of generated text before evaluation: drop stray reasoning spans, chat / control markers, echoed
role prefixes and markdown, so exact-match and n-gram metrics see only the answer."""
import re

_THINK_OPEN, _THINK_CLOSE = "<think>", "</think>"
_SPECIAL_MARKERS = ("<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>", "<tool_call>",
                    "</tool_call>", "<|assistant|>", "<|user|>", "<|system|>")
_LEADING_PREFIXES = re.compile(r"^\s*(assistant|answer|response)\s*[:\-]\s*", flags=re.IGNORECASE)


def clean_answer(text: str) -> str:
    if not isinstance(text, str):
        text = str(text)
    if _THINK_CLOSE in text:
        text = text.rsplit(_THINK_CLOSE, 1)[-1]
    if _THINK_OPEN in text:
        text = text.split(_THINK_OPEN, 1)[0]
    for m in _SPECIAL_MARKERS:
        text = text.replace(m, " ")
    text = text.replace("**", "").replace("__", "")
    text = re.sub(r"[*_`]{1,3}", "", text)
    text = _LEADING_PREFIXES.sub("", text)
    return " ".join(text.strip().split())
