"""Plain prompt format of the dense-captioning datasets: ``### human: {instruction} ### assistant: {answer}``."""


def render_prompt(instruction, answer=None, system=None):
    """``answer=None`` returns the generation prefix (it ends where the model starts the answer); otherwise the full
    supervised sequence.  The prefix is a token prefix of the full string, so label masking by prefix length is
    exact.  A task system prompt is folded into the human turn."""
    inst = str(instruction)
    for mk in ("<OBJ>", "<PROMPT>", "</PROMPT>", "<SCENE>", "</SCENE>"):   # the object is given by the visual prompt
        inst = inst.replace(mk, "")
    inst = " ".join(inst.split())
    sys_p = str(system).strip() if system else ""
    human = f"{sys_p} {inst}".strip() if sys_p else inst
    prefix = f"### human: {human} ### assistant:"
    return prefix if answer is None else f"{prefix} {str(answer).strip()}"
