"""Task prompts."""

SCENE_BEG_TOKEN, SCENE_END_TOKEN = "<SCENE>", "</SCENE>"
PROMPT_BEG_TOKEN, PROMPT_END_TOKEN = "<PROMPT>", "</PROMPT>"
OBJ_TOKEN = "<OBJ>"
SPECIAL_TOKENS = [OBJ_TOKEN, SCENE_BEG_TOKEN, SCENE_END_TOKEN, PROMPT_BEG_TOKEN, PROMPT_END_TOKEN]

TASK_SYSTEM_PROMPTS = {
    "qa": "Answer the question using the 3D scene.",
    "dense-cap": "Describe only the prompted object in the 3D scene. Be concise and faithful.",
}

QA_TEMPLATES = [
    "Based on the 3D scene, answer with a short phrase only: {question}",
    "Answer the following question about the 3D scene using a short phrase only: {question}",
    "Use the 3D scene to answer briefly and directly: {question}",
]

# validation uses the first template
DENSECAP_TEMPLATES = [
    "Look at the highlighted object in the scene and describe it.",
    "Describe the highlighted object.",
    "Focus on the highlighted region. Describe the object, including its function or material if visible.",
    "The highlighted region marks a specific object in the room. Provide a detailed caption for it.",
]

BOX_FORMAT = "<box>{:.2f}, {:.2f}, {:.2f}, {:.2f}, {:.2f}, {:.2f}</box>"


def ensure_special_spans(text: str, has_prompt: bool = False) -> str:
    """Prepend the (empty) scene / prompt span markers used by the QA instructions."""
    text = "" if text is None else str(text).strip()
    if SCENE_BEG_TOKEN not in text:
        text = f"{SCENE_BEG_TOKEN}{SCENE_END_TOKEN} " + text
    if has_prompt and PROMPT_BEG_TOKEN not in text:
        text = f"{PROMPT_BEG_TOKEN}{PROMPT_END_TOKEN} " + text
    return " ".join(text.split())
