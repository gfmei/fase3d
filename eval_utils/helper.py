import math
import re

import libs.capeval.bleu.bleu as capblue
import libs.capeval.cider.cider as capcider
import libs.capeval.meteor.meteor as capmeteor
import libs.capeval.rouge.rouge as caprouge
from libs.capeval.bleu.bleu_scorer import BleuScorer
from libs.dist import is_primary


def normalize_answer(data: str) -> str:
    """ScanQA answer normalization: lowercase, strip punctuation, fix common typos, digit -> word, drop leading
    articles (e.g. "a chair" == "chair", "5" == "five").  Applied to predictions and references."""
    data = str(data).lower()
    data = re.sub(r"[ ]+$", "", data)
    data = re.sub(r"^[ ]+", "", data)
    data = re.sub(r" {2,}", " ", data)
    data = re.sub(r"\.[ ]{2,}", ". ", data)
    data = re.sub(r"[^a-zA-Z0-9,'\s\-:]+", "", data)
    data = re.sub("ç", "c", data)
    data = re.sub("’", "'", data)
    for a, b in [("letf", "left"), ("let", "left"), ("tehre", "there"), ("rigth", "right"),
                 ("rght", "right"), ("behine", "behind"), ("tv", "TV"), ("chai", "chair"),
                 ("wasing", "washing"), ("waslked", "walked"), ("oclock", "o'clock")]:
        data = re.sub(r"\b%s\b" % a, b, data)
    data = re.sub(r"\bo'[ ]+clock\b", "o'clock", data)
    _num = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
            "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
            "seventeen", "eighteen", "nineteen", "twenty"]
    for d, w in enumerate(_num):
        data = re.sub(r"\b%d\b" % d, w, data)
    data = re.sub(r"\bnone\b", "zero", data)
    data = re.sub(r"\b23\b", "twenty-three", data)
    data = re.sub(r"\b([a-zA-Z]+)([0-9])\b", r"\g<1>", data)
    data = re.sub(r"\ba\b ([a-zA-Z]+)", r"\g<1>", data)
    data = re.sub(r"\ban\b ([a-zA-Z]+)", r"\g<1>", data)
    data = re.sub(r"\bthe\b ([a-zA-Z]+)", r"\g<1>", data)
    data = re.sub(r"\bbackwards\b", "backward", data)
    return data


def exact_match_any_ref(pred: str, refs) -> bool:
    pred = normalize_answer(pred)
    refs = [normalize_answer(r) for r in refs]
    return pred in refs


def refined_match_any_ref(pred: str, refs) -> bool:
    """Refined exact match: normalized substring containment in either direction (a correct but longer / shorter
    answer still counts, e.g. 'stainless steel material' vs 'stainless steel')."""
    p = normalize_answer(pred).replace(" ", "")
    if not p:
        return False
    for r in refs:
        g = normalize_answer(r).replace(" ", "")
        if g and (p in g or g in p):
            return True
    return False


def corpus_bleu_short_exact(corpus: dict, candidates: dict, n: int = 4):
    """Corpus BLEU-1..n (coco-caption BleuScorer counts, 'closest' reference length, same smoothing) where an answer
    of L < n words, which has no k-grams for k > L, counts as one whole-answer k-gram at every missing order
    k = L+1..n: a match if it equals one of the references (lowercase, whitespace-collapsed), else a miss.  Long
    answers and the brevity penalty are exactly coco-caption.  Returns [BLEU-1..n]."""
    norm = lambda t: " ".join(str(t).strip().lower().split())
    bs = BleuScorer(n=n)
    keys = list(candidates.keys())
    for k in keys:
        bs += (candidates[k][0], corpus[k])
    small, tiny = 1e-9, 1e-15
    guess, correct = [0] * n, [0] * n
    testlen = reflen = 0
    for key, comps in zip(keys, bs.ctest):
        L = comps["testlen"]
        testlen += L
        reflen += bs._single_reflen(comps["reflen"], "closest", L)
        for j in range(n):
            guess[j] += comps["guess"][j]
            correct[j] += comps["correct"][j]
        if L < n:
            hit = L > 0 and norm(candidates[key][0]) in [norm(r) for r in corpus[key]]
            for j in range(L, n):
                guess[j] += 1
                correct[j] += int(hit)
    bleus, b = [], 1.0
    for j in range(n):
        b *= float(correct[j] + tiny) / (guess[j] + small)
        bleus.append(b ** (1.0 / (j + 1)))
    ratio = (testlen + tiny) / (reflen + small)
    if ratio < 1:
        bleus = [x * math.exp(1 - 1 / ratio) for x in bleus]
    return bleus


def score_captions(corpus: dict, candidates: dict, bleu_mode: str = "corpus"):
    """coco-caption BLEU-1..4 (corpus level; ``bleu_mode='corpus_short'`` uses corpus_bleu_short_exact), CIDEr,
    ROUGE-L and METEOR (rank 0 only; needs Java).  Returns (per-caption scores, log message, metrics)."""
    bleu = capblue.Bleu(4).compute_score(corpus, candidates)
    cider = capcider.Cider().compute_score(corpus, candidates)
    rouge = caprouge.Rouge().compute_score(corpus, candidates)
    try:
        if not is_primary():
            raise RuntimeError("skipped on non-primary rank")
        meteor = capmeteor.Meteor().compute_score(corpus, candidates)
    except Exception as e:
        print(f"[eval] METEOR unavailable ({e}); reporting METEOR=0.")
        meteor = (0.0, [0.0] * len(candidates))
    b = corpus_bleu_short_exact(corpus, candidates) if bleu_mode == "corpus_short" else [float(x) for x in bleu[0]]
    per_caption = {f"bleu-{k + 1}": [float(x) for x in bleu[1][k]] for k in range(4)}
    per_caption.update({"cider": [float(x) for x in cider[1]], "rouge": [float(x) for x in rouge[1]],
                        "meteor": [float(x) for x in meteor[1]]})
    message = "\n".join([f"[BLEU-{k + 1}] {b[k]:.4f}" for k in range(4)] + [
        f"[CIDEr] {cider[0]:.4f}", f"[ROUGE-L] {rouge[0]:.4f}", f"[METEOR] {meteor[0]:.4f}"])
    metrics = {"BLEU-4": float(b[3]), "CiDEr": cider[0], "Rouge": rouge[0], "METEOR": meteor[0]}
    return per_caption, message, metrics
