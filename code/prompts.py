import re

LABEL_TO_ID = {"entailment": 0, "neutral": 1, "contradiction": 2}
ID_TO_LABEL = {v: k for k, v in LABEL_TO_ID.items()}


def build_prompt(item, script, prompt_type):
    if item["task"] == "nli":
        p, h = item[script]["premise"], item[script]["hypothesis"]
        if prompt_type == "direct":
            return (
                "Read the premise and hypothesis. Decide whether the hypothesis is entailed by, "
                "contradicts, or is neutral with respect to the premise.\n\n"
                f"Premise: {p}\nHypothesis: {h}\n\n"
                "Answer with exactly one word: entailment, contradiction, or neutral."
            )
        return (
            "Read the premise and hypothesis. Think step by step about whether the premise supports, "
            "contradicts, or neither entails the hypothesis.\n\n"
            f"Premise: {p}\nHypothesis: {h}\n\n"
            'End with a final line exactly in the format: Answer: <entailment|neutral|contradiction>'
        )
    q = item[script]["question"]
    if prompt_type == "direct":
        return (
            "Solve the following math problem. Give only the final numeric answer on the last line "
            'in the format: Answer: <number>\n\n'
            f"Problem: {q}"
        )
    return (
        "Solve the following math problem step by step. End with a final line exactly in the format: "
        "Answer: <number>\n\n"
        f"Problem: {q}"
    )


NLI_PAT = re.compile(r"(entail\w*|neutral\w*|contradict\w*)", re.I)


def parse_nli(text):
    tail = text
    m = list(re.finditer(r"answer\s*[:\-]", text, flags=re.I))
    if m:
        tail = text[m[-1].end():]
    hit = NLI_PAT.findall(tail)
    if not hit:
        hit = NLI_PAT.findall(text)
    if not hit:
        return None
    w = hit[-1].lower()
    if w.startswith("entail"):
        return LABEL_TO_ID["entailment"]
    if w.startswith("contradict"):
        return LABEL_TO_ID["contradiction"]
    return LABEL_TO_ID["neutral"]


NUMPAT = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def parse_number(text):
    tail = text
    m = list(re.finditer(r"answer\s*[:\-]", text, flags=re.I))
    if m:
        tail = text[m[-1].end():]
    nums = NUMPAT.findall(tail)
    if not nums:
        nums = NUMPAT.findall(text)
    if not nums:
        return None
    try:
        return float(nums[-1].replace(",", ""))
    except ValueError:
        return None


def check(pred, gold, task):
    if pred is None:
        return 0
    if task == "nli":
        return int(pred == gold)
    try:
        return int(abs(float(pred) - float(gold)) < 1e-4)
    except (TypeError, ValueError):
        return 0


def detect_script(text):
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return "none"
    ar = sum(1 for c in letters if "\u0600" <= c <= "\u06FF") / len(letters)
    lat = sum(1 for c in letters if "a" <= c.lower() <= "z") / len(letters)
    if ar >= 0.6:
        return "arabic"
    if lat >= 0.6:
        return "latin"
    return "mixed"
