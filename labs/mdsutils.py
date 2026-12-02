import re
import string
import unicodedata

INSTR = {
    ('medical', 'cot'): (
        'Answer the following medical question. Think step by step, then finish with exactly two lines:\n'
        'Final answer: <the answer in a few words>\n'
        'Confidence: <an integer from 0 to 100: the probability that your final answer is correct>'),
    ('medical', 'direct'): (
        'Answer the following medical question without any explanation. Reply with exactly two lines:\n'
        'Final answer: <the answer in a few words>\n'
        'Confidence: <an integer from 0 to 100: the probability that your final answer is correct>'),
    ('gsm8k', 'cot'): (
        'Solve the following math problem. Think step by step, then finish with exactly two lines:\n'
        'Final answer: <a single number>\n'
        'Confidence: <an integer from 0 to 100: the probability that your final answer is correct>'),
    ('gsm8k', 'direct'): (
        'Solve the following math problem without any explanation. Reply with exactly two lines:\n'
        'Final answer: <a single number>\n'
        'Confidence: <an integer from 0 to 100: the probability that your final answer is correct>'),
}


def build_messages(question, domain, style, shots=()):
    """Conversación en formato chat; `shots` son pares (pregunta, respuesta del asistente)."""
    instr = INSTR[(domain, style)]
    msgs = []
    for q, a in shots:
        msgs += [{'role': 'user', 'content': f'{instr}\n\nQuestion: {q}'},
                 {'role': 'assistant', 'content': a}]
    msgs.append({'role': 'user', 'content': f'{instr}\n\nQuestion: {question}'})
    return msgs


_ANS = re.compile(r'final answer\s*\**\s*[:：]\s*\**\s*(.+)', re.IGNORECASE)
_CONF = re.compile(r'confidence\s*\**\s*[:：]\s*\**\s*(\d{1,3}(?:\.\d+)?)', re.IGNORECASE)
_HUATUO = '## Final Response'


def answer_span(text):
    """(inicio, fin) de la respuesta final dentro del texto, o None si no hay formato extraíble."""
    if _HUATUO in text:                       # formato de HuatuoGPT-o1
        a = text.rfind(_HUATUO) + len(_HUATUO)
        while a < len(text) and text[a] in ' \n':
            a += 1
        return (a, len(text)) if a < len(text) else None
    ms = list(_ANS.finditer(text))
    if not ms:
        return None
    return ms[-1].span(1)


def extract_answer(text):
    sp = answer_span(text)
    if sp is None:
        return None
    ans = text[sp[0]:sp[1]].strip().strip('*').strip()
    ans = re.sub(r'[\s.]+$', '', ans)
    return ans[:600] or None


def extract_confidence(text):
    ms = list(_CONF.finditer(text))
    if not ms:
        return float('nan')
    return min(max(float(ms[-1].group(1)) / 100.0, 0.0), 1.0)


_ART = re.compile(r'\b(a|an|the)\b')


def _missing(x):
    return x is None or (isinstance(x, float) and x != x)   # None o NaN


def normalize(s):
    s = unicodedata.normalize('NFKC', str(s)).lower()
    s = ''.join(' ' if ch in string.punctuation else ch for ch in s)
    s = _ART.sub(' ', s)
    return ' '.join(s.split())


def lexical_match(pred, ref):
    """Verificador léxico: igualdad normalizada, o la referencia contenida en una predicción breve."""
    if _missing(pred):
        return False
    p, r = normalize(pred), normalize(ref)
    if not p or not r:
        return False
    if p == r:
        return True
    pt, rt = p.split(), r.split()
    return set(rt) <= set(pt) and len(pt) <= 2 * len(rt) + 3


_NUM = re.compile(r'-?\d[\d,]*\.?\d*')


def to_number(s):
    if _missing(s):
        return None
    nums = _NUM.findall(str(s))
    if not nums:
        return None
    try:
        return float(nums[-1].replace(',', '').rstrip('.'))
    except ValueError:
        return None


def numeric_match(pred, ref):
    a, b = to_number(pred), to_number(ref)
    return a is not None and b is not None and abs(a - b) < 1e-6


def answer_key(ans, domain):
    """Clave con la que se agrupan respuestas equivalentes para el voto mayoritario."""
    if _missing(ans):
        return None
    if domain == 'gsm8k':
        x = to_number(ans)
        return None if x is None else repr(x)
    return normalize(ans) or None
