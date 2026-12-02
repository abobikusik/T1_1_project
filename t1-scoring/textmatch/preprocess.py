"""Нормализация, токенизация и лемматизация русско-английского текста вакансий/резюме."""
import re
from functools import lru_cache

import pymorphy3
import snowballstemmer

_morph = pymorphy3.MorphAnalyzer()
_en_stem = snowballstemmer.stemmer("english")

# Токен: слово/число, допускаем технические хвосты (c++, c#, node.js, asp.net, 1с)
_TOKEN_RE = re.compile(r"\.net|[a-zа-я0-9]+(?:\+\+|#|(?:[.\-][a-zа-я0-9]+)+)?")
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_EMAIL_RE = re.compile(r"\S+@\S+\.\S+")
_PHONE_RE = re.compile(r"\+?\d[\d\s\-()]{8,}\d")

# Устойчивые технические написания, которые нельзя резать токенизатором
_PHRASES = {
    "ci/cd": "cicd", "ci-cd": "cicd", "c/c++": "c++", "1c": "1с",
    "machine learning": "ml", "машинное обучение": "ml", "машинного обучения": "ml",
    "data science": "datascience", "big data": "bigdata", "rest api": "restapi",
    "power bi": "powerbi", "node js": "node.js", "react native": "reactnative",
    "unit test": "unittest", "юнит-тест": "unittest", "a/b": "abtest",
}

STOPWORDS = set("""
и в во не что он на я с со как а то все она так его но да ты к у же вы за бы по только ее мне было вот от меня еще нет о из ему
теперь когда даже ну вдруг ли если уже или ни быть был него до вас нибыть опять уж вам ведь там потом себя ничего ей может они
тут где есть надо ней для мы тебя их чем была сам чтоб без будто чего раз тоже себе под будет ж тогда кто этот того потому этого
какой совсем ним здесь этом один почти мой тем чтобы нее сейчас были куда зачем всех никогда можно при наконец два об другой хоть
после над больше тот через эти нас про всего них какая много разве три эту моя впрочем хорошо свою этой перед иногда лучше чуть
том нельзя такой им более всегда конечно всю между это весь свой который наш ваш также либо иметь являться очень каждый любой
the a an and or of to in on for with at by from as is are be been was were this that these those it its we our you your they their
will would can could should may must have has had do does not no but if so than then there here which who whom what when where how
all any each other such only own same too very just also into over about up out more most some us
""".split())


def normalize(text: str) -> str:
    text = text.lower().replace("ё", "е")
    text = _URL_RE.sub(" ", text)
    text = _EMAIL_RE.sub(" ", text)
    text = _PHONE_RE.sub(" ", text)
    for src, dst in _PHRASES.items():
        text = text.replace(src, dst)
    return text


@lru_cache(maxsize=500_000)
def lemma(word: str) -> str:
    if re.search(r"[а-я]", word):
        return _morph.parse(word)[0].normal_form.replace("ё", "е")
    if word.isalpha() and len(word) > 3:
        return _en_stem.stemWord(word)
    return word


BOUND = "|"  # граница фразы: через неё не строятся биграммы
_SEGMENT_RE = re.compile(r"[\n•;:!?()\[\]]|[.,](?=\s)")


def _lemmas(tok: str) -> list[str]:
    tok = tok.strip(".-")
    if not tok or tok.isdigit() or (len(tok) < 2 and tok not in {"c", "r"}):
        return []
    parts = [tok]
    if "-" in tok:  # python-разработчик -> python, разработчик
        parts = [x for x in tok.split("-") if len(x) > 1 and not x.isdigit()] or [tok]
    return [lem for lem in map(lemma, parts) if lem not in STOPWORDS]


def tokenize(text: str) -> list[str]:
    """Текст -> леммы без стоп-слов; между фразами (пункты, предложения, перечисления) стоит BOUND."""
    out = []
    for seg in _SEGMENT_RE.split(normalize(text)):
        toks = [lem for tok in _TOKEN_RE.findall(seg) for lem in _lemmas(tok)]
        if toks:
            if out:
                out.append(BOUND)
            out.extend(toks)
    return out
