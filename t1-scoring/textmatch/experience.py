"""Extract relevant experience only, independently of the skills list.

Оценка опыта — сумма сходств релевантных эпизодов. Деление на общее число
эпизодов не выполняется: нерелевантные эпизоды вычленяются в отдельный список
и в оценку не входят."""
import re

from .sections import split_sections

_START = re.compile(r"^\s*(?:опыт(?: работы)?|места работы|карьера|work experience|employment history)\s*:?\s*$", re.I)
_INLINE = re.compile(r"^\s*(?:опыт работы|места работы|work experience)\s*:\s*(.+)$", re.I)
_STOP = re.compile(r"^\s*(?:навыки|ключевые навыки|стек|образование|о себе|контакты|сертификаты|skills|education|summary)\s*(?::|$)", re.I)
_JOB = re.compile(r"^\s*(?:(?:\d{1,2}[./])?\d{4}|(?:январь|февраль|март|апрель|май|июнь|июль|август|сентябрь|октябрь|ноябрь|декабрь)\s+\d{4})\s*[–—-]", re.I)
_NONE = re.compile(r"(?:без опыта|нет опыта|опыт[а]?\s+(?:коммерческой\s+)?(?:работы|разработки)?\s*нет|no (?:work )?experience)", re.I)


def extract_experience(text):
    """Extract employment episodes; never treat a skills list as employment."""
    episodes, current, active = [], [], False

    def flush():
        chunk = "\n".join(current).strip()
        if chunk and not _NONE.fullmatch(chunk.rstrip(". ")):
            episodes.append(chunk)
        current.clear()

    for line in text.splitlines():
        inline = _INLINE.match(line)
        if _START.match(line) or inline:
            flush()
            active = True
            if inline:
                current.append(inline.group(1))
        elif _STOP.match(line):
            flush()
            active = False
        elif active:
            if _JOB.match(line):
                flush()
            current.append(line)
    flush()
    return episodes


class ExperienceMatcher:
    def __init__(self, text_matcher, threshold=0.15):
        if not 0 <= threshold <= 1:
            raise ValueError("threshold must be between 0 and 1")
        self.tm = text_matcher
        self.threshold = threshold

    def evaluate(self, vacancy, resume):
        episodes = extract_experience(resume)
        result = {"score": 0.0, "relevant": [], "irrelevant": [], "status": "not_found"}
        if not episodes:
            return result
        target = "\n".join(chunk for kind, chunk in split_sections(vacancy)
                           if kind in {"title", "duties", "requirements", "experience", "body"})
        scores = self.tm.similarity(self.tm.vectorize([target], "vacancy"),
                                    self.tm.vectorize(episodes, "resume"))[0]
        for episode, score in zip(episodes, scores):
            score = max(0.0, min(1.0, float(score)))
            key = "relevant" if score >= self.threshold else "irrelevant"
            result[key].append({"text": episode, "score": score})
        result["status"] = "evaluated"
        # Оценка опыта — сумма сходств только релевантных эпизодов:
        # релевантный опыт вычленяется, деление на все эпизоды не применяется.
        result["score"] = sum(e["score"] for e in result["relevant"])
        return result
