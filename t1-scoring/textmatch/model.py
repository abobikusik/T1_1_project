"""Сопоставление вакансии и резюме по полному тексту: TF-IDF + косинусное сходство.

Два канала:
  * word  — леммы + биграммы лемм, IDF обучен на корпусе вакансий;
  * char  — символьные n-граммы по леммам, ловят опечатки, слитные/раздельные написания,
            однокоренные слова и транслит, которых нет в словаре навыков.
Каждый документ — взвешенная сумма векторов его смысловых блоков (см. sections.py).
"""
from dataclasses import dataclass, field

import joblib
import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize as l2

from .preprocess import BOUND, tokenize
from .sections import WEIGHTS, split_sections


def word_ngrams(tokens):
    uni = [t for t in tokens if t != BOUND]
    return uni + [a + " " + b for a, b in zip(tokens, tokens[1:]) if BOUND not in (a, b)]


def as_string(tokens):
    return " ".join(t for t in tokens if t != BOUND)


def identity(x):
    return x


def parse(text: str) -> list[tuple[str, list[str]]]:
    """Текст -> [(тип_блока, леммы)]."""
    return [(kind, tokenize(chunk)) for kind, chunk in split_sections(text)]


@dataclass
class TextMatcher:
    alpha: float = 0.7  # вес word-канала, 1-alpha — char-канала
    min_df: int = 3
    max_df: float = 0.4
    word: TfidfVectorizer = field(default=None, repr=False)
    char: TfidfVectorizer = field(default=None, repr=False)

    # ---------- обучение ----------
    def fit(self, parsed_docs: list[list[tuple[str, list[str]]]]):
        flat = [[t for _, toks in doc for t in toks] for doc in parsed_docs]
        self.word = TfidfVectorizer(analyzer=word_ngrams, min_df=self.min_df, max_df=self.max_df,
                                    sublinear_tf=True, max_features=400_000, dtype=np.float32)
        self.word.fit(flat)
        self.char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=self.min_df,
                                    max_df=self.max_df, sublinear_tf=True, max_features=300_000,
                                    dtype=np.float32)
        self.char.fit([as_string(d) for d in flat])
        return self

    # ---------- векторизация ----------
    def _vectorize(self, parsed_docs, role: str):
        w = WEIGHTS[role]
        rows_tok, rows_str, row_doc, row_w = [], [], [], []
        for i, doc in enumerate(parsed_docs):
            for kind, toks in doc:
                if toks and w.get(kind, 1.0) > 0:
                    rows_tok.append(toks)
                    rows_str.append(as_string(toks))
                    row_doc.append(i)
                    row_w.append(w.get(kind, 1.0))
        # блоки векторизуются без нормировки: вклад блока ~ его длина * вес,
        # иначе короткий заголовок весил бы столько же, сколько весь опыт работы
        self.word.norm = self.char.norm = None
        n = len(parsed_docs)
        agg = sparse.csr_matrix((row_w, (row_doc, range(len(row_doc)))), shape=(n, len(row_doc)))
        if not row_doc:
            return (sparse.csr_matrix((n, len(self.word.vocabulary_))),
                    sparse.csr_matrix((n, len(self.char.vocabulary_))))
        W = l2(agg @ self.word.transform(rows_tok))
        C = l2(agg @ self.char.transform(rows_str))
        return W, C

    def vectorize(self, texts: list[str], role: str):
        return self._vectorize([parse(t) for t in texts], role)

    # ---------- скоринг ----------
    def similarity(self, A, B):
        """A, B — пары (W, C); возвращает матрицу косинусных сходств |A| x |B|."""
        sw = (A[0] @ B[0].T).toarray()
        sc = (A[1] @ B[1].T).toarray()
        return self.alpha * sw + (1 - self.alpha) * sc

    def rank(self, vacancy: str, resumes: list[str]):
        V = self.vectorize([vacancy], "vacancy")
        R = self.vectorize(resumes, "resume")
        scores = self.similarity(V, R)[0]
        order = np.argsort(-scores)
        return [(int(i), float(scores[i])) for i in order]

    def explain(self, vacancy: str, resume: str, top: int = 10):
        """Какие термины вакансии дали вклад в сходство и какие важные термины в резюме не найдены."""
        V = self.vectorize([vacancy], "vacancy")[0].tocsr()
        R = self.vectorize([resume], "resume")[0].tocsr()
        names = self.word.get_feature_names_out()
        v = dict(zip(V.indices, V.data))
        r = dict(zip(R.indices, R.data))
        contrib = sorted(((v[i] * r[i], names[i]) for i in v.keys() & r.keys()), reverse=True)
        missing = sorted(((wt, names[i]) for i, wt in v.items() if i not in r and " " not in names[i]),
                         reverse=True)
        return {
            "matched": [(t, round(float(c), 4)) for c, t in contrib[:top]],
            "missing": [t for _, t in missing[:top]],
        }

    # ---------- сохранение ----------
    def save(self, path):
        joblib.dump(self, path, compress=3)

    @staticmethod
    def load(path) -> "TextMatcher":
        return joblib.load(path)
