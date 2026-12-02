"""Базовая линия: сопоставление только по словарю навыков (skills_dict_v3.json)."""
import json
import re

import numpy as np
from scipy import sparse
from sklearn.preprocessing import normalize as l2

# Короткие алиасы вроде "go", "ts", "pd", "ad", "b2" дают массу ложных срабатываний
_SAFE_SHORT = {"c#", "c++", "1с", "1c", "ml", "мл", "qa", "bi", "ux", "ui", "r"}


class SkillMatcher:
    def __init__(self, dict_path):
        skills = json.load(open(dict_path, encoding="utf8"))
        self.names = [s["name"] for s in skills]
        # одна регулярка на все алиасы: один проход по тексту вместо сотен
        self.alias2ids = {}
        for i, s in enumerate(skills):
            for a in s["aliases"] + [s["name"]]:
                a = a.lower().replace("ё", "е")
                if len(a) > 2 or a in _SAFE_SHORT:
                    self.alias2ids.setdefault(a, set()).add(i)
        alts = sorted(self.alias2ids, key=len, reverse=True)
        self.pattern = re.compile(r"(?<![\w+#])(" + "|".join(map(re.escape, alts)) + r")(?![\w+#])")

    def extract(self, text: str) -> set[int]:
        t = text.lower().replace("ё", "е")
        return {i for m in self.pattern.finditer(t) for i in self.alias2ids[m.group(1)]}

    def vectorize(self, texts):
        rows, cols = [], []
        for r, t in enumerate(texts):
            for c in self.extract(t):
                rows.append(r)
                cols.append(c)
        m = sparse.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(len(texts), len(self.names)))
        return l2(m)
