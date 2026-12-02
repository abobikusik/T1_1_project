"""Отличает ли скор настоящую пару «резюме–вакансия» от случайной и находит ли «своё» резюме среди всех.

Нужен, чтобы понять, почему на метках Fit/No Fit все методы слабы: если пары тематически
находятся хорошо, а Fit/No Fit не различаются, то метка определяется не темой, а деталями
(уровень, лицензии, стаж), которые сходство текстов не ловит.

python scripts/diagnose_pairs.py <skills_dict_v3.json>
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from textmatch.model import TextMatcher, parse  # noqa: E402
from textmatch.sections import WEIGHTS  # noqa: E402
from textmatch.skills import SkillMatcher  # noqa: E402


def main():
    tm = TextMatcher.load(ROOT / "models/text_matcher.joblib")
    sm = SkillMatcher(sys.argv[1])
    d = (pd.read_csv(ROOT / "data/hf_fit_ru/test.csv")
         .drop_duplicates("resume_text").drop_duplicates("job_description_text").reset_index(drop=True))
    y = d.label.map({"No Fit": 0, "Potential Fit": 1, "Good Fit": 2}).to_numpy()
    with Pool(10) as p:
        vac = p.map(parse, d.job_description_text.tolist(), chunksize=50)
        res = p.map(parse, d.resume_text.tolist(), chunksize=50)

    WEIGHTS["flat"] = {"drop": 1.0}
    Vw, Vc = tm._vectorize(vac, "vacancy")
    Rw, Rc = tm._vectorize(res, "resume")
    Fv, _ = tm._vectorize(vac, "flat")
    Fr, _ = tm._vectorize(res, "flat")
    SV, SR = sm.vectorize(d.job_description_text.tolist()), sm.vectorize(d.resume_text.tolist())
    S = {
        "Словарь навыков": (SV @ SR.T).toarray(),
        "TF-IDF плоский": (Fv @ Fr.T).toarray(),
        "TF-IDF + блоки": (Vw @ Rw.T).toarray(),
    }
    S["TF-IDF + блоки + char"] = 0.7 * S["TF-IDF + блоки"] + 0.3 * (Vc @ Rc.T).toarray()
    S["Гибрид"] = 0.7 * S["TF-IDF + блоки + char"] + 0.3 * S["Словарь навыков"]

    n = len(d)
    perm = np.random.default_rng(0).permutation(n)
    rows = {}
    for name, M in S.items():
        diag, rnd = np.diag(M), M[np.arange(n), perm]
        rank = (M > diag[:, None]).sum(1) + 1  # место своего резюме среди всех резюме
        rows[name] = {
            "AUC пара vs случайная": roc_auc_score(np.r_[np.ones(n), np.zeros(n)], np.r_[diag, rnd]),
            "R@10 своё резюме": (rank <= 10).mean(),
            "MRR": (1 / rank).mean(),
            "R@10 No Fit": (rank[y == 0] <= 10).mean(),
            "R@10 Good Fit": (rank[y == 2] <= 10).mean(),
        }
    out = pd.DataFrame(rows).T.round(3)
    print(n, "пар (test, без дублей)")
    print(out.to_string())
    out.to_csv(ROOT / "reports/diagnose_pairs.csv", encoding="utf-8-sig")


if __name__ == "__main__":
    main()
