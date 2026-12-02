"""Оценка на настоящих парах «резюме–вакансия» с метками (niktigerbill/resume-job-description-fit-ru).

Метки: No Fit < Potential Fit < Good Fit. Почти у каждой вакансии одно резюме, поэтому меряем,
насколько скор отделяет подходящих от неподходящих: ROC-AUC и ранговая корреляция Спирмена.
Все сигналы считаются без учителя. Логрегрессия поверх них обучается на train, оценивается на test.

python scripts/evaluate_pairs.py <skills_dict_v3.json>
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from textmatch.model import TextMatcher, parse  # noqa: E402
from textmatch.sections import WEIGHTS  # noqa: E402
from textmatch.skills import SkillMatcher  # noqa: E402
from textmatch.experience import ExperienceMatcher

LABELS = {"No Fit": 0, "Potential Fit": 1, "Good Fit": 2}


def rowwise_cos(A, B):
    return np.asarray(A.multiply(B).sum(axis=1)).ravel()


def features(df, tm, sm, pool):
    vac = pool.map(parse, df.job_description_text.tolist(), chunksize=100)
    res = pool.map(parse, df.resume_text.tolist(), chunksize=100)
    f = pd.DataFrame(index=df.index)

    Vw, Vc = tm._vectorize(vac, "vacancy")
    Rw, Rc = tm._vectorize(res, "resume")
    f["text_word"] = rowwise_cos(Vw, Rw)
    f["text_char"] = rowwise_cos(Vc, Rc)
    f["text"] = tm.alpha * f.text_word + (1 - tm.alpha) * f.text_char

    WEIGHTS["flat"] = {"drop": 1.0}
    Fv, _ = tm._vectorize(vac, "flat")
    Fr, _ = tm._vectorize(res, "flat")
    f["text_flat"] = rowwise_cos(Fv, Fr)

    SV = sm.vectorize(df.job_description_text.tolist())
    SR = sm.vectorize(df.resume_text.tolist())
    f["skills_cos"] = rowwise_cos(SV, SR)
    nv = SV.getnnz(axis=1)
    f["skills_cover"] = np.where(nv > 0, (SV > 0).multiply(SR > 0).getnnz(axis=1) / np.maximum(nv, 1), 0)
    em = ExperienceMatcher(tm)
    f["experience"] = [em.evaluate(v, r)["score"] for v, r in zip(df.job_description_text, df.resume_text)]
    f["hybrid"] = (f.text + f.skills_cos + f.experience) / 3
    return f


def metrics(score, y):
    return {
        "AUC Good vs No": roc_auc_score(y[y != 1] == 2, score[y != 1]),
        "AUC Fit(G+P) vs No": roc_auc_score(y > 0, score),
        "Spearman": spearmanr(score, y).statistic,
    }


def main():
    dict_path = sys.argv[1]
    tm = TextMatcher.load(ROOT / "models/text_matcher.joblib")
    sm = SkillMatcher(dict_path)
    data = {s: pd.read_csv(ROOT / f"data/hf_fit_ru/{s}.csv") for s in ("train", "test")}
    with Pool(10) as pool:
        feats = {s: features(d, tm, sm, pool) for s, d in data.items()}
    ys = {s: d.label.map(LABELS).to_numpy() for s, d in data.items()}

    names = {
        "skills_cos": "Словарь навыков v3 (косинус)",
        "skills_cover": "Словарь: доля навыков вакансии в резюме",
        "text_flat": "TF-IDF весь текст, плоский",
        "text_word": "+ веса смысловых блоков (word)",
        "text": "+ символьные n-граммы",
        "experience": "Релевантность опыта",
        "hybrid": "Среднее: навыки, текст, опыт",
    }
    rows = {names[c]: metrics(feats["test"][c].to_numpy(), ys["test"]) for c in names}

    cols = ["text_word", "text_char", "text_flat", "skills_cos", "skills_cover"]
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    clf.fit(feats["train"][cols], ys["train"] > 0)
    rows["Логрегрессия по сигналам (обучена на train)"] = metrics(
        clf.predict_proba(feats["test"][cols])[:, 1], ys["test"])

    res = pd.DataFrame(rows).T.round(3)
    print(f"test: {len(ys['test'])} пар, {dict(pd.Series(ys['test']).value_counts().sort_index())}\n")
    print(res.to_string())
    coefs = dict(zip(cols, clf[-1].coef_[0].round(3)))
    print("\nкоэффициенты логрегрессии (стандартизованные признаки):", coefs)
    print("\nсредние скоры по меткам (test):")
    print(feats["test"].groupby(ys["test"])[list(names)].mean().round(3).rename(index={0: "No", 1: "Potential", 2: "Good"}))
    (ROOT / "reports").mkdir(exist_ok=True)
    res.to_csv(ROOT / "reports/eval_pairs.csv", encoding="utf-8-sig")


if __name__ == "__main__":
    main()
