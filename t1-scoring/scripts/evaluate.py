"""Прокси-оценка ранжирования без размеченных пар «резюме–вакансия».

Задача: по тексту вакансии (без строки «Должность») найти в пуле вакансии той же профессии.
Профессия берётся из заголовка правилами ниже, сам заголовок из текстов вырезан,
вакансии той же компании из выдачи исключены (иначе модель находит дубликаты, а не профессию).
Хорошее сходство «вакансия–вакансия» по профессии — необходимое условие хорошего «вакансия–резюме».

python scripts/evaluate.py <vacancies_ru.csv> <skills_dict_v3.json>
"""
import re
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from textmatch.model import TextMatcher  # noqa: E402
from textmatch.sections import WEIGHTS  # noqa: E402
from textmatch.skills import SkillMatcher  # noqa: E402

PROFESSIONS = [  # порядок важен
    ("data_engineer", r"data engineer|дата инженер|инженер данных|dwh|etl"),
    ("ds_ml", r"data scien|machine learning|\bml\b|nlp|computer vision|машинн\w+ обучен|cv engineer|deep learning"),
    ("data_analyst", r"аналитик данных|data analyst|bi[- ]аналитик|bi developer|продуктов\w+ аналитик|product analyst|аналитик bi"),
    ("sys_analyst", r"системн\w+ аналитик|бизнес[- ]аналитик|business analyst|system analyst"),
    ("qa", r"\bqa\b|тестировщ|тестирован|test engineer|sdet|automation"),
    ("devops", r"devops|\bsre\b|site reliability|platform engineer"),
    ("security", r"безопасност|security|пентест|soc\b|appsec"),
    ("sysadmin", r"системн\w+ администратор|sysadmin|system administrator|администратор (linux|windows|сет)"),
    ("support", r"поддержк|support|helpdesk|help desk|service desk"),
    ("1c", r"\b1[сc]\b"),
    ("mobile", r"\bios\b|android|flutter|mobile|мобильн|react native"),
    ("frontend", r"front|фронт|react|vue|angular|верстальщик|javascript|typescript"),
    ("python", r"python|django"),
    ("java", r"\bjava\b|kotlin|scala"),
    ("golang", r"golang|\bgo\b"),
    ("php", r"php|laravel|битрикс|bitrix"),
    ("dotnet", r"c#|\.net|dotnet"),
    ("cpp", r"c\+\+|\bc/"),
    ("gamedev", r"unity|unreal|game|игр"),
    ("design", r"дизайнер|designer|ux|ui"),
    ("product_pm", r"product manager|продакт|менеджер продукта|владелец продукта|product owner"),
    ("project_pm", r"project manager|руководитель проект|менеджер проект|scrum master"),
    ("marketing", r"маркетолог|marketing|seo|сео|smm|таргет|контекст"),
    ("sales", r"продаж|sales|account manager|аккаунт"),
    ("hr", r"\bhr\b|рекрутер|recruit|подбор персонала"),
]


def profession(title: str):
    t = title.lower().replace("ё", "е")
    for name, pat in PROFESSIONS:
        if re.search(pat, t):
            return name
    return None


def field(text, name):
    m = re.search(rf"^{name}:\s*(.+)$", text, flags=re.M)
    return m.group(1).strip() if m else ""


def strip_title(text):
    return re.sub(r"^Должность:.*$", "", text, count=1, flags=re.M)


def evaluate(S, labels, companies, q_idx, ks=(10,), map_k=100):
    """S: |Q| x |pool| сходства; q_idx — позиции запросов в пуле."""
    p_at = {k: [] for k in ks}
    aps, rrs = [], []
    for row, qi in enumerate(q_idx):
        s = S[row].copy()
        s[companies == companies[qi]] = -np.inf  # сам запрос и та же компания
        top = np.argpartition(-s, map_k)[:map_k]
        top = top[np.argsort(-s[top])]
        rel = labels[top] == labels[qi]
        for k in ks:
            p_at[k].append(rel[:k].mean())
        hits = np.flatnonzero(rel)
        rrs.append(1 / (hits[0] + 1) if len(hits) else 0)
        n_rel = min((labels == labels[qi]).sum() - 1, map_k)
        aps.append((np.cumsum(rel)[hits] / (hits + 1)).sum() / max(n_rel, 1))
    out = {f"P@{k}": np.mean(v) for k, v in p_at.items()}
    out.update({"MRR": np.mean(rrs), f"MAP@{map_k}": np.mean(aps)})
    return out


def main():
    csv_path, dict_path = sys.argv[1], sys.argv[2]
    df = pd.read_csv(csv_path)
    store = joblib.load(ROOT / "data/parsed.joblib")
    parsed = store["parsed"]
    tm = TextMatcher.load(ROOT / "models/text_matcher.joblib")

    df["title"] = df.text.map(lambda t: field(t, "Должность"))
    df["company"] = df.text.map(lambda t: field(t, "Компания"))
    df["prof"] = df.title.map(profession)
    pool = df[(df.origin == "kaggle_hhru-it-vacancies") & df.prof.notna()].drop_duplicates("text")
    pool = pool.sample(min(20000, len(pool)), random_state=42)
    idx = pool.index.to_numpy()
    labels = pool.prof.to_numpy()
    companies = pool.company.to_numpy()
    rng = np.random.default_rng(0)
    q_pos = rng.choice(len(pool), 2000, replace=False)
    print(f"pool={len(pool)}, queries={len(q_pos)}, professions={pool.prof.nunique()}")
    print(pool.prof.value_counts().to_string(), "\n")

    docs = [[(k, t) for k, t in parsed[i] if k != "title"] for i in idx]  # без заголовка
    texts = [strip_title(df.text[i]) for i in idx]

    WEIGHTS["flat"] = {"drop": 1.0}  # все блоки с весом 1 — «как есть»
    results = {}

    sm = SkillMatcher(dict_path)
    K = sm.vectorize(texts)
    S_skill = (K[q_pos] @ K.T).toarray()
    results["Словарь навыков v3 (косинус)"] = evaluate(S_skill, labels, companies, q_pos)
    covered = (K.getnnz(axis=1) > 0).mean()

    Wf, Cf = tm._vectorize(docs, "flat")
    S = (Wf[q_pos] @ Wf.T).toarray()
    results["TF-IDF весь текст, плоский"] = evaluate(S, labels, companies, q_pos)

    Wv, Cv = tm._vectorize(docs, "vacancy")
    S_w = (Wv[q_pos] @ Wv.T).toarray()
    results["+ веса смысловых блоков"] = evaluate(S_w, labels, companies, q_pos)
    S_c = (Cv[q_pos] @ Cv.T).toarray()
    S_wc = tm.alpha * S_w + (1 - tm.alpha) * S_c
    results["+ символьные n-граммы (alpha=0.7)"] = evaluate(S_wc, labels, companies, q_pos)
    results["Гибрид: 0.7 текст + 0.3 навыки"] = evaluate(0.7 * S_wc + 0.3 * S_skill, labels, companies, q_pos)

    res = pd.DataFrame(results).T.round(3)
    print(res.to_string())
    print(f"\nДоля вакансий, где словарь нашёл хоть один навык: {covered:.1%}")
    (ROOT / "reports").mkdir(exist_ok=True)
    res.to_csv(ROOT / "reports/eval_proxy.csv", encoding="utf-8-sig")


if __name__ == "__main__":
    main()
