from typing import Optional
from fastapi import Form
from typing import List
import io
import json
from pathlib import Path
import pandas as pd
from fastapi import FastAPI, UploadFile, File, Query, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from matchers import (
    MATCHERS,
    build_skill_extractor,
    extract_skills_fast,
    get_entity_text,
    extract_smart_title,
)

app = FastAPI(title="Skill Matcher API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

STATE = {
    "skills_dict": {},
    "extractor": (None, {}, {}),
    "vacancies": [],
    "parsed_resumes": [],
}

DEFAULT_DICT = Path(__file__).resolve().parents[2] / "analysis" / "skills_dict_v3.json"
if DEFAULT_DICT.exists():
    with open(DEFAULT_DICT, "r", encoding="utf-8") as f:
        raw = json.load(f)
        for item in raw:
            name = item.get("name") or item.get("skill")
            if name:
                STATE["skills_dict"][name] = item.get("aliases", [])
    STATE["extractor"] = build_skill_extractor(STATE["skills_dict"])


def parse_uploaded_file(file: UploadFile, nrows: int = None) -> list:
    content = file.file.read()
    ext = Path(file.filename).suffix.lower()
    if ext == ".csv":
        df = pd.read_csv(io.BytesIO(content), nrows=nrows)
        return df.to_dict(orient="records")
    elif ext == ".json":
        data = json.loads(content.decode("utf-8"))
        items = data if isinstance(data, list) else [data]
        return items[:nrows] if nrows else items
    else:
        raise HTTPException(status_code=400, detail="Поддерживаются только .csv и .json")


@app.get("/api/algorithms")
def get_algorithms():
    return [{"id": k, "label": v["label"]} for k, v in MATCHERS.items()]


def _parse_any_uploaded_files(files: List[UploadFile], kind: str, limit: int = 1000) -> list:
    items = []
    for uf in files:
        if not uf or not uf.filename:
            continue
        uf.file.seek(0)
        raw = uf.file.read()
        fname = uf.filename.lower()
        if fname.endswith(".csv"):
            df = pd.read_csv(io.BytesIO(raw)).head(limit)
            for idx, row in df.iterrows():
                rec = row.to_dict()
                rec.setdefault("id", f"{uf.filename}#{idx + 1}")
                items.append(rec)
        elif fname.endswith(".json"):
            data = json.loads(raw.decode("utf-8", errors="ignore"))
            records = data if isinstance(data, list) else [data]
            for idx, rec in enumerate(records[:limit]):
                if isinstance(rec, dict):
                    rec.setdefault("id", f"{uf.filename}#{idx + 1}")
                    items.append(rec)
                else:
                    items.append({"id": f"{uf.filename}#{idx + 1}", "text": str(rec)})
        else:
            txt = raw.decode("utf-8", errors="ignore").strip()
            if txt:
                first_line = next((l.strip() for l in txt.splitlines() if l.strip()), uf.filename)
                title = first_line[:75] if len(first_line) <= 75 else uf.filename
                items.append({
                    "id": uf.filename,
                    "title": title,
                    "text": txt,
                })
        if len(items) >= limit:
            break
    return items[:limit]


@app.post("/api/upload")
async def upload_data(
    vacancies_file: UploadFile = File(None),
    vacancies_files: List[UploadFile] = File(None),
    resumes_file: UploadFile = File(None),
    resumes_files: List[UploadFile] = File(None),
    skills_file: UploadFile = File(None),
    sample_limit: int = Query(1000, ge=10, le=50000),
):
    if skills_file and skills_file.filename:
        raw_skills = parse_uploaded_file(skills_file)
        parsed_dict = {}
        for item in raw_skills:
            name = item.get("name") or item.get("skill")
            if name:
                parsed_dict[name] = item.get("aliases", [])
        STATE["skills_dict"] = parsed_dict
        STATE["extractor"] = build_skill_extractor(parsed_dict)
        globals()["_LEMMA_COMPILED_CACHE"] = None

    all_vac_files = []
    if vacancies_files:
        all_vac_files.extend([f for f in vacancies_files if f and f.filename])
    if vacancies_file and vacancies_file.filename:
        all_vac_files.append(vacancies_file)

    if all_vac_files:
        STATE["vacancies"] = _parse_any_uploaded_files(all_vac_files, "vacancy", limit=500)

    all_res_files = []
    if resumes_files:
        all_res_files.extend([f for f in resumes_files if f and f.filename])
    if resumes_file and resumes_file.filename:
        all_res_files.append(resumes_file)

    if all_res_files:
        raw_resumes = _parse_any_uploaded_files(all_res_files, "resume", limit=sample_limit)
        extractor = STATE["extractor"]
        parsed = []
        for idx, res in enumerate(raw_resumes):
            raw_id = res.get("id", idx + 1)
            res_id = str(raw_id) if (raw_id is not None and str(raw_id) != "nan") else str(idx + 1)
            full_text = get_entity_text(res)
            title = res.get("title") or extract_smart_title(res, full_text, "Резюме", res_id)
            parsed.append({
                "resume_id": res_id,
                "title": title,
                "text": full_text,
                "skills": extract_skills_fast(full_text, extractor),
            })
        STATE["parsed_resumes"] = parsed

    STATE["ft_cache"] = {}

    vacancies_list = [
        {
            "index": idx,
            "title": v.get("title") or extract_smart_title(v, get_entity_text(v), "Вакансия", idx),
        }
        for idx, v in enumerate(STATE["vacancies"])
    ]
    return {
        "status": "ok",
        "vacancies_count": len(STATE["vacancies"]),
        "resumes_count": len(STATE["parsed_resumes"]),
        "skills_count": len(STATE["skills_dict"]),
        "vacancies_list": vacancies_list,
    }


# =====================================================================
# ПЕРЕОПРЕДЕЛЕНИЕ ДЛЯ СООТВЕТСТВИЯ ТЗ (ЛЕММАТИЗАЦИЯ + ФИКС. IDF + TIE-BREAK ОПЫТ)
# =====================================================================

# =====================================================================
# ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ TF-IDF ПО ТЗ (ЛЕММАТИЗАЦИЯ + ФИКС. IDF + ОПЫТ)
# =====================================================================
import re as _re
import math as _math
from datetime import datetime as _dt

try:
    import pymorphy3 as _pymorphy3
    _MORPH = _pymorphy3.MorphAnalyzer()
except Exception:
    _MORPH = None

_TOKEN_RE = _re.compile(r"[a-zа-яё0-9+#./-]+", _re.IGNORECASE)
_LEMMA_CACHE = {}

def _lemmatize_token(w: str) -> str:
    w = w.lower().strip(".,;:!?()[]\"'«»")
    if not w:
        return ""
    if w in _LEMMA_CACHE:
        return _LEMMA_CACHE[w]
    if _MORPH is None or not _re.search(r"[а-яё]", w):
        _LEMMA_CACHE[w] = w
        return w
    parsed = _MORPH.parse(w)
    res = parsed[0].normal_form if parsed else w
    _LEMMA_CACHE[w] = res
    return res

def normalize_and_lemmatize(text: str) -> str:
    if not text:
        return ""
    tokens = _TOKEN_RE.findall(text.lower())
    return " ".join(_lemmatize_token(t) for t in tokens if t)

_IDF_FILE = Path(__file__).resolve().parent / "skills_idf.json"
FIXED_SKILLS_IDF = {}
if _IDF_FILE.exists():
    try:
        FIXED_SKILLS_IDF = json.loads(_IDF_FILE.read_text(encoding="utf-8")).get("idf", {})
    except Exception:
        FIXED_SKILLS_IDF = {}

_LEMMA_COMPILED_CACHE = None

def _normalize_skills_container(skills_obj) -> dict:
    if isinstance(skills_obj, dict):
        out = {}
        for k, v in skills_obj.items():
            if isinstance(v, list):
                out[str(k)] = [str(x) for x in v]
            elif isinstance(v, dict):
                out[str(k)] = [str(x) for x in (v.get("aliases") or v.get("synonyms") or [])]
            else:
                out[str(k)] = [str(k)]
        return out
    if isinstance(skills_obj, list):
        out = {}
        for item in skills_obj:
            if isinstance(item, str):
                out[item] = [item]
            elif isinstance(item, dict):
                name = item.get("name") or item.get("skill") or item.get("canonical") or item.get("title")
                if name:
                    out[str(name)] = [str(x) for x in (item.get("aliases") or item.get("synonyms") or [])]
        return out
    return {}

def _build_lemma_compiled(skills_obj):
    global _LEMMA_COMPILED_CACHE
    if _LEMMA_COMPILED_CACHE is not None:
        return _LEMMA_COMPILED_CACHE
    skills_dict = _normalize_skills_container(skills_obj)
    form_to_canonicals = {}
    for canonical, aliases in skills_dict.items():
        for f in [canonical] + aliases:
            lf = normalize_and_lemmatize(str(f))
            if lf:
                form_to_canonicals.setdefault(lf, set()).add(canonical)
    sorted_forms = sorted(form_to_canonicals.keys(), key=len, reverse=True)
    if not sorted_forms:
        _LEMMA_COMPILED_CACHE = (None, {})
        return _LEMMA_COMPILED_CACHE
    big_rx = _re.compile(
        r"(?<![a-zа-яё0-9+#])(?:" + "|".join(_re.escape(lf) for lf in sorted_forms) + r")(?![a-zа-яё0-9+#])"
    )
    _LEMMA_COMPILED_CACHE = (big_rx, form_to_canonicals)
    return _LEMMA_COMPILED_CACHE

def extract_skills_lemmatized(text: str, skills_obj) -> set:
    if not text or not skills_obj:
        return set()
    big_rx, form_to_canonicals = _build_lemma_compiled(skills_obj)
    if big_rx is None:
        return set()
    lem_text = normalize_and_lemmatize(text)
    found = set()
    for m in big_rx.finditer(lem_text):
        found.update(form_to_canonicals.get(m.group(0), ()))
    return found

def extract_experience_years(text: str) -> float:
    if not text:
        return 0.0
    low = text.lower()
    if _re.search(r"(опыта\s+(коммерческой\s+)?работы\s+нет|без\s+опыта\s+работы|нет\s+опыта)", low):
        return 0.0
    curr_year = _dt.now().year
    ranges = _re.findall(r"(20\d{2}|19\d{2})\s*[–—-]\s*(20\d{2}|19\d{2}|н\.?\s*в\.?|настоящее\s+время|present|now)", low)
    total_years = 0.0
    for start_s, end_s in ranges:
        y1 = int(start_s)
        y2 = curr_year if not end_s.isdigit() else int(end_s)
        if 1990 <= y1 <= y2 <= curr_year + 1:
            total_years += max(0.5, float(y2 - y1))
    if total_years > 0:
        return round(total_years, 1)
    explicit = _re.findall(r"(?:опыт|стаж)[^\n.]{0,25}?(\d+(?:[.,]\d+)?)\s*(?:год|года|лет)", low)
    if explicit:
        return round(max(float(v.replace(",", ".")) for v in explicit), 1)
    return 0.0

def score_candidate_fixed_tfidf(vac_skills: set, res_skills: set, exp_years: float):
    if not vac_skills:
        return 0.0, 0.0, 0.0, [], []
    matched = sorted(list(vac_skills & res_skills))
    missing = sorted(list(vac_skills - res_skills))
    default_idf = _math.log((56564 + 1) / (250 + 1)) + 1.0
    denom = sum(FIXED_SKILLS_IDF.get(s, default_idf) for s in vac_skills)
    numer = sum(FIXED_SKILLS_IDF.get(s, default_idf) for s in matched)
    tfidf_score = (numer / denom) if denom > 0 else 0.0
    base_score = len(matched) / len(vac_skills)
    return round(tfidf_score, 6), round(base_score, 6), exp_years, matched, missing

def extract_skills_fast(text: str, extractor=None):
    skills_dict = STATE.get("skills_dict") or {}
    return sorted(list(extract_skills_lemmatized(text, skills_dict)))

class FixedTfidfSkillMatcher:
    def rank(self, vac_skills, parsed_resumes, all_skills=None, canonical_to_forms=None):
        vac_set = set(vac_skills or [])
        results = []
        for idx, res in enumerate(parsed_resumes):
            res_text = res.get("text", "")
            res_set = set(res.get("skills") or [])
            exp_years = res.get("experience_years")
            if exp_years is None:
                exp_years = extract_experience_years(res_text)
                res["experience_years"] = exp_years

            tfidf_val, base_val, exp_y, matched, missing = score_candidate_fixed_tfidf(
                vac_set, res_set, exp_years
            )
            score_pct = round(tfidf_val * 100.0, 1)
            base_pct = round(base_val * 100.0, 1)

            # Подсветка совпавших форм в тексте
            highlight_terms = []
            for m in matched:
                highlight_terms.append(m)
                if canonical_to_forms and m in canonical_to_forms:
                    highlight_terms.extend(canonical_to_forms[m])

            results.append({
                "resume_id": res.get("resume_id", f"res_{idx}"),
                "title": res.get("title", f"Кандидат {idx + 1}"),
                "text": res_text,
                "score": score_pct,
                "base_score": base_pct,
                "experience_years": exp_y,
                "matched_skills": matched,
                "missing_skills": missing,
                "matched_count": len(matched),
                "total_candidate_skills": len(res_set),
                "highlight_terms": list(dict.fromkeys(highlight_terms)),
            })

        # Сортировка по ТЗ: 1) Score по убыванию, 2) Опыт (лет) по убыванию, 3) Число совпадений
        results.sort(
            key=lambda x: (x["score"], x["experience_years"], x["matched_count"]),
            reverse=True,
        )
        return results

if "MATCHERS" in globals() and "tfidf" in MATCHERS:
    MATCHERS["tfidf"]["engine"] = FixedTfidfSkillMatcher()


@app.get("/api/match")
def match_candidates(
    algorithm: str = Query("tfidf"),
    vacancy_idx: int = Query(0, ge=0),
    min_score: float = Query(0.0, ge=0.0, le=100.0),
    page: int = Query(1, ge=1),
    page_size: int = Query(10, ge=1, le=100),
):
    if not STATE["vacancies"] or not STATE["parsed_resumes"]:
        raise HTTPException(status_code=400, detail="Сначала загрузите файлы вакансий и резюме.")
    if algorithm not in MATCHERS:
        raise HTTPException(status_code=400, detail=f"Неизвестный алгоритм: {algorithm}")

    safe_idx = min(vacancy_idx, len(STATE["vacancies"]) - 1)
    vacancy = STATE["vacancies"][safe_idx]
    vac_text = get_entity_text(vacancy)
    vac_title = extract_smart_title(vacancy, vac_text, "Вакансия", safe_idx)
    vac_skills = extract_skills_fast(vac_text, STATE["extractor"])

    engine = MATCHERS[algorithm]["engine"]
    canonical_to_forms = STATE["extractor"][2] if len(STATE["extractor"]) > 2 else {}
    all_ranked = engine.rank(vac_skills, STATE["parsed_resumes"], list(STATE["skills_dict"].keys()), canonical_to_forms)

    filtered = [r for r in all_ranked if r["score"] >= min_score]
    total_filtered = len(filtered)
    total_pages = max(1, (total_filtered + page_size - 1) // page_size)
    start = (page - 1) * page_size
    items = filtered[start : start + page_size]

    return {
        "vacancy": {
            "index": safe_idx,
            "title": vac_title,
            "text": vac_text,
            "skills": sorted(list(vac_skills)),
        },
        "total": total_filtered,
        "page": page,
        "page_size": page_size,
        "total_pages": total_pages,
        "meta": {
            "total_resumes": len(all_ranked),
            "filtered_count": total_filtered,
            "page": page,
            "page_size": page_size,
            "total_pages": total_pages,
        },
        "items": items,
    }

# =====================================================================

# =====================================================================
# ИНТЕГРАЦИЯ ВТОРОГО АЛГОРИТМА (t1-scoring: rank_candidates)
# =====================================================================
import sys
from pathlib import Path

WEB_APP_DIR = Path(__file__).resolve().parents[1]
for candidate_name in ("t1-scoring", "t1_scoring"):
    candidate_path = WEB_APP_DIR / candidate_name
    if candidate_path.exists():
        if str(candidate_path) not in sys.path:
            sys.path.insert(0, str(candidate_path))
        FULLTEXT_DIR = candidate_path
        break
else:
    FULLTEXT_DIR = None

FULLTEXT_STATE = {
    "tm": None,
    "sm": None,
}


def get_fulltext_engines():
    if FULLTEXT_STATE["tm"] is not None and FULLTEXT_STATE["sm"] is not None:
        return FULLTEXT_STATE["tm"], FULLTEXT_STATE["sm"]
    if FULLTEXT_DIR is None:
        raise HTTPException(status_code=500, detail="Папка t1-scoring не найдена в директории web_app")
    try:
        from textmatch.model import TextMatcher
        from textmatch.skills import SkillMatcher

        model_path = FULLTEXT_DIR / "models" / "text_matcher.joblib"
        if not model_path.exists():
            raise FileNotFoundError(f"Файл модели не найден: {model_path}")

        FULLTEXT_STATE["tm"] = TextMatcher.load(str(model_path))

        skills_candidates = [
            FULLTEXT_DIR / "skills_dict_v3.json",
            Path(__file__).resolve().parent / "skills_dict_v3.json",
            WEB_APP_DIR.parent / "skills_dict_v3.json",
        ]
        for sp in skills_candidates:
            if sp.exists():
                FULLTEXT_STATE["sm"] = SkillMatcher(str(sp))
                break

        if FULLTEXT_STATE["sm"] is None:
            raise FileNotFoundError("Файл skills_dict_v3.json не найден для SkillMatcher")

        return FULLTEXT_STATE["tm"], FULLTEXT_STATE["sm"]
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ошибка инициализации textmatch: {e}")


@app.post("/api/fulltext-match")
async def run_fulltext_match(
    vacancy_text: str = Form(""),
    vacancy_file: Optional[UploadFile] = File(None),
    resume_files: List[UploadFile] = File(...),
):
    from textmatch.scoring import rank_candidates

    tm, sm = get_fulltext_engines()

    vac_content = vacancy_text.strip()
    if vacancy_file and vacancy_file.filename:
        raw_vac = await vacancy_file.read()
        vac_content = raw_vac.decode("utf-8", errors="ignore").strip()

    if not vac_content:
        raise HTTPException(status_code=400, detail="Введите текст вакансии или загрузите файл вакансии.")

    parsed_items = []
    for rf in resume_files:
        if not rf.filename:
            continue
        raw = await rf.read()
        fname = rf.filename.lower()

        if fname.endswith(".csv"):
            df = pd.read_csv(io.BytesIO(raw)).head(200)
            for idx, row in df.iterrows():
                rec = row.to_dict()
                txt = get_entity_text(rec)
                if txt:
                    parsed_items.append({
                        "id": str(rec.get("id", f"{rf.filename}#{idx}")),
                        "title": extract_smart_title(rec, txt, "Резюме", idx),
                        "text": txt,
                    })
        elif fname.endswith(".json"):
            data = json.loads(raw.decode("utf-8", errors="ignore"))
            records = data if isinstance(data, list) else [data]
            for idx, rec in enumerate(records[:200]):
                txt = get_entity_text(rec) if isinstance(rec, dict) else str(rec)
                if txt:
                    parsed_items.append({
                        "id": str(rec.get("id", f"{rf.filename}#{idx}") if isinstance(rec, dict) else idx),
                        "title": extract_smart_title(rec if isinstance(rec, dict) else {}, txt, "Резюме", idx),
                        "text": txt,
                    })
        else:
            txt = raw.decode("utf-8", errors="ignore").strip()
            if txt:
                first_line = next((l.strip() for l in txt.splitlines() if l.strip()), rf.filename)
                parsed_items.append({
                    "id": rf.filename,
                    "title": first_line[:65] if len(first_line) <= 65 else rf.filename,
                    "text": txt,
                })

    if not parsed_items:
        raise HTTPException(status_code=400, detail="Не удалось извлечь текст ни из одного загруженного резюме.")

    texts = [item["text"] for item in parsed_items]
    ranked_rows = rank_candidates(vac_content, texts, tm, sm)

    results = []
    for row in ranked_rows:
        idx = row["index"]
        item = parsed_items[idx]
        details = row.get("experience_details", {})

        exp_terms = tm.explain(vac_content, item["text"], top=8)
        matched_list = [
            {"term": term, "weight": round(float(w), 4)}
            for term, w in exp_terms.get("matched", [])
        ]
        missing_list = list(exp_terms.get("missing", []))

        results.append({
            "resume_id": item["id"],
            "title": item["title"],
            "text": item["text"],
            "total_score": round(float(row["total"]), 3),
            "skill_score": round(float(row["skills"]), 3),
            "text_score": round(float(row["text"]), 3),
            "exp_score": round(float(row["experience"]), 3),
            "exp_status": details.get("status", "not_found"),
            "relevant_episodes": [
                {"score": round(float(ep["score"]), 3), "text": ep["text"]}
                for ep in details.get("relevant", [])
            ],
            "irrelevant_episodes": [
                {"score": round(float(ep["score"]), 3), "text": ep["text"]}
                for ep in details.get("irrelevant", [])
            ],
            "matched_terms": matched_list,
            "missing_terms": missing_list,
            "highlight_terms": [m["term"] for m in matched_list],
        })

    vac_first_line = next((l.strip() for l in vac_content.splitlines() if l.strip()), "Целевая вакансия")
    vac_skills = []
    if hasattr(sm, "extract"):
        raw_ids = sorted(list(sm.extract(vac_content)))
        # Пробуем перевести числовые ID в названия навыков из атрибутов SkillMatcher
        id_to_name = None
        for attr in ("id_to_skill", "idx_to_skill", "skills", "names", "vocab_inv"):
            val = getattr(sm, attr, None)
            if isinstance(val, dict):
                id_to_name = val
                break
            elif isinstance(val, (list, tuple)) and len(val) > (raw_ids[-1] if raw_ids else 0):
                id_to_name = {i: str(v) for i, v in enumerate(val)}
                break
        if id_to_name:
            vac_skills = [str(id_to_name.get(i, i)) for i in raw_ids]
        elif "extract_skills_from_text" in globals() and "STATE" in globals() and STATE.get("skills"):
            vac_skills = sorted(list(extract_skills_from_text(vac_content, STATE["skills"])))
        else:
            skills_file = FULLTEXT_DIR / "skills_dict_v3.json"
            if skills_file.exists():
                s_data = json.loads(skills_file.read_text(encoding="utf-8"))
                s_keys = list(s_data.keys()) if isinstance(s_data, dict) else list(s_data)
                vac_skills = [str(s_keys[i]) if isinstance(i, int) and i < len(s_keys) else str(i) for i in raw_ids]

    return {
        "total": len(results),
        "has_skills_model": True,
        "vacancy": {
            "title": vac_first_line[:85],
            "text": vac_content,
            "skills": vac_skills,
        },
        "items": results,
    }


@app.get("/api/fulltext-match-state")
def run_fulltext_match_from_state(
    vacancy_idx: int = Query(0, ge=0),
    min_score: float = Query(0.0, ge=0.0, le=100.0),
    page: int = Query(1, ge=1),
    page_size: int = Query(10, ge=1, le=100),
):
    from textmatch.scoring import rank_candidates

    if not STATE.get("vacancies") or not STATE.get("parsed_resumes"):
        raise HTTPException(status_code=400, detail="Сначала загрузите файлы вакансий и резюме.")
    if vacancy_idx >= len(STATE["vacancies"]):
        raise HTTPException(status_code=400, detail="Некорректный индекс вакансии.")

    tm, sm = get_fulltext_engines()
    vac_obj = STATE["vacancies"][vacancy_idx]
    vac_content = get_entity_text(vac_obj)
    vac_title = vac_obj.get("title") or extract_smart_title(vac_obj, vac_content, "Вакансия", vacancy_idx)

    cache = STATE.setdefault("ft_cache", {})
    if vacancy_idx not in cache:
        resumes = STATE["parsed_resumes"]
        texts = [r["text"] for r in resumes]
        ranked_rows = rank_candidates(vac_content, texts, tm, sm)

        all_results = []
        for row in ranked_rows:
            idx = row["index"]
            item = resumes[idx]
            details = row.get("experience_details", {})

            all_results.append({
                "resume_id": item["resume_id"],
                "title": item["title"],
                "text": item["text"],
                "total_score": round(float(row["total"]), 3),
                "total_pct": round(float(row["total"]) * 100.0, 2),
                "skill_score": round(float(row["skills"]), 3),
                "text_score": round(float(row["text"]), 3),
                "exp_score": round(float(row["experience"]), 3),
                "exp_status": details.get("status", "not_found"),
                "relevant_episodes": [
                    {"score": round(float(ep["score"]), 3), "text": ep["text"]}
                    for ep in details.get("relevant", [])
                ],
                "irrelevant_episodes": [
                    {"score": round(float(ep["score"]), 3), "text": ep["text"]}
                    for ep in details.get("irrelevant", [])
                ],
                "matched_terms": None,
                "missing_terms": None,
                "highlight_terms": None,
            })

        vac_skills = sorted(list(extract_skills_fast(vac_content, STATE["extractor"]))) if STATE.get("extractor") else []
        cache[vacancy_idx] = {
            "vacancy": {
                "index": vacancy_idx,
                "title": vac_title,
                "text": vac_content,
                "skills": vac_skills,
            },
            "all_items": all_results,
        }

    cached = cache[vacancy_idx]
    filtered = [r for r in cached["all_items"] if r["total_pct"] >= min_score]
    total = len(filtered)
    total_pages = max(1, (total + page_size - 1) // page_size)
    safe_page = min(page, total_pages)
    start = (safe_page - 1) * page_size
    page_items = filtered[start : start + page_size]

    # Считаем объяснение терминов (tm.explain) лениво только для 10 карточек текущей страницы
    for r in page_items:
        if r["matched_terms"] is None:
            exp_terms = tm.explain(vac_content, r["text"], top=8)
            matched_list = [
                {"term": term, "weight": round(float(w), 4)}
                for term, w in exp_terms.get("matched", [])
            ]
            r["matched_terms"] = matched_list
            r["missing_terms"] = list(exp_terms.get("missing", []))
            r["highlight_terms"] = [m["term"] for m in matched_list]

    return {
        "total": total,
        "page": safe_page,
        "page_size": page_size,
        "total_pages": total_pages,
        "vacancy": cached["vacancy"],
        "items": page_items,
    }
