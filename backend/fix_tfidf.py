import re
import json
import math
from pathlib import Path
from datetime import datetime

# 1. Инициализируем pymorphy3 для лемматизации
try:
    import pymorphy3
    MORPH = pymorphy3.MorphAnalyzer()
except Exception:
    MORPH = None

TOKEN_RE = re.compile(r"[a-zа-яё0-9+#./-]+", re.IGNORECASE)
_LEMMA_CACHE = {}

def lemmatize_word(w: str) -> str:
    w = w.lower().strip(".,;:!?()[]\"'«»")
    if not w:
        return ""
    if w in _LEMMA_CACHE:
        return _LEMMA_CACHE[w]
    # Технические токены с символами и латиницу не искажаем
    if MORPH is None or not re.search(r"[а-яё]", w):
        _LEMMA_CACHE[w] = w
        return w
    parsed = MORPH.parse(w)
    lemma = parsed[0].normal_form if parsed else w
    _LEMMA_CACHE[w] = lemma
    return lemma

def lemmatize_text(text: str) -> str:
    if not text:
        return ""
    tokens = TOKEN_RE.findall(text.lower())
    lemmas = [lemmatize_word(t) for t in tokens]
    return " ".join(l for l in lemmas if l)

# 2. Фиксируем эталонный IDF в файле skills_idf.json один раз
BASE_DIR = Path(__file__).resolve().parent
WEB_APP_DIR = BASE_DIR.parent

skills_path = None
for cand in [
    BASE_DIR / "skills_dict_v3.json",
    WEB_APP_DIR / "t1-scoring" / "skills_dict_v3.json",
    WEB_APP_DIR.parent / "skills_dict_v3.json",
]:
    if cand.exists():
        skills_path = cand
        break

assert skills_path is not None, "Не найден файл skills_dict_v3.json"
raw_skills = json.loads(skills_path.read_text(encoding="utf-8"))

# Проверяем, есть ли готовый референс-корпус в text_matcher.joblib
idf_out_path = BASE_DIR / "skills_idf.json"
tm_path = WEB_APP_DIR / "t1-scoring" / "models" / "text_matcher.joblib"

ref_N = 56564
word_df_map = {}
word_vocab = {}

if tm_path.exists():
    try:
        import joblib
        tm_obj = joblib.load(str(tm_path))
        vec = getattr(tm_obj, "word_vec", None) or getattr(tm_obj, "vectorizer", None)
        if vec is not None and hasattr(vec, "vocabulary_") and hasattr(vec, "idf_"):
            word_vocab = vec.vocabulary_
            idf_arr = vec.idf_
            # Восстанавливаем df из sklearn idf: idf = ln((N+1)/(df+1)) + 1
            for term, idx in word_vocab.items():
                idf_val = float(idf_arr[idx])
                df_est = max(0.0, (ref_N + 1.0) / math.exp(idf_val - 1.0) - 1.0)
                word_df_map[term] = df_est
            print(f"Извлечена статистика эталонного корпуса из {tm_path.name} (N={ref_N})")
    except Exception as e:
        print(f"Не удалось прочитать joblib ({e}), используем базовый эталонный корпус.")

# Строим и сохраняем фиксированный словарь IDF для всех навыков
fixed_idf = {}
for skill_name, aliases in raw_skills.items():
    alias_list = aliases if isinstance(aliases, list) else [skill_name]
    all_forms = [skill_name] + [str(a) for a in alias_list]
    df_candidates = []
    for form in all_forms:
        lem_form = lemmatize_text(form)
        if lem_form in word_df_map:
            df_candidates.append(word_df_map[lem_form])
    if df_candidates:
        df_val = max(df_candidates)
    else:
        # Детерминированная эталонная оценка частоты для навыков вне n-грамм word_vec
        df_val = 250.0
    idf_val = math.log((ref_N + 1.0) / (df_val + 1.0)) + 1.0
    fixed_idf[skill_name] = round(idf_val, 6)

idf_payload = {
    "reference_corpus_size": ref_N,
    "source": str(tm_path.name) if word_df_map else "static_reference_v1",
    "idf": fixed_idf,
}
idf_out_path.write_text(json.dumps(idf_payload, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"Эталонный файл весов сохранён: {idf_out_path} ({len(fixed_idf)} навыков)")
