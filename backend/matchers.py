from collections import defaultdict
import math
import re
from abc import ABC, abstractmethod
import pandas as pd


def build_skill_extractor(skills_dict: dict):
    """Собирает единое регулярное выражение и карту синонимов для навыков."""
    alias_to_canonical = {}
    canonical_to_forms = defaultdict(set)

    for canonical_skill, aliases in skills_dict.items():
        all_forms = [canonical_skill] + (aliases if isinstance(aliases, list) else [str(aliases)])
        for form in all_forms:
            clean = str(form).strip().lower()
            if clean:
                alias_to_canonical[clean] = canonical_skill
                canonical_to_forms[canonical_skill].add(str(form).strip())

    if not alias_to_canonical:
        return None, {}, {}

    sorted_aliases = sorted(alias_to_canonical.keys(), key=len, reverse=True)
    escaped = [re.escape(a) for a in sorted_aliases]
    master_pattern = re.compile(
        r"(?<![a-zа-яё0-9_+#])(?:" + "|".join(escaped) + r")(?![a-zа-яё0-9_+#])",
        re.IGNORECASE,
    )
    return master_pattern, alias_to_canonical, dict(canonical_to_forms)


def extract_skills_fast(text: str, extractor_tuple: tuple) -> set:
    master_pattern, alias_to_canonical = extractor_tuple[0], extractor_tuple[1]
    if not text or not master_pattern:
        return set()
    found = set()
    for match in master_pattern.finditer(str(text).lower()):
        canonical = alias_to_canonical.get(match.group(0).lower())
        if canonical:
            found.add(canonical)
    return found


def get_entity_text(entity: dict) -> str:
    fields = ["text", "title", "position", "skills_raw", "skills", "description", "duties", "requirements"]
    parts = [str(entity[f]) for f in fields if f in entity and pd.notna(entity[f])]
    full = "\n".join(parts).strip()
    if not full:
        parts = [f"{k}: {v}" for k, v in entity.items() if pd.notna(v) and str(v).strip()]
        full = "\n".join(parts).strip()
    return full


TITLE_REGEX = re.compile(
    r"(?:^|\n)\s*(?:желаемая\s+должность|должность|позиция|вакансия|специализация|профессия|job\s*title|position|role|title)\s*[:\-—]\s*([^\n]+)",
    re.IGNORECASE,
)


def extract_smart_title(entity: dict, full_text: str, prefix: str, fallback_id) -> str:
    for key in ("title", "position", "name", "job_title", "vacancy_name", "desired_position"):
        if entity.get(key) and pd.notna(entity[key]):
            val = str(entity[key]).strip()
            if val:
                return val[:65] + ("..." if len(val) > 65 else "")

    if full_text:
        m = TITLE_REGEX.search(full_text)
        if m:
            extracted = m.group(1).strip().strip('"\'«»')
            if extracted:
                return extracted[:65] + ("..." if len(extracted) > 65 else "")

        first_line = next((line.strip() for line in full_text.splitlines() if line.strip()), "")
        if first_line and len(first_line) <= 65:
            return first_line

    return f"{prefix} #{fallback_id}"


class BaseMatcher(ABC):
    @abstractmethod
    def rank(self, vac_skills: set, parsed_resumes: list, all_skill_names: list, canonical_to_forms: dict = None) -> list:
        pass


class TfidfSkillMatcher(BaseMatcher):
    def rank(self, vac_skills: set, parsed_resumes: list, all_skill_names: list, canonical_to_forms: dict = None) -> list:
        canonical_to_forms = canonical_to_forms or {}
        N = len(parsed_resumes)
        doc_freq = defaultdict(int)
        for item in parsed_resumes:
            for s in item["skills"]:
                doc_freq[s] += 1

        idf = {s: math.log((N + 1) / (doc_freq[s] + 1)) + 1.0 for s in all_skill_names}
        max_vac_weight = sum(idf.get(s, 1.0) for s in vac_skills)
        results = []

        for item in parsed_resumes:
            r_skills = item["skills"]
            matched = vac_skills.intersection(r_skills)
            missing = vac_skills - r_skills
            matched_weight = sum(idf.get(s, 1.0) for s in matched)

            score = (matched_weight / max_vac_weight * 100) if max_vac_weight > 0 else 0.0
            base_score = (len(matched) / len(vac_skills) * 100) if vac_skills else 0.0

            highlight_terms = set()
            for s in matched:
                highlight_terms.add(s)
                highlight_terms.update(canonical_to_forms.get(s, []))

            results.append({
                "resume_id": item["resume_id"],
                "title": item["title"],
                "text": item["text"],
                "score": round(score, 1),
                "base_score": round(base_score, 1),
                "matched_skills": sorted(list(matched)),
                "missing_skills": sorted(list(missing)),
                "highlight_terms": sorted(list(highlight_terms), key=len, reverse=True),
                "all_skills": sorted(list(r_skills)),
            })

        results.sort(key=lambda x: (x["score"], len(x["matched_skills"])), reverse=True)
        return results


class SimpleOverlapMatcher(BaseMatcher):
    def rank(self, vac_skills: set, parsed_resumes: list, all_skill_names: list, canonical_to_forms: dict = None) -> list:
        canonical_to_forms = canonical_to_forms or {}
        results = []
        for item in parsed_resumes:
            r_skills = item["skills"]
            matched = vac_skills.intersection(r_skills)
            missing = vac_skills - r_skills
            score = (len(matched) / len(vac_skills) * 100) if vac_skills else 0.0

            highlight_terms = set()
            for s in matched:
                highlight_terms.add(s)
                highlight_terms.update(canonical_to_forms.get(s, []))

            results.append({
                "resume_id": item["resume_id"],
                "title": item["title"],
                "text": item["text"],
                "score": round(score, 1),
                "base_score": round(score, 1),
                "matched_skills": sorted(list(matched)),
                "missing_skills": sorted(list(missing)),
                "highlight_terms": sorted(list(highlight_terms), key=len, reverse=True),
                "all_skills": sorted(list(r_skills)),
            })

        results.sort(key=lambda x: x["score"], reverse=True)
        return results


MATCHERS = {
    "tfidf": {"label": "TF-IDF по словарю навыков", "engine": TfidfSkillMatcher()},
    "overlap": {"label": "Второй алгоритм", "engine": SimpleOverlapMatcher()},
}
