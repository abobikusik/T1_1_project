"""Candidate ranking by an equal-weight mean of three signals."""
from .experience import ExperienceMatcher


def rank_candidates(vacancy, resumes, text_matcher, skill_matcher):
    if not resumes:
        return []
    text_scores = dict(text_matcher.rank(vacancy, resumes))
    skills = (skill_matcher.vectorize([vacancy]) @ skill_matcher.vectorize(resumes).T).toarray()[0]
    matcher = ExperienceMatcher(text_matcher)
    results = []
    for i, resume in enumerate(resumes):
        experience = matcher.evaluate(vacancy, resume)
        scores = {"skills": float(skills[i]), "text": text_scores[i], "experience": experience["score"]}
        results.append({"index": i, **scores, "total": sum(scores.values()) / 3,
                        "experience_details": experience})
    return sorted(results, key=lambda row: row["total"], reverse=True)
