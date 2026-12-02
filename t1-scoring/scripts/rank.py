"""Ранжирование резюме под вакансию с объяснением.

python scripts/rank.py <vacancy.txt> <папка_с_резюме> [--skills skills_dict_v3.json]
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")
from textmatch.model import TextMatcher  # noqa: E402
from textmatch.skills import SkillMatcher  # noqa: E402
from textmatch.scoring import rank_candidates


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("vacancy")
    ap.add_argument("resumes_dir")
    ap.add_argument("--skills", required=True, help="словарь навыков для оценки кандидатов")
    args = ap.parse_args()

    tm = TextMatcher.load(ROOT / "models/text_matcher.joblib")
    vacancy = Path(args.vacancy).read_text(encoding="utf-8")
    files = sorted(Path(args.resumes_dir).glob("*.txt"))
    resumes = [f.read_text(encoding="utf-8") for f in files]

    results = rank_candidates(vacancy, resumes, tm, SkillMatcher(args.skills))
    order = [row["index"] for row in results]
    print(f"{'#':>2}  {'итог':>6} {'навыки':>6} {'текст':>6} {'опыт':>6}  резюме")
    for rank, row in enumerate(results, 1):
        i = row["index"]
        print(f"{rank:>2}  {row['total']:.3f}  {row['skills']:.3f}  {row['text']:.3f}  {row['experience']:.3f}  {files[i].name}")
        details = row["experience_details"]
        if details["status"] == "not_found":
            print("  Опыт не найден в поддерживаемом разделе; оценка 0.")
        for key, label in (("relevant", "Релевантный опыт"), ("irrelevant", "Нерелевантный опыт")):
            for episode in details[key]:
                print(f"  {label} ({episode['score']:.3f}): {episode['text']}")

    print("\nПочему так (по word-каналу):")
    for i in order:
        ex = tm.explain(vacancy, resumes[i], top=8)
        print(f"\n— {files[i].name}")
        print("  совпало:  ", ", ".join(t for t, _ in ex["matched"]))
        print("  не нашли: ", ", ".join(ex["missing"]))


if __name__ == "__main__":
    main()
