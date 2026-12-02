"""Лемматизирует корпус вакансий и обучает TextMatcher.

python scripts/build.py <vacancies_ru.csv> [--with-synthetic]
Результат: data/parsed.joblib (разобранный корпус), models/text_matcher.joblib
"""
import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from textmatch.model import TextMatcher, parse  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--with-synthetic", action="store_true",
                    help="учитывать сгенерированные вакансии при обучении IDF (по умолчанию нет: они шаблонные)")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    (ROOT / "data").mkdir(exist_ok=True)
    (ROOT / "models").mkdir(exist_ok=True)

    t = time.time()
    with Pool(10) as pool:
        parsed = pool.map(parse, df.text.tolist(), chunksize=500)
    print(f"parsed {len(parsed)} docs in {time.time() - t:.0f}s")
    joblib.dump({"meta": df[["id", "source", "origin"]], "parsed": parsed}, ROOT / "data/parsed.joblib", compress=3)

    mask = df.source.eq("natural") | args.with_synthetic
    train = [p for p, m in zip(parsed, mask) if m]
    t = time.time()
    tm = TextMatcher().fit(train)
    print(f"fit on {len(train)} docs in {time.time() - t:.0f}s; "
          f"word vocab {len(tm.word.vocabulary_)}, char vocab {len(tm.char.vocabulary_)}")
    tm.save(ROOT / "models/text_matcher.joblib")


if __name__ == "__main__":
    main()
