import unittest
import numpy as np
from scipy import sparse

from textmatch.experience import ExperienceMatcher, extract_experience
from textmatch.scoring import rank_candidates


class TextModel:
    def rank(self, vacancy, resumes):
        return [(0, 0.9), (1, 0.6)]

    def vectorize(self, texts, role):
        return texts

    def similarity(self, vacancy, episodes):
        return np.array([[0.6 if "Python" in e else 0.05 for e in episodes]])


class Skills:
    def vectorize(self, texts):
        return sparse.csr_matrix([[1.0]] if len(texts) == 1 else [[0.3], [0.9]])


class ScoringTests(unittest.TestCase):
    def test_sections_and_job_boundaries(self):
        episodes = extract_experience("Опыт работы\n2020–2022 — A\nPython\n2022–2024 — B\nПродажи\nОбразование: курс\nНавыки: Python")
        self.assertEqual(len(episodes), 2)
        self.assertNotIn("курс", " ".join(episodes))

    def test_no_evidence(self):
        for text in ("", "Навыки: Python", "Опыт работы: нет опыта"):
            self.assertEqual(ExperienceMatcher(TextModel()).evaluate("Python", text)["status"], "not_found")

    def test_mixed_experience(self):
        result = ExperienceMatcher(TextModel()).evaluate("Python", "Опыт работы:\n2020–2022 A\nPython\n2022–2024 B\nПродажи")
        self.assertAlmostEqual(result["score"], 0.6)
        self.assertEqual(len(result["relevant"]), 1)
        self.assertEqual(len(result["irrelevant"]), 1)

    def test_ranking_uses_three_equal_weights(self):
        rows = rank_candidates("Python", ["Навыки: Python", "Опыт работы: Python"], TextModel(), Skills())
        self.assertEqual(rows[0]["index"], 1)
        self.assertAlmostEqual(rows[0]["total"], 0.7)
        self.assertAlmostEqual(rows[1]["total"], 0.4)
        self.assertEqual(rank_candidates("Python", [], TextModel(), Skills()), [])


if __name__ == "__main__":
    unittest.main()
