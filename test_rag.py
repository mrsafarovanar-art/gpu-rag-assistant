import unittest

import pandas as pd

from rag import DATA, ROOT, configs, predict, retrieve, select_rows


class TestRetrieval(unittest.TestCase):
    def test_coverage(self):
        questions = pd.read_csv(DATA / "questions.csv", dtype={"evidence": str})
        self.assertEqual(len(questions), 52)
        for q in questions.itertuples():
            with self.subTest(qid=q.qid):
                docs = retrieve(q.question, configs["verified"])
                keys = {d.key for d in docs if q.field == "name" or q.field in d.fields}
                self.assertTrue(set(q.evidence.split()) <= keys)

    def test_filter(self):
        question = "Какие из RX 7900 XT, RX 7900 XTX и RX 7900 GRE имеют больше 16 ГБ?"
        docs = retrieve(question, configs["verified"])
        self.assertEqual({d.key for d in select_rows(question, docs)}, {"7900xt", "7900xtx"})

    def test_missing(self):
        self.assertEqual(predict("Сколько памяти у RTX 3090?", configs["verified"])["chunks"], [])

    def test_repeat(self):
        runs = pd.read_csv(ROOT / "results/all_predictions.csv")
        repeat = pd.read_csv(ROOT / "results/repeat_validation.csv")
        self.assertEqual(len(runs), 1040)
        final = runs.query("config == 'verified'")
        self.assertEqual(final.correct.sum(), 49)
        self.assertEqual(final.correct.tolist(), repeat.correct.tolist())
