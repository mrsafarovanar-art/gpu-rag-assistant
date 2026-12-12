"""Запуск кода из ноутбука без сервера Jupyter."""
import argparse
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", help="Вопрос о видеокартах")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    if os.getenv("RAG_MODEL"):
        os.environ["RAG_MODEL"] = str(Path(os.environ["RAG_MODEL"]).expanduser().resolve())
    os.chdir(root)
    from rag import configs, predict
    best = json.loads((root / "results/configs.json").read_text(encoding="utf-8"))["best"]
    print(json.dumps(predict(args.question, configs[best]), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
