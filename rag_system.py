"""A complete FAISS-backed RAG example for semiconductor wafer data."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Sequence

import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer


REQUIRED_COLUMNS = {
    "wafer_id", "temperature_c", "pressure_torr", "gas_flow_sccm",
    "etch_rate_nm_min", "process_step", "defect_label",
}
DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def format_value(value: Any) -> str:
    if pd.isna(value):
        return "Unknown"
    if isinstance(value, (float, np.floating)):
        return f"{value:.4f}".rstrip("0").rstrip(".")
    return str(value)


def row_to_text(row: pd.Series) -> str:
    """Convert a row into a retrieval-friendly natural-language description."""
    defect = "Defective" if str(row["defect_label"]).strip().lower() in {"1", "true", "yes"} else "Non-defective"
    text = (
        f"The wafer ID is {format_value(row['wafer_id'])}, in the {format_value(row['process_step'])} process step, "
        f"the temperature is {format_value(row['temperature_c'])}°C, the pressure is {format_value(row['pressure_torr'])} Torr, "
        f"the gas flow is {format_value(row['gas_flow_sccm'])} sccm, the etch rate is "
        f"{format_value(row['etch_rate_nm_min'])} nm/min, and the wafer is finally labeled as {defect}."
    )
    optional_fields = {"voltage_v": "Voltage", "current_ma": "Current"}
    extras = [f"{label} is {format_value(row[column])}" for column, label in optional_fields.items()
              if column in row.index and not pd.isna(row[column])]
    return text[:-1] + ", " + ", ".join(extras) + "." if extras else text


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class WaferRAG:
    """Responsible for building, persisting, loading, and querying wafer data indexes."""

    def __init__(self, csv_path: str | Path, index_dir: str | Path = "rag_index",
                 model_name: str = DEFAULT_MODEL):
        self.csv_path = Path(csv_path)
        self.index_dir = Path(index_dir)
        self.model_name = model_name
        self.index: faiss.Index | None = None
        self.records: list[dict[str, Any]] = []
        self.model: SentenceTransformer | None = None

    @property
    def index_path(self) -> Path:
        return self.index_dir / "wafer.faiss"

    @property
    def metadata_path(self) -> Path:
        return self.index_dir / "metadata.json"

    def _get_model(self) -> SentenceTransformer:
        if self.model is None:
            self.model = SentenceTransformer(self.model_name)
        return self.model

    def build(self) -> None:
        """Read the CSV, generate embeddings, and save the FAISS index and metadata."""
        if not self.csv_path.is_file():
            raise FileNotFoundError(f"CSV file not found: {self.csv_path}")
        try:
            dataframe = pd.read_csv(self.csv_path)
        except Exception as exc:
            raise ValueError(f"Failed to read CSV: {exc}") from exc
        missing = REQUIRED_COLUMNS - set(dataframe.columns)
        if missing:
            raise ValueError(f"CSV is missing required columns: {', '.join(sorted(missing))}")
        if dataframe.empty:
            raise ValueError("CSV does not contain any data rows")

        texts = [row_to_text(row) for _, row in dataframe.iterrows()]
        embeddings = self._get_model().encode(
            texts, convert_to_numpy=True, show_progress_bar=True,
            normalize_embeddings=True,
        ).astype("float32")
        self.index = faiss.IndexFlatIP(embeddings.shape[1])
        self.index.add(embeddings)
        self.records = [
            {"text": text, "row": {key: (None if pd.isna(value) else value) for key, value in row.items()}}
            for text, (_, row) in zip(texts, dataframe.iterrows())
        ]
        self.index_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(self.index_path))
        self.metadata_path.write_text(json.dumps({
            "model_name": self.model_name,
            "csv_sha256": file_sha256(self.csv_path),
            "records": self.records,
        }, ensure_ascii=False), encoding="utf-8")

    def load(self) -> None:
        """Load the previously saved index and metadata."""
        if not self.index_path.is_file() or not self.metadata_path.is_file():
            raise FileNotFoundError("Index files are incomplete; please run --build first")
        try:
            metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))
            self.index = faiss.read_index(str(self.index_path))
            self.records = metadata["records"]
        except (OSError, ValueError, KeyError, RuntimeError) as exc:
            raise ValueError(f"Failed to load index; it may need to be rebuilt: {exc}") from exc
        if self.index.ntotal != len(self.records):
            raise ValueError("FAISS index and metadata record counts do not match; please rebuild")
        saved_model = metadata.get("model_name")
        if saved_model and saved_model != self.model_name:
            raise ValueError(f"The index was built with model {saved_model}, but the current model is {self.model_name}")

    def search(self, question: str, top_k: int = 5) -> list[dict[str, Any]]:
        if not question or not question.strip():
            raise ValueError("Question cannot be empty")
        if self.index is None:
            raise RuntimeError("Index has not been loaded or built yet")
        top_k = max(1, min(int(top_k), self.index.ntotal))
        query_vector = self._get_model().encode(
            [question], convert_to_numpy=True, normalize_embeddings=True,
        ).astype("float32")
        scores, positions = self.index.search(query_vector, top_k)
        return [{"score": float(score), **self.records[int(position)]}
                for score, position in zip(scores[0], positions[0]) if position >= 0]

    def retrieve(self, question: str, top_k: int = 5) -> list[dict[str, Any]]:
        """Retrieve the Top-K most relevant records for the question."""
        return self.search(question, top_k)

    @staticmethod
    def mock_generate(question: str, results: Sequence[dict[str, Any]]) -> str:
        return f"[Mock answer] Based on the {len(results)} retrieved relevant records, the system analyzed..."

    @staticmethod
    def openai_generate(question: str, results: Sequence[dict[str, Any]],
                        model: str = "gpt-4o-mini") -> str:
        """OpenAI-compatible interface; lazy import keeps mock mode offline."""
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError("Please install openai before using OpenAI mode: pip install openai") from exc
        if not os.getenv("OPENAI_API_KEY"):
            raise RuntimeError("Please set OPENAI_API_KEY before using OpenAI mode")
        client = OpenAI()
        context = "\n".join(f"similarity={item['score']:.4f}；{item['text']}" for item in results)
        response = client.chat.completions.create(
            model=model, temperature=0.2,
            messages=[
                {"role": "system", "content": "You are a semiconductor manufacturing data analysis assistant; answer only from the retrieved records and explain the evidence."},
                {"role": "user", "content": f"Question：{question}\n\nRetrieved records：\n{context}"},
            ],
        )
        return response.choices[0].message.content or "The model returned no content."

    def generate(self, question: str, results: List[Dict], llm: str):
        if llm == "mock":
            return self.mock_generate(question, results)
        elif llm == "openai":
            return self.openai_generate(question, results)
        elif llm == "gemini":
            import google.generativeai as genai
            genai.configure(api_key=os.environ["GEMINI_API_KEY"])
            model = genai.GenerativeModel('models/gemini-3.6-flash')

            context = "\n".join([r["text"] for r in results[:5]])
            full_prompt = f"Answer the question using the following information:\n{context}\n\nQuestion: {question}"
            response = model.generate_content(full_prompt)
            return response.text
        raise ValueError("llm can only be mock, openai, or gemini")

    def ask(self, question: str, top_k: int = 5, llm: str = "mock") -> str:
        results = self.retrieve(question, top_k)
        return self.generate(question, results, llm)


class DefectAlertAgent:
    """Monitor the recent three batches of wafers for each process step and provide investigation information."""

    def __init__(self, csv_path: str | Path, rag: WaferRAG, batch_size: int = 10,
                 threshold: float = 0.05):
        self.csv_path = Path(csv_path)
        self.rag = rag
        self.batch_size = batch_size
        self.threshold = threshold

    def _load_data(self) -> pd.DataFrame:
        if not self.csv_path.is_file():
            raise FileNotFoundError(f"CSV file not found: {self.csv_path}")
        try:
            dataframe = pd.read_csv(self.csv_path)
        except Exception as exc:
            raise ValueError(f"Failed to read CSV: {exc}") from exc
        missing = {"process_step", "defect_label"} - set(dataframe.columns)
        if missing:
            raise ValueError(f"CSV is missing Agent-required columns: {', '.join(sorted(missing))}")
        if dataframe.empty:
            raise ValueError("CSV does not contain any data rows")
        return dataframe

    @staticmethod
    def _is_defect(value: Any) -> bool:
        return str(value).strip().lower() in {"1", "true", "yes"}

    def _recent_batch_rates(self, dataframe: pd.DataFrame) -> dict[str, list[float]]:
        rates_by_step: dict[str, list[float]] = {}
        for process_step, step_data in dataframe.groupby("process_step", sort=False):
            batches = [step_data.iloc[start:start + self.batch_size]
                       for start in range(0, len(step_data), self.batch_size)]
            recent_batches = batches[-3:]
            rates_by_step[str(process_step)] = [
                sum(self._is_defect(value) for value in batch["defect_label"]) / len(batch)
                for batch in recent_batches
                if len(batch) > 0
            ]
        return rates_by_step

    def _supplementary_records(self, process_step: str) -> list[dict[str, Any]]:
        query = f"{process_step} process step: recent defective wafer temperature, pressure, gas flow, and etch rate"
        retrieved = self.rag.retrieve(query, top_k=10)
        matching = [
            result for result in retrieved
            if str(result.get("row", {}).get("process_step")) == process_step
            and self._is_defect(result.get("row", {}).get("defect_label"))
        ]
        return matching[:5]

    def run(self) -> list[str]:
        """Run the alert check, print simulated email content, and provide RAG investigation information."""
        rates_by_step = self._recent_batch_rates(self._load_data())
        alerts: list[str] = []
        for process_step, rates in rates_by_step.items():
            if len(rates) == 3 and all(rate > self.threshold for rate in rates):
                percentages = [f"{rate:.1%}" for rate in rates]
                alert = (
                    f"[Alert] Process step [{process_step}] had defect rates of "
                    f"{', '.join(percentages)} across its latest 3 batches, all above 5%. Please check immediately."
                )
                print(alert)
                print("[Simulated email] Alert information has been sent to engineers.")
                print("[Supplementary information] Recent defect records retrieved by RAG:")
                records = self._supplementary_records(process_step)
                if records:
                    for record in records:
                        print(f"- similarity={record['score']:.4f}；{record['text']}")
                else:
                    print("- No defect records were found for this process step.")
                alerts.append(alert)
        if not alerts:
            print("[Agent] No process steps currently show three consecutive batches above the 5% threshold.")
        return alerts


def main() -> None:
    parser = argparse.ArgumentParser(description="Semiconductor wafer sensor data RAG example")
    parser.add_argument("--csv", default="semiconductor_wafer_defect_dataset.csv", help="CSV file path")
    parser.add_argument("--index-dir", default="rag_index", help="FAISS index save directory")
    parser.add_argument("--build", action="store_true", help="Re-read the CSV and build the index")
    parser.add_argument("--question", help="Question to answer; if omitted, interactive mode starts")
    parser.add_argument("--top-k", type=int, default=5, help="Number of retrieved records")
    parser.add_argument("--llm", choices=["mock", "openai", "gemini"], default="mock", help="Generator type")
    parser.add_argument("--agent", action="store_true", help="Start the defect-rate alert Agent")
    args = parser.parse_args()
    rag = WaferRAG(args.csv, args.index_dir)
    try:
        if args.build or not Path(args.index_dir, "wafer.faiss").exists():
            rag.build()
            print(f"Index has been built and saved to: {args.index_dir}")
        else:
            rag.load()
            print(f"Index loaded successfully; total records: {rag.index.ntotal}")
        if args.agent:
            DefectAlertAgent(args.csv, rag).run()
            return
        if args.question:
            print(rag.ask(args.question, args.top_k, args.llm))
            return
        while True:
            question = input("\nPlease enter a question (type q to quit): ").strip()
            if question.lower() in {"q", "quit", "exit"}:
                break
            try:
                print(rag.ask(question, args.top_k, args.llm))
            except (RuntimeError, ValueError) as exc:
                print(f"Processing failed: {exc}")
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
