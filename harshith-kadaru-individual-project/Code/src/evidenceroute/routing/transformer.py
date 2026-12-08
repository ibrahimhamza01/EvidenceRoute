"""Fine-tuned transformer scope router (DistilBERT by default).

Same interface as BaselineRouter: fit, predict and predict_many return RouterResult
objects, so the two kinds of router are interchangeable. torch and transformers are
imported only when a TransformerRouter is created, so the routing package still
imports without them.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from evidenceroute.schemas import RouterResult

LABELS = ["simple", "multi_source", "corpus_wide"]


@dataclass(frozen=True)
class TransformerConfig:
    model_name: str = "distilbert-base-uncased"
    max_length: int = 64  # longest benchmark question is well under 64 tokens
    learning_rate: float = 2e-5
    epochs: int = 5
    batch_size: int = 16
    seed: int = 42


def pick_device() -> str:
    """Apple GPU (MPS) if available, then CUDA, otherwise CPU."""
    import torch

    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


class TransformerRouter:
    """A pretrained transformer with a 3-way classification head, fine-tuned on scope labels."""

    def __init__(self, config: TransformerConfig | None = None, device: str | None = None,
                 model_path: Path | None = None) -> None:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer, set_seed

        self.config = config or TransformerConfig()
        set_seed(self.config.seed)  # seeds Python, NumPy and torch
        self.device = device or pick_device()
        source = str(model_path) if model_path else self.config.model_name
        self.tokenizer = AutoTokenizer.from_pretrained(source)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            source, num_labels=len(LABELS),
            id2label=dict(enumerate(LABELS)), label2id={l: i for i, l in enumerate(LABELS)},
        ).to(self.device)
        self.best_epoch: int | None = None
        self.history: list[dict] = []  # macro F1 on the selection set after each epoch

    def _encode(self, questions: list[str]):
        batch = self.tokenizer(questions, padding=True, truncation=True,
                               max_length=self.config.max_length, return_tensors="pt")
        return {k: v.to(self.device) for k, v in batch.items()}

    def fit(self, train_q: list[str], train_y: list[str],
            select_q: list[str] | None = None, select_y: list[str] | None = None) -> "TransformerRouter":
        """Fine-tune. With a selection set, keep the epoch with the best macro F1 on it;
        without one, train for exactly config.epochs and keep the final weights."""
        import torch
        from sklearn.metrics import f1_score

        cfg = self.config
        labels = torch.tensor([LABELS.index(y) for y in train_y])
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=cfg.learning_rate)
        generator = torch.Generator().manual_seed(cfg.seed)  # same shuffling order every run
        best_f1, best_state = -1.0, None

        for epoch in range(1, cfg.epochs + 1):
            self.model.train()
            order = torch.randperm(len(train_q), generator=generator).tolist()
            for start in range(0, len(order), cfg.batch_size):
                idx = order[start:start + cfg.batch_size]
                batch = self._encode([train_q[i] for i in idx])
                loss = self.model(**batch, labels=labels[idx].to(self.device)).loss
                loss.backward()
                optimizer.step()
                optimizer.zero_grad()

            if select_q is None:
                continue
            predicted = [r.scope for r in self.predict_many(select_q)]
            f1 = f1_score(select_y, predicted, labels=LABELS, average="macro", zero_division=0)
            self.history.append({"epoch": epoch, "selection_macro_f1": round(float(f1), 4)})
            if f1 > best_f1:  # strict ">" keeps the earliest epoch on ties
                best_f1, self.best_epoch = f1, epoch
                best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}

        if select_q is None:
            self.best_epoch = cfg.epochs  # fixed epoch count, no selection
        else:
            self.model.load_state_dict(best_state)
        return self

    def predict(self, question: str) -> RouterResult:
        return self.predict_many([question])[0]

    def predict_many(self, questions: list[str], batch_size: int = 64) -> list[RouterResult]:
        import torch

        self.model.eval()
        results = []
        with torch.no_grad():
            for start in range(0, len(questions), batch_size):
                logits = self.model(**self._encode(questions[start:start + batch_size])).logits
                probabilities = torch.softmax(logits, dim=-1).cpu()
                for row in probabilities:
                    best = int(row.argmax())
                    results.append(RouterResult(scope=LABELS[best], confidence=float(row[best])))
        return results

    def save(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
        info = {"config": asdict(self.config), "best_epoch": self.best_epoch, "history": self.history}
        (path / "router.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path, device: str | None = None) -> "TransformerRouter":
        info = json.loads((path / "router.json").read_text(encoding="utf-8"))
        router = cls(TransformerConfig(**info["config"]), device=device, model_path=path)
        router.best_epoch, router.history = info["best_epoch"], info["history"]
        return router
