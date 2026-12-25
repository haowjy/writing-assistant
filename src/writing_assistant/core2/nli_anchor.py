from functools import cached_property
from itertools import batched
from statistics import mean

from writing_assistant.evals.judge_audit.probes import split_sentences


class NLIAnchorScorer:
    model_id = "cross-encoder/nli-deberta-v3-small"

    def __init__(self, *, device: str = "cpu", batch_size: int = 32):
        self.device = device
        self.batch_size = batch_size

    @cached_property
    def _encoder(self):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        model = AutoModelForSequenceClassification.from_pretrained(self.model_id).to(self.device).eval()
        return tokenizer, model, model.config.label2id["entailment"]

    def _entailment(self, premises: list[str], hypotheses: list[str]) -> list[float]:
        import torch

        tokenizer, model, entailment = self._encoder
        with torch.inference_mode():
            inputs = tokenizer(
                premises,
                hypotheses,
                padding=True,
                truncation="only_first",
                max_length=model.config.max_position_embeddings,
                return_tensors="pt",
            ).to(self.device)
            return model(**inputs).logits.float().softmax(dim=-1)[:, entailment].tolist()

    def score(self, anchors: list[str], prose: str) -> dict:
        if not anchors or not all(a.strip() for a in anchors):
            raise ValueError("Expected nonempty beats")
        sentences = [s for line in prose.splitlines() for s in split_sentences(line)]
        windows = [" ".join(sentences[i : i + 2]) for i in range(len(sentences) - 1)] or sentences
        scores = [0.0] * len(anchors)
        pairs = ((i, window) for i in range(len(anchors)) for window in windows)
        for batch in batched(pairs, self.batch_size):
            probs = self._entailment([w for _, w in batch], [anchors[i] for i, _ in batch])
            for (i, _), prob in zip(batch, probs, strict=True):
                scores[i] = max(scores[i], prob)
        return {
            "mean_recall": mean(scores),
            "min_recall": min(scores),
            "covered_frac": sum(p >= 0.5 for p in scores) / len(scores),
            "per_beat_scores": scores,
        }
