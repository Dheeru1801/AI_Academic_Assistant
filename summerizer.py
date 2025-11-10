"""
Simple extractive summarizer using sentence-transformers (SBERT).
- Input: DataFrame or CSV with columns: start,end,speaker,text
- Output: DataFrame with selected top-k sentences and metadata
"""

from typing import List, Tuple, Optional
import pandas as pd
import numpy as np
import re
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from pathlib import Path

# -----------------------
# Helper functions
# -----------------------
def split_into_sentences(text: str) -> List[str]:
    if not isinstance(text, str) or text.strip() == "":
        return []
    # simple sentence split by punctuation
    sents = re.split(r'(?<=[.!?])\s+', text.strip())
    sents = [s.strip() for s in sents if len(s.strip()) > 3]
    return sents

def build_sent_rows(df: pd.DataFrame) -> List[Tuple[float, float, str, str]]:
    """
    Convert per-row segment text into sentence-level rows:
    returns list of (start, end, speaker, sentence)
    Timestamps are distributed proportionally inside each segment.
    """
    rows = []
    for _, r in df.iterrows():
        text = str(r.get("text","")).strip()
        if text == "":
            continue
        sents = split_into_sentences(text)
        if not sents:
            rows.append((float(r["start"]), float(r["end"]), r["speaker"], text))
            continue
        seg_start = float(r["start"])
        seg_end = float(r["end"])
        seg_dur = max(1e-6, seg_end - seg_start)
        total_chars = sum(len(s) for s in sents) or 1
        pos = 0
        for s in sents:
            frac_start = pos / total_chars
            pos += len(s)
            frac_end = pos / total_chars
            s_start = seg_start + seg_dur * frac_start
            s_end = seg_start + seg_dur * frac_end
            rows.append((s_start, s_end, r["speaker"], s))
    return rows

def format_timestamp(secs: float) -> str:
    ms = int((secs - int(secs)) * 1000)
    h = int(secs // 3600)
    m = int((secs % 3600) // 60)
    s = int(secs % 60)
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"

# -----------------------
# Main class
# -----------------------
class SimpleExtractiveSummarizer:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2", device: Optional[str] = None):
        """
        model_name: sentence-transformers model id
        device: "cpu" / "cuda" / None
        """
        self.model_name = model_name
        self.device = device
        self.model = SentenceTransformer(model_name, device=device) if device else SentenceTransformer(model_name)

    def summarize_from_df(self, df: pd.DataFrame, top_k: int = 10, method: str = "centroid") -> pd.DataFrame:
        """
        df must contain columns: start, end, speaker, text
        Returns DataFrame with selected sentences and metadata:
         ['start','end','speaker','sentence','timestamp','score']
        method: 'centroid' (default) or 'maxsim'
        """
        # build sentence rows
        sent_rows = build_sent_rows(df)
        if len(sent_rows) == 0:
            return pd.DataFrame(columns=["start","end","speaker","sentence","timestamp","score"])

        sentences = [r[3] for r in sent_rows]
        # embeddings
        embs = self.model.encode(sentences, convert_to_numpy=True, show_progress_bar=False)
        if embs.ndim == 1:
            embs = embs.reshape(1, -1)

        # normalize
        norms = np.linalg.norm(embs, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        embs_norm = embs / norms

        if method == "centroid":
            centroid = embs_norm.mean(axis=0, keepdims=True)
            centroid = centroid / (np.linalg.norm(centroid) + 1e-12)
            scores = (embs_norm @ centroid.T).squeeze()
        elif method == "maxsim":
            sims = cosine_similarity(embs_norm, embs_norm)
            scores = sims.mean(axis=1)
        else:
            raise ValueError("method must be 'centroid' or 'maxsim'")

        # pick top_k indices
        top_k = min(top_k, len(sentences))
        top_idxs = np.argsort(-scores)[:top_k]
        top_idxs_sorted = sorted(int(i) for i in top_idxs)  # keep chronological order

        # build result rows
        results = []
        for i in top_idxs_sorted:
            s_start, s_end, speaker, sent = sent_rows[i]
            results.append({
                "start": float(s_start),
                "end": float(s_end),
                "speaker": speaker,
                "sentence": sent,
                "timestamp": format_timestamp(float(s_start)),
                "score": float(scores[i])
            })

        return pd.DataFrame(results)

    def summarize_from_csv(self, csv_path: str, top_k: int = 10, method: str = "centroid") -> pd.DataFrame:
        df = pd.read_csv(csv_path, encoding="utf-8-sig")
        required = ["start","end","speaker","text"]
        for c in required:
            if c not in df.columns:
                raise ValueError(f"CSV missing required column: {c}")
        return self.summarize_from_df(df, top_k=top_k, method=method)

    def save_summary(self, df_summary: pd.DataFrame, out_csv: str = "extractive_summary.csv", out_json: str = "extractive_summary.json"):
        df_summary.to_csv(out_csv, index=False, encoding="utf-8-sig")
        df_summary.to_json(out_json, orient="records", force_ascii=False, indent=2)
        return out_csv, out_json


if __name__ == "__main__":
    summ = SimpleExtractiveSummarizer(model_name="all-MiniLM-L6-v2")
    df_summary = summ.summarize_from_csv("transcription_result_clean.csv", top_k=8, method="centroid")
    print(df_summary)
    summ.save_summary(df_summary, out_csv="extractive_summary.csv", out_json="extractive_summary.json")