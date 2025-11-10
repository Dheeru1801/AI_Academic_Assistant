import re
import math
import pandas as pd
from typing import List, Optional, Dict, Any


def _format_timestamp(seconds: float) -> str:
    """Return H:MM:SS,msec for SRT"""
    hrs = int(seconds // 3600)
    mins = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    msec = int((seconds - math.floor(seconds)) * 1000)
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{msec:03d}"


class TranscriptCleaner:
    """
    Clean and post-process diarized transcript DataFrames.

    Expected input DataFrame columns: ['start', 'end', 'speaker', 'text'].
    """

    def __init__(self, df: Optional[pd.DataFrame] = None):
        """
        Initialize with a DataFrame (or set later with .load_df).
        """
        self.df = None
        if df is not None:
            self.load_df(df)

    def load_df(self, df: pd.DataFrame):
        """Load a DataFrame (copy made internally)."""
        self.df = df.copy().reset_index(drop=True)
        if "start" in self.df.columns:
            self.df["start"] = pd.to_numeric(self.df["start"], errors="coerce").fillna(0.0)
        if "end" in self.df.columns:
            self.df["end"] = pd.to_numeric(self.df["end"], errors="coerce").fillna(self.df["start"] + 0.001)

    # -------------------------
    # Text normalization
    # -------------------------
    @staticmethod
    def normalize_text(text: str) -> str:
        """Basic normalization for transcript text."""
        if not isinstance(text, str):
            return ""
        s = text.strip()

        # Normalize smart quotes and apostrophes
        s = s.replace("“", '"').replace("”", '"').replace("’", "'").replace("‘", "'")

        # Collapse whitespace
        s = re.sub(r"\s+", " ", s)

        # Remove common filler tokens (basic heuristics)
        s = re.sub(r"\b(u+h+m*|um+|uh+)\b", "", s, flags=re.IGNORECASE)
        s = re.sub(r"\b(you know|i mean|sort of|kind of)\b", "", s, flags=re.IGNORECASE)

        # Reduce repeated punctuation (e.g. "!!!" -> "!")
        s = re.sub(r"([.!?]){2,}", r"\1", s)

        # Remove repeated non-word characters sequences like "----" -> "-"
        s = re.sub(r"([^\w\s])\1{2,}", r"\1", s)

        # Fix spacing before punctuation
        s = re.sub(r"\s+([,.!?;:])", r"\1", s)

        # Strip again
        return s.strip()

    def clean_text_column(self):
        """Apply normalize_text to the 'text' column and drop empty rows."""
        if self.df is None:
            raise RuntimeError("No DataFrame loaded")
        self.df["text"] = self.df["text"].fillna("").astype(str).map(self.normalize_text)
        self.df = self.df[self.df["text"].str.strip().astype(bool)].reset_index(drop=True)

    # -------------------------
    # Merge consecutive same-speaker segments
    # -------------------------
    def merge_consecutive_speaker_segments(self, gap_thresh: float = 0.5):
        """
        Merge rows that are consecutive, have the same speaker, and gap <= gap_thresh.
        - gap_thresh: max allowed gap (in seconds) between two segments to still merge.
        """
        if self.df is None or self.df.empty:
            return
        rows = []
        df_sorted = self.df.sort_values("start").reset_index(drop=True)
        cur = df_sorted.loc[0].to_dict()
        for i in range(1, len(df_sorted)):
            r = df_sorted.loc[i].to_dict()
            same_speaker = (r.get("speaker") == cur.get("speaker"))
            gap = r.get("start", 0) - cur.get("end", 0)
            if same_speaker and gap <= gap_thresh:
                # extend current
                cur["end"] = max(cur.get("end", 0), r.get("end", 0))
                cur["text"] = (cur.get("text", "").rstrip() + " " + r.get("text", "").lstrip()).strip()
            else:
                rows.append(cur)
                cur = r
        rows.append(cur)
        self.df = pd.DataFrame(rows)

    # -------------------------
    # Merge very short segments into neighbors
    # -------------------------
    def merge_short_segments(self, min_dur: float = 1.0):
        """
        Merge any segments shorter than min_dur into a neighbor.
        Strategy:
         - If previous segment exists, merge backward.
         - Otherwise, merge forward.
        """
        if self.df is None or self.df.empty:
            return
        df = self.df.sort_values("start").reset_index(drop=True).copy()
        i = 0
        while i < len(df):
            row = df.loc[i]
            dur = row["end"] - row["start"]
            if dur < min_dur and len(df) > 1:
                if i > 0:
                    # merge backward
                    df.loc[i - 1, "end"] = max(df.loc[i - 1, "end"], row["end"])
                    df.loc[i - 1, "text"] = (df.loc[i - 1, "text"].rstrip() + " " + row["text"].lstrip()).strip()
                    df = df.drop(index=i).reset_index(drop=True)
                    i = max(i - 1, 0)
                else:
                    # merge forward
                    df.loc[i + 1, "start"] = min(df.loc[i + 1, "start"], row["start"])
                    df.loc[i + 1, "text"] = (row["text"].rstrip() + " " + df.loc[i + 1, "text"].lstrip()).strip()
                    df = df.drop(index=i).reset_index(drop=True)
            else:
                i += 1
        self.df = df

    # -------------------------
    # Full cleaning pipeline
    # -------------------------
    def run_cleaning_pipeline(
        self,
        merge_gap_thresh: float = 0.5,
        min_segment_dur: float = 1.0,
        final_merge: bool = True,
    ) -> pd.DataFrame:
        """
        Run full recommended cleaning sequence:
         1. clean text normalization
         2. merge consecutive same-speaker segments
         3. merge very short segments
         4. (optional) final merge to collapse any new adjacencies
        Returns cleaned DataFrame.
        """
        if self.df is None:
            raise RuntimeError("No DataFrame loaded")

        # 1) normalize text
        self.clean_text_column()

        # 2) merge consecutive by same speaker
        self.merge_consecutive_speaker_segments(gap_thresh=merge_gap_thresh)

        # 3) merge short segments
        self.merge_short_segments(min_dur=min_segment_dur)

        # 4) final merge to collapse newly adjacent same-speaker rows
        if final_merge:
            self.merge_consecutive_speaker_segments(gap_thresh=merge_gap_thresh)

        # keep columns consistent and return
        cols = [c for c in ["start", "end", "speaker", "text"] if c in self.df.columns]
        self.df = self.df[cols].reset_index(drop=True)
        return self.df

    # -------------------------
    # Export utilities
    # -------------------------
    def save_csv(self, path: str = "transcription_result_clean.csv", index: bool = False, encoding: str = "utf-8-sig"):
        if self.df is None:
            raise RuntimeError("No DataFrame loaded")
        self.df.to_csv(path, index=index, encoding=encoding)
        return path

    def to_srt(self, srt_path: str = "transcription_result.srt"):
        """
        Export the cleaned transcript to an SRT file.
        Each subtitle will be: SPEAKER: text
        """
        if self.df is None:
            raise RuntimeError("No DataFrame loaded")
        lines = []
        for idx, r in self.df.iterrows():
            start = _format_timestamp(float(r["start"]))
            end = _format_timestamp(float(r["end"]))
            text = f"{r.get('speaker','')}: {r.get('text','')}"
            lines.append(str(idx + 1))
            lines.append(f"{start} --> {end}")
            lines.append(text)
            lines.append("")
        with open(srt_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        return srt_path

    # -------------------------
    # Analytics / utilities
    # -------------------------
    def speaker_statistics(self) -> pd.DataFrame:
        """Return total speaking time and number of turns per speaker."""
        if self.df is None:
            raise RuntimeError("No DataFrame loaded")
        df = self.df.copy()
        df["duration"] = df["end"] - df["start"]
        stats = df.groupby("speaker").agg(total_time=("duration", "sum"), turns=("speaker", "count")).reset_index()
        stats = stats.sort_values("total_time", ascending=False).reset_index(drop=True)
        return stats

    def chunk_by_time(self, window_sec: int = 300) -> List[Dict[str, Any]]:
        """
        Chunk transcript into time windows (window_sec seconds).
        Returns list of dicts: {'start': start, 'end': end, 'text': combined_text}
        Useful for chunked summarization workflows.
        """
        if self.df is None:
            raise RuntimeError("No DataFrame loaded")
        max_time = self.df["end"].max()
        chunks = []
        start = 0.0
        while start <= max_time:
            end = start + window_sec
            mask = (self.df["start"] < end) & (self.df["end"] >= start)
            chunk_df = self.df[mask]
            if not chunk_df.empty:
                texts = [f"[{_format_timestamp(r.start)}] {r.speaker}: {r.text}" for r in chunk_df.itertuples()]
                chunks.append({"start": start, "end": end, "text": " ".join(texts)})
            start = end
        return chunks


if __name__ == "__main__":
    df = pd.read_csv("transcription_result.csv")

    cleaner = TranscriptCleaner(df)
    clean_df = cleaner.run_cleaning_pipeline(merge_gap_thresh=0.5, min_segment_dur=1.0)

    # save outputs
    cleaner.save_csv("transcription_result_clean.csv")
    cleaner.to_srt("transcription_result.srt")

    # speaker stats
    stats = cleaner.speaker_statistics()
    print(stats)

    # chunk for summarization (5-minute windows)
    chunks = cleaner.chunk_by_time(window_sec=300)
    for i, c in enumerate(chunks):
        with open(f"chunk_{i:02d}.txt", "w", encoding="utf-8") as f:
            f.write(c["text"])