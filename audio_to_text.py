import os
from dotenv import load_dotenv

load_dotenv()

PROJECT_MODELS_DIR = os.path.join(os.getcwd(), "models")
os.makedirs(PROJECT_MODELS_DIR, exist_ok=True)


os.environ["HF_HOME"] = PROJECT_MODELS_DIR                 
os.environ["HUGGINGFACE_HUB_CACHE"] = PROJECT_MODELS_DIR   
os.environ["TRANSFORMERS_CACHE"] = PROJECT_MODELS_DIR     
os.environ["TORCH_HOME"] = PROJECT_MODELS_DIR              



import gc
import whisperx
import pandas as pd
from whisperx.diarize import DiarizationPipeline
from typing import Optional, Dict, Any
import json
import glob
import time


def _model_exists_local(model_dir: str, substr: str) -> bool:
    """
    Heuristic: search for folders/files under model_dir that contain substr.
    Use this for strict_offline checks.
    """
    # Search shallow for any path that contains the substring
    pattern = os.path.join(model_dir, "**", f"*{substr}*")
    matches = glob.glob(pattern, recursive=True)
    return len(matches) > 0



class TranscriptionPipeline:
    """
    Reusable transcription + alignment + diarization pipeline that caches models locally
    under the 'models' folder of the project (controlled by PROJECT_MODELS_DIR).
    """

    def __init__(
        self,
        model_name: str = "base",
        device: str = "cpu",
        compute_type: str = "int8",
        model_dir: Optional[str] = None,
        hf_token: Optional[str] = None,
        batch_size: int = 16,
        strict_offline: bool = False, 
    ):
        # config
        self.model_name = model_name
        self.device = device
        self.compute_type = compute_type
        self.batch_size = batch_size

        
        self.model_dir = model_dir or PROJECT_MODELS_DIR  
        os.makedirs(self.model_dir, exist_ok=True)

        self.hf_token =os.getenv("HF_TOKEN")

        self.strict_offline = strict_offline

        self.asr_model = None
        self.align_model = None
        self.align_metadata = None
        self.diarize_model = None
        self.result: Optional[Dict[str, Any]] = None

        print(f"Using model cache directory: {self.model_dir}")
        if self.hf_token:
            print("Hugging Face token: present (will be used for gated models)")
        else:
            print("Hugging Face token: not set (gated models may fail)")


    def _ensure_local_models_exist(self):
        """
        If strict_offline is True, perform heuristic checks to ensure required models exist locally.
        This is a lightweight check — it does not guarantee every required file is present but helps catch the common missing-model case.
        """
        if not self.strict_offline:
            return

        # Check ASR model (we look for model_name substring)
        if not _model_exists_local(self.model_dir, self.model_name):
            raise RuntimeError(f"ASR model '{self.model_name}' not found under {self.model_dir} (strict_offline=True)")

        # Check that some wav2vec/wav2vec2 aligner exists (common substrings)
        if not (_model_exists_local(self.model_dir, "wav2vec") or _model_exists_local(self.model_dir, "wav2vec2") or _model_exists_local(self.model_dir, "align")):
            raise RuntimeError(f"No alignment model found under {self.model_dir} (strict_offline=True)")

        # Check for pyannote caches
        if not _model_exists_local(self.model_dir, "pyannote") and not _model_exists_local(self.model_dir, "speaker-diarization"):
            raise RuntimeError(f"No pyannote diarization model found under {self.model_dir} (strict_offline=True)")


    def load_asr_model(self):
        """Load WhisperX ASR model (cached under model_dir)."""
        if self.asr_model is None:
            self._ensure_local_models_exist()
            print(f"Loading ASR model '{self.model_name}' (download_root={self.model_dir})...")
            # whisperx supports download_root for ASR model
            self.asr_model = whisperx.load_model(
                self.model_name,
                self.device,
                compute_type=self.compute_type,
                download_root=self.model_dir,  # <-- keeps ASR model under model_dir
            )
            print(" ASR model loaded.")
        return self.asr_model

    def load_align_model(self, language_code: str = "en", align_model_name: Optional[str] = None):
        """
        Load alignment model. Do NOT pass a download_root argument here because your whisperx
        version may not support it; HF cache is controlled via the environment variables set earlier.
        If 'align_model_name' is provided, it will be forwarded to whisperx.load_align_model.
        """
        if self.align_model is None:
            self._ensure_local_models_exist()
            print(f"Loading alignment model for language='{language_code}' (HF cache -> {self.model_dir})...")
            kwargs = {"language_code": language_code, "device": self.device}
            if align_model_name:
                # can pass HF model id (e.g., 'techiaith/wav2vec2-xlsr-53-ft-cy-en')
                kwargs["align_model"] = align_model_name
            # Note: do not include download_root here (some versions don't accept it)
            self.align_model, self.align_metadata = whisperx.load_align_model(**kwargs)
            print("Alignment model loaded.")
        return self.align_model, self.align_metadata

    def load_diarization_model(self):
        """Load DiarizationPipeline (pyannote) """
        if self.diarize_model is None:
            self._ensure_local_models_exist()
            print("Loading diarization pipeline (pyannote)...")
            try:
                self.diarize_model = DiarizationPipeline(
                    use_auth_token=self.hf_token,
                    device=self.device
                )
            except TypeError:
                print("⚠️ DiarizationPipeline doesn't accept cache_dir — using default HF cache.")
                self.diarize_model = DiarizationPipeline(
                    use_auth_token=self.hf_token,
                    device=self.device
                )
            print("Diarization pipeline loaded.")
        return self.diarize_model


    # -------------------------
    # Core pipeline methods
    # -------------------------
    def transcribe(self, audio_file: str):
        """Run ASR transcription and store pre-alignment result in self.result."""
        self.load_asr_model()
        audio = whisperx.load_audio(audio_file)
        print("Running transcription...")
        start = time.time()
        self.result = self.asr_model.transcribe(audio, batch_size=self.batch_size)
        elapsed = time.time() - start
        print(f"Transcription done ({elapsed:.1f}s).")
        return self.result

    def align(self, audio_file: str, language_code: Optional[str] = None, align_model_name: Optional[str] = None, return_char_alignments: bool = False):
        """Run alignment on the existing transcription result."""
        if not self.result:
            raise RuntimeError("No transcription result found. Call transcribe() first.")
        language_code = language_code or self.result.get("language", "en")
        self.load_align_model(language_code=language_code, align_model_name=align_model_name)
        audio = whisperx.load_audio(audio_file)
        print("Running alignment...")
        start = time.time()
        self.result = whisperx.align(self.result["segments"], self.align_model, self.align_metadata, audio, self.device, return_char_alignments=return_char_alignments)
        elapsed = time.time() - start
        print(f"Alignment done ({elapsed:.1f}s).")
        return self.result

    def diarize(self, audio_file: str, min_speakers: Optional[int] = None, max_speakers: Optional[int] = None):
        """Run diarization and assign speaker labels to the transcription."""
        if not self.result:
            raise RuntimeError("No transcription result found. Call transcribe() first.")
        self.load_diarization_model()
        audio = whisperx.load_audio(audio_file)
        print("Running diarization...")
        start = time.time()
        if min_speakers is None and max_speakers is None:
            diarize_segments = self.diarize_model(audio)
        else:
            diarize_segments = self.diarize_model(audio, min_speakers=min_speakers, max_speakers=max_speakers)
        self.result = whisperx.assign_word_speakers(diarize_segments, self.result)
        elapsed = time.time() - start
        print(f"Diarization done ({elapsed:.1f}s).")
        return self.result

    # -------------------------
    # Export utilities
    # -------------------------
    def to_dataframe(self) -> pd.DataFrame:
        """Convert result segments to pandas DataFrame (start, end, speaker, text)."""
        if not self.result:
            raise RuntimeError("No result available. Run the pipeline first.")
        segments = self.result.get("segments", [])
        df = pd.DataFrame(segments)
        cols = [c for c in ("start", "end", "speaker", "text") if c in df.columns]
        return df[cols]

    def save_csv(self, out_path: str = "transcription_result.csv"):
        df = self.to_dataframe()
        df.to_csv(out_path, index=False, encoding="utf-8-sig")
        print(f"Saved CSV: {out_path}")
        return out_path

    def save_json(self, out_path: str = "transcription_result.json"):
        if not self.result:
            raise RuntimeError("No result available. Run the pipeline first.")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(self.result, f, ensure_ascii=False, indent=2)
        print(f"Saved JSON: {out_path}")
        return out_path

    # -------------------------
    # Convenience combined runner
    # -------------------------
    def run_full(
        self,
        audio_file: str,
        language_code: Optional[str] = None,
        align_model_name: Optional[str] = None,
        min_speakers: Optional[int] = None,
        max_speakers: Optional[int] = None,
        save_csv_path: str = "transcription_result.csv",
        save_json_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Run the complete pipeline: transcribe -> align -> diarize -> save.
        Returns the final result dict (also saves CSV/JSON if paths provided).
        """
        
        self._ensure_local_models_exist()
        # Transcribe
        self.transcribe(audio_file)
        # Align (if language_code provided it overrides detected language)
        self.align(audio_file, language_code=language_code, align_model_name=align_model_name)
        # Diarize
        self.diarize(audio_file, min_speakers=min_speakers, max_speakers=max_speakers)
        # Save outputs
        self.save_csv(save_csv_path)
        if save_json_path:
            self.save_json(save_json_path)
        return self.result



if __name__ == "__main__":
    pipeline = TranscriptionPipeline(
        model_name="base",
        device="cpu",
        compute_type="int8",
        model_dir=PROJECT_MODELS_DIR,  
        batch_size=16,
        strict_offline=False          
    )

    audio_path = "extracted_audio.wav"
    
    result = pipeline.run_full(audio_path, language_code="en", save_csv_path="transcription_result.csv", save_json_path="transcription_result.json")
    print("Pipeline finished — outputs saved.")
