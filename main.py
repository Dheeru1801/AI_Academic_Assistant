import os
import pandas as pd
import numpy as np
import json

from video_to_audio import AudioExtractor
from audio_to_text import TranscriptionPipeline
from preprocess_transcript import TranscriptCleaner
from summerizer import SimpleExtractiveSummarizer
from conversation_review import ConversationReviewer


PROJECT_MODELS_DIR = os.path.join(os.getcwd(), "models")
os.makedirs(PROJECT_MODELS_DIR, exist_ok=True)

os.environ["HF_HOME"] = PROJECT_MODELS_DIR                 
os.environ["HUGGINGFACE_HUB_CACHE"] = PROJECT_MODELS_DIR   
os.environ["TRANSFORMERS_CACHE"] = PROJECT_MODELS_DIR     
os.environ["TORCH_HOME"] = PROJECT_MODELS_DIR        


# first step---------------------------------------------------------------------------------------- 

video_path = "demo_video.mp4"
output_path = "extracted_audio"

extractor = AudioExtractor(video_path)
audio_file = extractor.extract_audio(output_path, format='wav')
print(f"Audio saved to: {audio_file}")    
extractor.preprocess_audio("extracted_audio.wav", "preprocessed_audio.wav")



# Second Step----------------------------------------------------------------------------------------

pipeline = TranscriptionPipeline(
    model_name="base",
    device="cpu",
    compute_type="int8",
    model_dir=PROJECT_MODELS_DIR,  
    batch_size=16,
    strict_offline=False          
)

audio_path = output_path + ".wav"
save_csv_path = "transcription_result.csv"
save_json_path = "transcription_result.json"
    
result = pipeline.run_full(audio_path, language_code="en", save_csv_path=save_csv_path, save_json_path=save_json_path)
print("Pipeline finished — outputs saved.")



# Third Step----------------------------------------------------------------------------------------

input_csv_path = "transcription_result.csv"
output_csv_path = "transcription_result_clean.csv"
df = pd.read_csv(input_csv_path)

cleaner = TranscriptCleaner(df)
clean_df = cleaner.run_cleaning_pipeline(merge_gap_thresh=0.5, min_segment_dur=1.0)

# save outputs
cleaner.save_csv(output_csv_path)
print(f"Cleaned transcript saved to: {output_csv_path}")


# Fourth and Fifth Step----------------------------------------------------------------------------------------

summ = SimpleExtractiveSummarizer()
summary_df = summ.summarize_from_csv("transcription_result.csv", top_k=10)

# optional (build quick summary texts)
overall_summary = " ".join(summary_df['sentence'].tolist())
per_speaker = {
    speaker: " ".join(group['sentence'].tolist())
    for speaker, group in summary_df.groupby('speaker')
}
highlights = [f"[{row['timestamp']}] {row['speaker']}: {row['sentence']}" for _, row in summary_df.iterrows()]

# 2️ Send to LLM for feedback review
reviewer = ConversationReviewer()
feedback = reviewer.review_summary(overall_summary, per_speaker, highlights=highlights)

# 3️ Inspect / save
print(json.dumps(feedback, indent=2))

# save the feedback
with open("review_feedback.json", "w", encoding="utf-8") as f:
    json.dump(feedback, f, ensure_ascii=False, indent=2)
