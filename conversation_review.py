import os
import json
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from groq import BadRequestError  

from summerizer import SimpleExtractiveSummarizer

class ConversationReviewer:
    def __init__(self, model_name: str = "openai/gpt-oss-20b", temperature: float = 0.0):
        load_dotenv()
        groq_api_key = os.getenv("GROQ_API_KEY") or os.getenv("groq_api_key")
        if not groq_api_key:
            raise RuntimeError("GROQ_API_KEY environment variable not set. Add it to your .env file.")

        # Create LLM client, but wrap to give a friendly error for decommissioned models
        try:
            self.llm = ChatGroq(temperature=temperature, groq_api_key=groq_api_key, model_name=model_name)
        except BadRequestError as e:
            # Bubble-up a clearer error including suggestion
            raise RuntimeError(
                f"Original error: {e}"
            ) from e

        self.template = """
You are a careful Conversation Reviewer. Use ONLY the provided content (overall summary, per-speaker summaries,
and optional highlights) to produce structured feedback. Do NOT invent facts.

INPUT:
Overall summary:
{overall_summary}

Per-speaker summaries:
{per_speaker_block}

Optional highlights (timestamped extractive sentences):
{highlights_block}

TASK (return ONLY valid JSON):
1) topics: a list of main topics discussed (short phrases).
2) per_speaker_feedback: an object keyed by speaker id with:
   - short_summary: 1-2 sentence summary of what the speaker said (use provided per-speaker summary)
   - strengths: list of 1-3 short bullet strengths exhibited by the speaker
   - improvements: list of 1-3 short suggestions / improvements for the speaker
   - possible_action_items: list of short action items relating to that speaker (if any inferred)
3) overall_recs: 3-5 short recommendations for the meeting/team (concise).
4) confidence: one-line estimate of how confident you are in this feedback based on provided context (low/medium/high).

Important: Output MUST be valid JSON with keys: topics, per_speaker_feedback, overall_recs, confidence.
Do NOT include any extra commentary outside the JSON.
"""
        self.prompt = PromptTemplate(template=self.template,
                                     input_variables=["overall_summary", "per_speaker_block", "highlights_block"])
        self.output_chain = self.prompt | self.llm | StrOutputParser()


    def _format_per_speaker_block(self, per_speaker_dict):
        # Convert dict to human readable lines
        lines = []
        for sp, text in per_speaker_dict.items():
            lines.append(f"{sp}: {text}")
        return "\n".join(lines) if lines else "None"

    def _format_highlights_block(self, highlights):
        # highlights is expected to be a list of strings like "[00:00:33] SPEAKER_00: sentence..."
        if not highlights:
            return "None"
        return "\n".join(highlights)

    def review_summary(self, overall_summary: str, per_speaker_summaries: dict, highlights: list = None, timeout: int = 120):
        """
        Call the LLM to review the meeting summary and generate structured feedback.

        Returns: dict parsed from the JSON returned by the model.
        """
        per_speaker_block = self._format_per_speaker_block(per_speaker_summaries)
        highlights_block = self._format_highlights_block(highlights or [])

        # Build prompt and call
        prompt_payload = {
            "overall_summary": overall_summary or "None",
            "per_speaker_block": per_speaker_block,
            "highlights_block": highlights_block
        }

        raw_out = self.output_chain.invoke(prompt_payload, timeout=timeout)
        try:
            parsed = json.loads(raw_out)
        except Exception:
            # Attempt to find first JSON block in output
            si = raw_out.find("{")
            ei = raw_out.rfind("}")
            if si != -1 and ei != -1 and ei > si:
                try:
                    parsed = json.loads(raw_out[si:ei+1])
                except Exception as e:
                    raise RuntimeError(f"LLM output not valid JSON and couldn't be parsed. Raw output:\n{raw_out}") from e
            else:
                raise RuntimeError(f"LLM output not JSON. Raw output:\n{raw_out}")

        return parsed



if __name__ == "__main__":
    summ = SimpleExtractiveSummarizer()
    summary_df = summ.summarize_from_csv("transcription_result.csv", top_k=10)

    # optional (build quick summary texts)
    overall_summary = " ".join(summary_df['sentence'].tolist())
    per_speaker = {
        speaker: " ".join(group['sentence'].tolist())
        for speaker, group in summary_df.groupby('speaker')
    }
    highlights = [f"[{row['timestamp']}] {row['speaker']}: {row['sentence']}" for _, row in summary_df.iterrows()]

    # 2️⃣ Send to LLM for feedback review
    reviewer = ConversationReviewer()
    feedback = reviewer.review_summary(overall_summary, per_speaker, highlights=highlights)

    # 3️⃣ Inspect / save
    import json
    print(json.dumps(feedback, indent=2))

