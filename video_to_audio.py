import subprocess
import os

class AudioExtractor:
    def __init__(self, video_path: str):
        """
        Initialize the AudioExtractor with a video file.
        :param video_path: Path to the input video file
        """

        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video file not found: {video_path}")
        self.video_path = video_path

    def extract_audio(self, output_path: str, format: str = 'wav', sample_rate: int = 16000, mono: bool = True):
        """
        Extract audio from a video using FFmpeg 

        :param output_path: The path (without extension) where audio will be saved
        :param format: Output format ('wav' or 'mp3')
        :param sample_rate: Target sample rate (default 16kHz)
        :param mono: Convert to mono (default True)
        :return: Path to the extracted audio file
        """

        format = format.lower()
        if format not in ('wav', 'mp3'):
            raise ValueError("Unsupported format. Please use 'wav' or 'mp3'.")

        output_file = f"{output_path}.{format}"
        
        # Build FFmpeg command
        cmd = [
            "ffmpeg",
            "-y",  
            "-i", self.video_path,
        ]

        if mono:
            cmd += ["-ac", "1"]
        if sample_rate:
            cmd += ["-ar", str(sample_rate)]

        if format == "wav":
            cmd += ["-c:a", "pcm_s16le"]
        elif format == "mp3":
            cmd += ["-b:a", "192k"] 

        cmd.append(output_file)

        # Run FFmpeg command and capture output
        try:
            subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"FFmpeg failed: {e.stderr.decode(errors='ignore')}")

        return output_file

    def preprocess_audio(self, input_file, output_file):
        """
        Normalize loudness using FFmpeg (no silence trimming).
        """
        cmd = [
            "ffmpeg", "-y",
            "-i", input_file,
            "-af", "loudnorm=I=-16:LRA=11:TP=-1.5",
            "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
            output_file
        ]

        try:
            subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            print(f"Normalized audio saved to: {output_file}")
        except subprocess.CalledProcessError as e:
            print(f"FFmpeg normalization failed:\n{e.stderr.decode(errors='ignore')}")
            raise




if __name__ == "__main__":
    video_path = "demo_video.mp4"
    output_path = "extracted_audio"

    extractor = AudioExtractor(video_path)
    audio_file = extractor.extract_audio(output_path, format='wav')
    print(f"Audio saved to: {audio_file}")
    
    extractor.preprocess_audio("extracted_audio.wav", "preprocessed_audio.wav")

