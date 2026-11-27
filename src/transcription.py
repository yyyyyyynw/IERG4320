# src/transcription.py
import torch
import librosa
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
import os 

class AudioTranscriber:
    """
    Handles audio transcription using a Wav2Vec2 model.
    """
    def __init__(self, model_name="facebook/wav2vec2-base-960h"):
        """
        Initializes the model and processor.
        """
        print(f"Loading transcription model: {model_name}...")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Transcription will run on: {self.device}")
        
        self.processor = Wav2Vec2Processor.from_pretrained(model_name)
        self.model = Wav2Vec2ForCTC.from_pretrained(model_name).to(self.device)
        self.target_sr = 16000 # Wav2Vec2 required sample rate
        print("Transcription model loaded successfully.")

    def transcribe(self, audio_path):
        """
        Transcribes a given audio file.
        """
        # The check below now works because 'os' is imported
        if not audio_path or not os.path.exists(audio_path):
            print(f"Error: Invalid or non-existent audio path for transcription: {audio_path}")
            return "Error: Invalid audio path provided."
            
        print(f"Transcribing audio file: {audio_path}")
        try:
            # Load and resample audio
            speech_array, _ = librosa.load(audio_path, sr=self.target_sr)
            
            # Process audio array
            input_values = self.processor(speech_array, sampling_rate=self.target_sr, return_tensors="pt").input_values
            input_values = input_values.to(self.device)

            # Perform inference
            with torch.no_grad():
                logits = self.model(input_values).logits

            # Decode output
            predicted_ids = torch.argmax(logits, dim=-1)
            transcription = self.processor.batch_decode(predicted_ids)[0]
            
            print(f"Transcription result: {transcription}")
            return transcription.lower()

        except Exception as e:
            print(f"An error occurred during transcription: {e}")
            return "Failed to transcribe audio."