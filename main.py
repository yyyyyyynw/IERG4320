# main.py

import os
import argparse
import pandas as pd
from src.separation import separate_vocals_demucs
from src.transcription import AudioTranscriber
from src.evaluation import calculate_wer
from src.visualization import plot_waveform, plot_wer_comparison

# --- Constants ---
OUTPUT_DIR = "output_cli" # Use a different output dir to avoid conflicts
FINETUNED_MODEL_PATH = "./models/my_finetuned_model"
BASE_MODEL_NAME = "facebook/wav2vec2-base-960h"

def main():
    parser = argparse.ArgumentParser(description="Lyric Extractor and Evaluator CLI.")
    parser.add_argument("audio_path", type=str, help="Path to the input audio file.")
    parser.add_argument("--metadata_path", type=str, default="my_custom_dataset/metadata.csv", help="Path to metadata CSV for ground truth lookup.")
    
    args = parser.parse_args()

    # 0. Setup
    if not os.path.exists(args.audio_path):
        print(f"Error: Audio file not found at {args.audio_path}")
        return

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    ground_truth = None
    if os.path.exists(args.metadata_path):
        metadata_df = pd.read_csv(args.metadata_path)
        # Create a full path column for easier matching
        metadata_df['file_name_full'] = metadata_df['file_name'].apply(
            lambda x: os.path.join(os.path.dirname(args.metadata_path), x)
        )
        entry = metadata_df[metadata_df['file_name_full'] == os.path.abspath(args.audio_path)]
        if not entry.empty:
            ground_truth = entry.iloc[0]['sentence']
            print(f"Found ground truth: '{ground_truth}'")
        else:
            print(f"Warning: No ground truth found for {args.audio_path}.")
    else:
        print(f"Warning: Metadata file not found. Cannot calculate WER.")

    # 1. Visualize Input
    plot_waveform(args.audio_path, os.path.join(OUTPUT_DIR, "1_original_waveform.png"), "Original Song Waveform")

    # 2. Vocal Separation
    print("\n--- Step 2: Vocal Separation ---")
    vocal_path = separate_vocals_demucs(args.audio_path, OUTPUT_DIR)
    if not vocal_path:
        return

    # 3. Visualize Intermediate Result
    plot_waveform(vocal_path, os.path.join(OUTPUT_DIR, "2_vocal_waveform.png"), "Separated Vocals Waveform")

    # 4. Transcription
    print("\n--- Step 4: Transcription ---")
    base_transcriber = AudioTranscriber(model_name=BASE_MODEL_NAME)
    base_lyrics = base_transcriber.transcribe(vocal_path)
    
    finetuned_lyrics = None
    if os.path.exists(FINETUNED_MODEL_PATH):
        finetuned_transcriber = AudioTranscriber(model_name=FINETUNED_MODEL_PATH)
        finetuned_lyrics = finetuned_transcriber.transcribe(vocal_path)
    else:
        print(f"\nWarning: Fine-tuned model not found.")

    # 5. Evaluation
    if ground_truth:
        print("\n--- Step 5: Performance Evaluation ---")
        base_wer = calculate_wer(ground_truth, base_lyrics)
        print(f"Base Model WER: {base_wer:.2%}")

        if finetuned_lyrics:
            finetuned_wer = calculate_wer(ground_truth, finetuned_lyrics)
            print(f"Fine-tuned Model WER: {finetuned_wer:.2%}")
            plot_wer_comparison(base_wer, finetuned_wer, os.path.join(OUTPUT_DIR, "3_wer_comparison.png"))
    
    print(f"\nProcessing complete. Check the '{OUTPUT_DIR}' directory.")

if __name__ == "__main__":
    main()