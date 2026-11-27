# app.py
import os
import gradio as gr
import time
import shutil

# 1. Import project modules
from src.separation import separate_vocals_demucs
from src.transcription import AudioTranscriber
from src.evaluation import calculate_wer
from src.visualization import plot_waveform, plot_wer_comparison

# 2. Global settings and model loading
print("="*30)
print("Initializing Web Service... This may take a moment.")
print("="*30)

# --- Constants ---
OUTPUT_DIR = "output_webapp"
FINETUNED_MODEL_PATH = "./models/my_finetuned_model"
BASE_MODEL_NAME = "facebook/wav2vec2-base-960h"

# --- Create output directory ---
os.makedirs(OUTPUT_DIR, exist_ok=True)

# --- Load transcription models once at startup ---
print("\n--- Loading Base Model ---")
base_transcriber = AudioTranscriber(model_name=BASE_MODEL_NAME)

finetuned_transcriber = None
if os.path.exists(FINETUNED_MODEL_PATH):
    print("\n--- Loading Fine-tuned Model ---")
    finetuned_transcriber = AudioTranscriber(model_name=FINETUNED_MODEL_PATH)
else:
    print(f"\nWarning: Fine-tuned model not found at {FINETUNED_MODEL_PATH}.")

print("\nInitialization Complete. Web service is ready.")
print("="*30)


# 3. Define the core processing function
def process_song(audio_file, ground_truth_text):
    """
    Main function to process an uploaded audio file.
    It orchestrates separation, transcription, evaluation, and visualization.
    """
    if audio_file is None:
        return (None, None, None, "Please upload an audio file first.", "", None, "Error: No audio file provided.")

    # Create a unique subdirectory for this request
    request_id = str(int(time.time()))
    request_output_dir = os.path.join(OUTPUT_DIR, request_id)
    os.makedirs(request_output_dir, exist_ok=True)
    
    original_audio_path = audio_file
    log_messages = "Processing started...\n"

    # Step 1: Visualize original audio
    log_messages += "1. Generating original audio waveform...\n"
    original_waveform_path = os.path.join(request_output_dir, "1_original_waveform.png")
    plot_waveform(original_audio_path, original_waveform_path, "Original Song Waveform")
    
    # Step 2: Separate vocals
    log_messages += "2. Separating vocals (this may take a few minutes)...\n"
    vocal_path = separate_vocals_demucs(original_audio_path, request_output_dir)
    
    if not vocal_path:
        log_messages += "Error: Vocal separation failed. Check console logs.\n"
        return (original_waveform_path, None, None, "", "", None, log_messages)
    
    log_messages += f"   Vocal separation successful.\n"

    # Step 3: Visualize separated vocals
    log_messages += "3. Generating vocals waveform...\n"
    vocal_waveform_path = os.path.join(request_output_dir, "2_vocal_waveform.png")
    plot_waveform(vocal_path, vocal_waveform_path, "Separated Vocals Waveform")

    # Step 4: Transcribe lyrics
    log_messages += "4. Transcribing with base model...\n"
    base_lyrics = base_transcriber.transcribe(vocal_path)
    log_messages += f"   Base model result: {base_lyrics}\n"
    
    finetuned_lyrics = "Fine-tuned model not loaded."
    if finetuned_transcriber:
        log_messages += "5. Transcribing with fine-tuned model...\n"
        finetuned_lyrics = finetuned_transcriber.transcribe(vocal_path)
        log_messages += f"   Fine-tuned model result: {finetuned_lyrics}\n"

    # Step 5: Evaluate performance and visualize
    wer_comparison_path = None
    if ground_truth_text and ground_truth_text.strip():
        log_messages += "6. Calculating Word Error Rate (WER)...\n"
        base_wer = calculate_wer(ground_truth_text, base_lyrics)
        log_messages += f"   Base model WER: {base_wer:.2%}\n"

        if finetuned_transcriber:
            finetuned_wer = calculate_wer(ground_truth_text, finetuned_lyrics)
            log_messages += f"   Fine-tuned model WER: {finetuned_wer:.2%}\n"
            
            wer_comparison_path = os.path.join(request_output_dir, "3_wer_comparison.png")
            plot_wer_comparison(base_wer, finetuned_wer, wer_comparison_path)
            log_messages += "   WER comparison plot generated.\n"
    else:
        log_messages += "Ground truth not provided, skipping WER calculation.\n"

    log_messages += "\nProcessing complete!"
    
    # Return all results in the correct order for the UI
    return (
        original_waveform_path,
        vocal_path,
        vocal_waveform_path,
        base_lyrics,
        finetuned_lyrics,
        wer_comparison_path,
        log_messages
    )


# 4. Create and launch the Gradio interface
with gr.Blocks() as iface:
    gr.Markdown("# IERG4320 Project: Lyric Extraction from Songs")
    gr.Markdown(
        "**Instructions:**\n"
        "1. Upload an audio file (e.g., `.mp3`, `.wav`).\n"
        "2. (Optional) Enter the correct lyrics in the textbox below to calculate Word Error Rate (WER).\n"
        "3. Click `Start Processing` and wait for the results."
    )

    with gr.Row():
        with gr.Column(scale=1):
            audio_input = gr.Audio(type="filepath", label="Upload Song File")
            gt_input = gr.Textbox(lines=5, label="Enter Correct Lyrics (Optional)", placeholder="Enter ground truth lyrics here...")
            submit_btn = gr.Button("Start Processing", variant="primary")
        
        with gr.Column(scale=2):
            log_output = gr.Textbox(label="Processing Log", lines=10, interactive=False)

    gr.Markdown("---")
    gr.Markdown("## Processing Results")

    with gr.Row():
        original_waveform_output = gr.Image(label="1. Original Audio Waveform")
        vocal_waveform_output = gr.Image(label="3. Vocals Waveform")
        wer_plot_output = gr.Image(label="5. Model Performance (WER)")

    # This component directly fulfills the requirement to show the intermediate vocal result
    vocal_audio_output = gr.Audio(label="2. Intermediate Result: Separated Vocals")

    with gr.Row():
        base_lyrics_output = gr.Textbox(label="4a. Base Model Lyrics", lines=5, interactive=False)
        finetuned_lyrics_output = gr.Textbox(label="4b. Fine-tuned Model Lyrics", lines=5, interactive=False)

    # Connect the button to the function and UI components
    submit_btn.click(
        fn=process_song,
        inputs=[audio_input, gt_input],
        outputs=[
            original_waveform_output,
            vocal_audio_output,
            vocal_waveform_output,
            base_lyrics_output,
            finetuned_lyrics_output,
            wer_plot_output,
            log_output
        ]
    )

if __name__ == "__main__":
    # Launch the web application
    iface.launch()