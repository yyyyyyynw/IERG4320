# src/separation.py
import os
import subprocess

def separate_vocals_demucs(audio_path, output_dir='output'):
    """
    Separates vocals from an audio file using the Demucs library via command-line.
    """
    print("Starting vocal separation with Demucs...")
    os.makedirs(output_dir, exist_ok=True)

    # Define the command to run Demucs
    command = [
        "python", "-m", "demucs.separate",
        "-n", "htdemucs",
        "--two-stems", "vocals",
        "-o", output_dir,
        audio_path
    ]
    
    try:
        # Execute the command
        # Using capture_output=True to hide Demucs's verbose logging from the main console
        result = subprocess.run(command, check=True, capture_output=True, text=True)
        print(result.stdout) # Print stdout for debugging if needed

        # Construct the expected path for the output vocal file
        audio_filename = os.path.splitext(os.path.basename(audio_path))[0]
        vocal_path = os.path.join(output_dir, "htdemucs", audio_filename, "vocals.wav")

        if os.path.exists(vocal_path):
            print(f"Vocal separation successful. Vocals saved to: {vocal_path}")
            return vocal_path
        else:
            print(f"Error: Demucs ran, but the vocal file was not found at {vocal_path}")
            return None
            
    except subprocess.CalledProcessError as e:
        # Log detailed error information if the command fails
        print("An error occurred while running Demucs.")
        print(f"Command failed with exit code {e.returncode}")
        print(f"Stderr: {e.stderr}")
        return None
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
        return None