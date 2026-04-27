import sounddevice as sd
import scipy.io.wavfile as wav
import os
import argparse
import time


def record_audio(
    duration: int,
    sample_rate: int,
    filename: str,
    input_device: int | None = None,
) -> None:
    """Record mono audio for `duration` seconds and save as WAV."""
    print(f"Recording for {duration} seconds... (Press Ctrl+C to stop early)")
    try:
        recording = sd.rec(
            int(duration * sample_rate),
            samplerate=sample_rate,
            channels=1,
            dtype="float32",
            device=input_device,
        )
        sd.wait()
        wav.write(filename, sample_rate, recording)
        print(f"Saved recording to {filename}")
    except KeyboardInterrupt:
        print("\nRecording stopped by user.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Record audio for anomaly detection dataset.")
    parser.add_argument("--duration", type=int, default=60, help="Duration of recording in seconds")
    parser.add_argument("--sr", type=int, default=16000, help="Sample rate (default 16000 for ML tasks)")
    parser.add_argument(
        "--type",
        choices=["training", "testing"],
        default="training",
        help="Type of data (folder destination)",
    )
    parser.add_argument("--name", type=str, required=True, help="Prefix name for the output file")

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    os.makedirs(f"audio/{args.type}_audio", exist_ok=True)
    timestamp = int(time.time())
    file_path = f"audio/{args.type}_audio/{args.name}_{timestamp}.wav"

    record_audio(args.duration, args.sr, file_path)


if __name__ == "__main__":
    main()
