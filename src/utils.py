import ffmpeg
import os
import math 


import torch
import cv2
from PIL import Image
import numpy as np

def get_video_length(input_path: str):
    probe = ffmpeg.probe(input_path)
    duration = float(probe['format']['duration'])
    print(f"Video duration: {duration:.2f} seconds")

    return duration


def split_video_ffmpeg(input_path: str, output_dir: str, chunk_length: int):
    """
    Splits an input video path into n-second chunks

    Args:
        input_path (str): Path to input file.
        output_dir (str): Directory to save chunks.
        chunk_length (int): Length of each chunk in seconds.
    """
        
    # Create destination directory
    os.makedirs(output_dir, exist_ok=True)
    base_name = os.path.splitext(os.path.basename(input_path))[0]

    duration = get_video_length(input_path)

    start = 0.0
    part = 1

    while start < duration:
        end = min(start + chunk_length, duration)
        output_path = os.path.join(output_dir, f"{base_name}_part{part:03d}.mp4")

        print(f"Creating chunk {part}: {start:.2f}s -> {end:.2f}s")

        (
            ffmpeg
            .input(input_path, ss=start, to=end)
            .output(output_path, c="copy")
            .run(quiet=True, overwrite_output=True)
        )

        start += chunk_length
        part += 1

    print(f"Done! {part-1} parts saved in '{output_dir}'.")

# ====================================================

def extract_audio(input_path: str, sample_rate: int = 16000) -> np.ndarray:
    """
    Extracts the audio track from a video file using ffmpeg and returns it as a NumPy array.

    Args:
        input_path (str): Path to the input video file.
        sample_rate (int): Target audio sampling rate (default 16 kHz).

    Returns:
        np.ndarray: 1D NumPy array containing audio samples (mono, float32 normalized to [-1, 1]).
    """

    if not os.path.exists(input_path):
        raise FileNotFoundError(f"❌ Input file not found: {input_path}")

    try:
        # Run ffmpeg and pipe the raw PCM audio to stdout
        out, _ = (
            ffmpeg
            .input(input_path)
            .output(
                "pipe:",
                format="s16le",   # 16-bit PCM raw audio
                acodec="pcm_s16le",
                ac=1,              # mono
                ar=sample_rate,    # sampling rate
            )
            .run(capture_stdout=True, capture_stderr=True, quiet=True)
        )

        # Convert byte buffer → numpy array of int16 → normalized float32
        audio = np.frombuffer(out, np.int16).astype(np.float32) / 32768.0

        print(f"Extracted audio from {input_path} | Samples: {len(audio)}, SR: {sample_rate}")
        return audio

    except ffmpeg.Error as e:
        raise RuntimeError(f"FFmpeg error while extracting audio: {e.stderr.decode()}") from e

# ====================================================

def extract_frames(video_path: str, num_frames: int = 8) -> list[Image.Image]:
    """
        Extracts evenly spaced frames from a video file.

        Args:
            video_path (str): Path to the input video file (.mp4, .mov, etc.)
            num_frames (int): Number of frames to extract evenly across the video.

        Returns:
            list[PIL.Image.Image]: A list of RGB frames as PIL Images.
    """

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video file: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        raise ValueError(f"No frames found in video: {video_path}")

    frame_indices = np.linspace(0, total_frames - 1, num_frames, dtype=int, endpoint=True)
    frame_indices = np.clip(np.round(frame_indices), 0, total_frames - 1).astype(int)
    frame_indices = np.unique(frame_indices)
    frames = []

    for idx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        success, frame = cap.read()
        if not success:
            continue

        # Convert BGR (OpenCV) → RGB (PIL)
        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        frames.append(image)

    cap.release()

    # Pad the frames in case there are too few
    while len(frames) < num_frames and frames:
        frames.append(frames[-1].copy())

    if not frames:
        raise ValueError(f"No valid frames extracted from {video_path}")

    print(f"Extracted {len(frames)} frames from {video_path}")
    return frames

# ====================================================
