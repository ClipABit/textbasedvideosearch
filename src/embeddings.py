import os
import torch
import torch.nn.functional as F
import numpy as np
import cv2
from PIL import Image
from transformers import (
    CLIPModel,
    CLIPProcessor,
    VideoMAEModel,
    VideoMAEImageProcessor,
)

from utils import extract_frames

# ====================================================
# Global model cache — only loads once per session
# ====================================================

_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# CLIP
_CLIP_MODEL = None
_CLIP_PROCESSOR = None

# VideoMAE
_VIDEOMAE_MODEL = None
_VIDEOMAE_PROCESSOR = None

# ====================================================
# Methods to load the global vars when needed
# ====================================================
def get_clip_model():
    """Lazily load and return CLIP model + processor."""
    global _CLIP_MODEL, _CLIP_PROCESSOR
    if _CLIP_MODEL is None or _CLIP_PROCESSOR is None:
        print("Loading CLIP model into memory...")
        _CLIP_MODEL = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(_DEVICE)
        _CLIP_PROCESSOR = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    return _CLIP_MODEL, _CLIP_PROCESSOR


def get_videomae_model():
    """Lazily load and return VideoMAE model + processor."""
    global _VIDEOMAE_MODEL, _VIDEOMAE_PROCESSOR
    if _VIDEOMAE_MODEL is None or _VIDEOMAE_PROCESSOR is None:
        print("Loading VideoMAE model into memory...")
        _VIDEOMAE_MODEL = VideoMAEModel.from_pretrained("MCG-NJU/videomae-base").to(_DEVICE)
        _VIDEOMAE_PROCESSOR = VideoMAEImageProcessor.from_pretrained("MCG-NJU/videomae-base")
    return _VIDEOMAE_MODEL, _VIDEOMAE_PROCESSOR



# ====================================================
# Text Embeddings Generators
# ====================================================
def generate_clip_text_embedding(query: str) -> torch.Tensor:
    model, processor = get_clip_model()

    inputs = processor(text=[query], return_tensors="pt").to(_DEVICE)

    with torch.no_grad():
        text_features = model.get_text_features(**inputs)
        text_features /= text_features.norm(p=2, dim=-1, keepdim=True)
    
    return text_features.cpu().squeeze(0)


# ====================================================
# Video Embeddings Generators
# ====================================================
def generate_clip_embedding (video_path: str, num_frames: int = 8) -> tuple[torch.Tensor, torch.Tensor]:
    """
        Generate embeddings for a video using the Open AI CLIP Model

        Args:
            video_path (str): Path to a directory containing video to embed (e.g., .mp4)
            num_frames (int): Number of frames to sample evenly accross the video.

        Returns:
            dict[str, torch.Tensor]: A dictionary mapping each chunk filename to its embedding tensor.

    """

    model, processor = get_clip_model()
    frames = extract_frames(video_path, num_frames)
    inputs = processor(images=frames, return_tensors="pt", size=224).to(_DEVICE)

    with torch.no_grad():
        frame_features = model.get_image_features(**inputs)
        frame_features = frame_features / frame_features.norm(p=2, dim=-1, keepdim=True)

    video_embedding = frame_features.mean(dim=0)
    video_embedding = video_embedding / video_embedding.norm(p=2, dim=-1, keepdim=True)

    print(f"Generated CLIP embeddings for {video_path}")
    return video_embedding.cpu(), frame_features.cpu()

def generate_videomae_embedding (video_path: str, num_frames: int = 16) -> tuple[torch.Tensor, torch.Tensor]:
    """
        Generate a video embedding using a pretrained VideoMAE model. This model requires 16 frames minimum

        Args:
            video_path (str): Path to video file.
            num_frames (int): Number of frames to sample.

        Returns:
            torch.Tensor: Normalized embedding vector for the entire video.
    """

    model, processor = get_videomae_model()

    # Get frames and prepare them for the model
    frames = extract_frames(video_path, num_frames=num_frames)
    inputs = processor(frames, return_tensors="pt", size=224).to(_DEVICE)

    with torch.no_grad():
        outputs = model(**inputs)
        last_hidden_state = outputs.last_hidden_state  # shape: (batch, num_patches, hidden_dim)

    batch_size, num_patches, hidden_dim = last_hidden_state.shape
    patches_per_frame = num_patches // num_frames

    frame_tokens = last_hidden_state.view(batch_size, num_frames, patches_per_frame, hidden_dim)
    
    frame_embeddings = frame_tokens.mean(dim=2)
    frame_embeddings /= frame_embeddings.norm(p=2, dim=-1, keepdim=True)


    # Average pool across temporal/spatial dimensions to get a single embedding
    video_embedding = last_hidden_state.mean(dim=(1))
    video_embedding = video_embedding / video_embedding.norm(p=2, dim=-1, keepdim=True)

    print(f"Generated VideoMAE embedding for {video_path}")
    return video_embedding.cpu().squeeze(0), frame_embeddings.cpu().squeeze(0)



def generate_embeddings_for_dir(directory: str, model: str) -> dict[str, dict[str, torch.Tensor]]:
    """
        Generate embeddings for all video chunks in a directory.

        Args:
            directory (str): Path to the directory containing the video chunks
            model (str): the model to use for generating embeddings

        Returns: 
            dict[str, dict[str, torch.Tensor]]: A dictionarry mapping video filenames to their embeddings:
            {
                "test_vid_part001.mp4: {
                    "video_embedding": torch.Tensor,
                    "frame_embeddings": torch.Tensor
                },
                ...
            }
    """


    results = {}

    video_files = [
            f for f in os.listdir(directory)
            if f.lower().endswith(".mp4")
    ]


    for filename in sorted (video_files):

        video_path = os.path.join(directory, filename)
        print(f"Processing {filename}...")

        try:
            if model == "clip":
                video_emb, frame_embs = generate_clip_embedding(video_path)
            elif model == "videomae":
                video_emb, frame_embs = generate_videomae_embedding(video_path)

            results[filename] = {
                    "video_embedding": video_emb,
                    "frame_embeddings": frame_embs,
            }
        
        except Exception as e:
            print(f"⚠️ Failed to process {filename}: {e}")

    print(f"\nCompleted embedding generation for {len(results)} videos.")
    return results

def normalize_cosine_distance(n: float) -> float:
    """
    Normalize result from cosine similarity check using a sigmoid transformation.
    
    Args:
        n: float [0,2] (0 = perfectly similar, 1 = orthogonal, 2 = perfectly dissimilar)
        
    Returns:
        float: Normalized similarity score [0, 1] where:
            - 1.0 = perfectly similar
            - ~0.2 = orthogonal (no correlation)
            - ~0.0 = perfectly dissimilar
    """ 
    import numpy as np
    assert(0 <= n <= 2)
    
    # Sigmoid transformation parameters
    k = 10  # Controls steepness of the curve
    shift = 0.86  # Shift to center the sigmoid 

    return 1 / (1 + np.exp(k * (n - shift)))

def search_videos_by_text(
    text_query: str,
    video_embeddings: dict[str, dict[str, torch.Tensor]],
    model: str = "clip",
    top_k: int = 5
) -> list[tuple[str, float]]:
    """
    Search for the most relevant videos given a text query.
    """
    # --- Get text embedding ---
    if model == "clip":
        text_emb = generate_clip_text_embedding(text_query)
    elif model == "videomae":
        raise NotImplementedError("VideoMAE does not support text queries directly.")
    else:
        raise ValueError("Invalid model. Choose 'clip' or 'videomae'.")

    # --- Stack all video embeddings ---
    video_names = list(video_embeddings.keys())
    video_embs = torch.stack([video_embeddings[name]["video_embedding"] for name in video_names])

    # --- Compute cosine similarity and convert to distances ---
    cosine_sims = F.cosine_similarity(video_embs, text_emb.unsqueeze(0))
    cosine_distances = 1 - cosine_sims  # range [0, 2]

    # --- Apply sigmoid-based normalization ---
    normalized_scores = [normalize_cosine_distance(d.item()) for d in cosine_distances]

    # --- Rank results ---
    top_indices = np.argsort(normalized_scores)[::-1][:top_k]  # highest similarity first
    ranked_results = [(video_names[i], normalized_scores[i]) for i in top_indices]

    print(f"\nTop {len(ranked_results)} results for: '{text_query}'\n")
    for rank, (fname, score) in enumerate(ranked_results, 1):
        print(f"{rank}. {fname} — normalized similarity: {score:.4f}")

    return ranked_results

