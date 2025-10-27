from embeddings import generate_clip_embedding, generate_videomae_embedding

if __name__ == "__main__":
    test_video = "../test_vid.mp4"

    print("\n--- CLIP ---")
    clip_video_embeddings, clip_frame_embeddings = generate_clip_embedding(test_video)
    print("CLIP embedding shape; video: ", clip_video_embeddings.shape, "frames: ", clip_frame_embeddings.shape)

#    print("\n--- VideoMAE ---")
#    mae_video_embeddings, mae_frame_embeddings = generate_videomae_embedding(test_video)
#    print("VideoMAE embedding shape; video: ", mae_video_embeddings.shape, "frames: ", mae_frame_embeddings.shape)
