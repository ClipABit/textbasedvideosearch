import streamlit as st
import tempfile, os

from utils import split_video_ffmpeg, get_video_length 
from embeddings import generate_embeddings_for_dir, search_videos_by_text

# --- Streamlit App ---
st.title("Video File Semantic Search")


st.write("Configure video parameters using the sidebar drawer on the left.")

# Sidebar Drawer
with st.sidebar:
    st.header("Configuration")


    # File upload 
    uploaded_file = st.file_uploader(
            "Upload a video file",
            type=["mp4", "avi", "mov", "mkv", "webm"],
            help="Upload your video file for processing."
    )


    # Number input for the length of chunks in seconds
    chunk_length = st.number_input(
            "number of seconds",
            min_value = 1,
            max_value = 10,
            value = 3,
            step = 1,
            help = "select the length of the video chunks."
        )

    # dropdown for selecting a video embedding model
    embedding_model = st.selectbox(
            "select video embedding model",
            options=[
                "clip",
            ],
            index=0,
            help="choose which model to use for generating video embeddings."
        )

    output_dir = st.text_input(
        "Output directory",
        value=os.path.expanduser(f"~/{uploaded_file.name.split('.')[0]}"),
        help="Where to save all chunks"
        )

    st.markdown("---")
    st.write("Adjust the settings above and view results on the main page.")

if uploaded_file:
    st.video(uploaded_file)
    input_path = os.path.join(os.getcwd(), uploaded_file.name)

    # Save the uploaded video
    with open(input_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    if st.button("Split Video into Chunks"):
        os.makedirs(output_dir, exist_ok=True)
        st.info(f"Saving to: {os.path.abspath(output_dir)}")

        try:
            split_video_ffmpeg(input_path, output_dir, chunk_length)

            # Generate embeddings
            st.info("Generating embeddings...")
            embeddings = generate_embeddings_for_dir(output_dir, embedding_model)
            st.session_state["embeddings"] = embeddings  # save for later searches
            st.success(f"✅ Done! Chunks saved in: {os.path.abspath(output_dir)}")
        except Exception as e:
            st.error(f"Error: {e}")


if "embeddings" in st.session_state:
    st.markdown("---")
    st.header("Search your video semantically")

    # Text query input
    text_query = st.text_input(
        "Enter a text description to search for:",
        placeholder="e.g. a person riding a bike, someone cooking, a dog running..."
    )

    # Number of results to display
    top_k = st.slider(
        "Number of top results to show:",
        min_value=1,
        max_value=10,
        value=5,
    )

    if st.button("Search"):
        try:
            with st.spinner("Searching for relevant clips..."):
                results = search_videos_by_text(
                    text_query,
                    st.session_state["embeddings"],
                    model=embedding_model,
                    top_k=top_k
                )

            st.success("✅ Search complete!")
            st.markdown("### Top matching video chunks:")

            for rank, (fname, score) in enumerate(results, 1):
                file_path = os.path.join(output_dir, fname)
                if os.path.exists(file_path):
                    st.write(f"**{rank}. {fname}** — Similarity: `{score:.4f}`")
                    st.video(file_path)
                else:
                    st.warning(f"⚠️ Missing file: {fname}")

        except Exception as e:
            st.error(f"Search failed: {e}")

else:
    st.info("👆 Upload a video and generate embeddings first before searching.")
