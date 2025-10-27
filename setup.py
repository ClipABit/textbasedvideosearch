from setuptools import setup, find_packages

setup(
    name="video_search",
    version="0.1.0",
    author="Sujash Nayak",
    description="A small package for splitting and embedding videos",
    packages=find_packages(where="src"),  # Automatically finds 'src' and submodules
    package_dir={"":"src"},
    python_requires=">=3.8",
    install_requires=[
        "ffmpeg-python",
        "streamlit",
        "torch",
        "torchvision",
        "transformers",
        "pillow",
        "opencv-python",
    ],
)
