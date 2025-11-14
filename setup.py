from setuptools import setup, find_packages

setup(
    name="spelke_bench",
    version="0.1.0",
    packages=find_packages(),
    description="SpelkeBench: A benchmark for evaluating Spelke segment extraction",
    long_description=open("README.md").read(),
    long_description_content_type="text/markdown",
    author="Stanford NeuroAI Lab",
    author_email="",
    url="https://github.com/neuroailab/SpelkeBench",
    install_requires=[
        # "numpy==1.26.4",
        # "torch==2.1.2",
        # "torchvision",
        # "h5py",
        # "opencv-python",
        # "matplotlib",
        # "scikit-image",
        # "scikit-learn",
        # "scipy",
        # "tqdm",
        # "pillow",
        # "importlib-metadata",
    ],
    python_requires=">=3.8",
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
    ],
    entry_points={
        "console_scripts": [
            "spelkebench-infer = spelke_bench.run_inference:main",
            "spelkebench-launch = spelke_bench.run_inference_parallel:main",
            "spelkebench-evaluate = spelke_bench.evaluate_folder:main"
        ]
    },
    include_package_data=True,
    zip_safe=False,
)