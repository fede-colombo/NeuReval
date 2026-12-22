import setuptools

with open("README.md", "r") as fh:
    long_description = fh.read()

setuptools.setup(
    name="neureval",
    version="1.2.0",
    author="Federica Colombo",
    author_email="fcolombo.italia@gmail.com",
    description="Stability-based relative clustering validation algorithm for neuroimaging data",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/fede-colombo/NeuReval",
    download_url="https://github.com/fede-colombo/NeuReval/releases/tag/v1.2.0",
    packages=setuptools.find_packages(),
    classifiers=[
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Programming Language :: Python :: 3.13",
        "Programming Language :: Python :: 3.14",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
    install_requires=["numpy",
                      "scipy",
                      "scikit-learn>=1.8",
                      "umap-learn",
                      "matplotlib",
                      "joblib",
                      "pandas",
                      "openpyxl"],
    python_requires='>=3.11',
)