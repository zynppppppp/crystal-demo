# Crystal microscopy

Streamlit implementation of classical image processing for phenylglycine detection in cephalexin crystals.

## Run

Use Python 3.12 and run these commands in the repository root.

```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

For Streamlit Community Cloud select this repository, the main branch and app.py. Keep the raw directory and frames.json next to app.py. The application needs no API keys.

## Images and evaluation

The application ships with 30 original PNG frames, including 9 test frames. Uncheck Test images only to show development frames. Uncheck Bundled images only to browse all 650 dataset entries. Missing frames load by HTTP range request to the original Kaggle archive on demand. If the server declines a request, switch back to bundled images. You may also put the complete raw folders under raw/with_impurity and raw/without_impurity.

The archive index references version 1. Each remote image is checked against its stored ZIP CRC before decoding. Files submitted through Upload go to the Streamlit server for processing and are not added to the repository. Use only images you have permission to process.

The live cutoff is 7,882 full-resolution pixels. Area coverage describes the fraction of the full image inside qualifying regions. It does not quantify chemical concentration. The 94.50% study accuracy refers to the original 327-image test set. Filter experiments use a fixed cutoff on development frames.

## Dataset attribution

Original unmodified images from [Crystallization impurity detection](https://www.kaggle.com/datasets/opencrystaldata/cephalexin-reactive-crystallization), OpenCrystalData, version 1. The images are distributed under [Creative Commons Attribution-ShareAlike 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Filter previews and overlays are processed views of these images.

Dataset paper: Barhate et al. (2024), OpenCrystalData, Digital Chemical Engineering 11, 100150.
