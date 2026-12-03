# Image Classifier

**Team:** [Student A name] and [Student B name]

## Description
A web app where you upload a photo and a pretrained AI model identifies what is in it. The top 5 guesses
with confidence scores are shown, and every result is saved in a database so you can browse, reopen, or
delete previous predictions at any time (including after restarting the app).

The app has two AI "backends":
- **CLIP (main):** chooses from **tens of thousands of object categories** taken from WordNet, with duplicate and overlapping categories merged (the exact number is printed by `setup_clip.py`).
- **MobileNetV2 (small fallback):** chooses from the 1,000 ImageNet categories; quick to set up.

**Workflow:** upload image -> AI classification -> saved to SQLite (+ image file on disk) -> results shown on the page -> history loads saved records.

## Tools and AI models
| Part | Choice |
|---|---|
| Frontend | Single HTML page with plain JavaScript (`templates/index.html`) |
| Backend | Python 3 + Flask (`app.py`) |
| Database | SQLite file `classifier.db` (table `predictions`, includes which model made each prediction) |
| Main AI model | **CLIP ViT-B/32** (open-source, OpenAI, loaded with Hugging Face `transformers` + PyTorch) |
| Label list | Concrete-object names built from **WordNet** (via NLTK), one per concept, ranked by word frequency (`wordfreq`); people and scientific names removed; overlapping labels merged using CLIP itself |
| Fallback AI model | **MobileNetV2** (ImageNet-1k) via ONNX Runtime |
| AI coding assistant | Claude (used to generate and revise the code) |

No API key is needed. Everything runs locally; the internet is only used for the one-time downloads.

### How CLIP handles tens of thousands of categories
CLIP was trained on image-text pairs, so it can compare an image with *any* text. We turn every label into
the sentence "a photo of a {label}." once, store those vectors in `models/clip_label_embeddings.npy`,
and at upload time compare the image's vector to all of them. No new training is required, and the label list
can be changed by re-running the setup.

### Removing duplicate and overlapping categories
The confidence percentages are a softmax over *all* labels, so near-identical labels ("ear lobe", "earlobe",
"outer ear") split the probability between them and every score looks low. `setup_clip.py` therefore:
1. keeps **one label per WordNet concept** (synonyms are the same concept) and drops spelling variants;
2. **merges labels whose CLIP text embeddings are nearly identical**, keeping the most common word of each group.

`--threshold` controls step 2: lower (e.g. 0.85) merges more and gives fewer, broader categories with higher
confidence; higher (e.g. 0.95) keeps finer categories. Re-running with a new threshold takes seconds because the
slow encoding step is cached. `models/clip_merges.json` lists exactly what was merged into what.

## What is stored
- `predictions` table: id, saved file name, original file name, top label, top confidence, top-5 results (JSON), timestamp, model name.
- Uploaded images are saved in the `uploads/` folder; the database stores the reference to each file.

## How to run

### Option A: CLIP with ~50,000 categories (main)
```bash
python -m venv venv
source venv/bin/activate          # Windows: source venv/Scripts/activate             # Bash

pip install -r requirements.txt
# optional, smaller CPU-only PyTorch (run before the next line):
#   pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-clip.txt

python setup_clip.py              # one time: builds labels, downloads CLIP (~600 MB), encodes labels (a few minutes)
python app.py
```
Open http://127.0.0.1:5000.
- `python setup_clip.py --threshold 0.85` merges more overlapping categories (fast re-run, uses the cache).
- `python setup_clip.py 20000` keeps only the 20,000 most common candidates.
- `python check_setup.py` shows which model the app will use and why.

### Option B: small MobileNetV2 model (1,000 categories)
```bash
pip install -r requirements.txt
python setup_model.py             # one time, ~14 MB
CLASSIFIER_BACKEND=mobilenet python app.py     # Windows PowerShell: $env:CLASSIFIER_BACKEND="mobilenet"; python app.py
```

By default (`CLASSIFIER_BACKEND=auto`) the app uses CLIP if `setup_clip.py` has been run, otherwise MobileNetV2.
The top of the page shows which model is active.

**Trying it:** upload photos of animals, vehicles, food, tools, plants, buildings, or everyday objects. Refresh the page
or stop and restart `python app.py` and the history is still there.

### Manual model download for MobileNet
If `setup_model.py` fails, download `mobilenetv2-12.onnx` (ONNX Model Zoo, `validated/vision/classification/mobilenet/model`)
and `imagenet_classes.txt` (1,000 lines) by hand into the `models/` folder.

### Run the tests
```bash
python tests/test_app.py
python tests/test_clip_logic.py
```
These test upload/save/history/delete/errors, the CLIP scoring math over 50,000 labels, and the label-list builder, using
stand-in data. They do not download or run the real CLIP model or WordNet.

## Contributions
- **[Brian Williams]:** [e.g., backend, database, API routes, frontend page, model integration, testing]

## Known limitations
- Categories come from WordNet, so some are rare words. After merging, the number of categories is whatever `setup_clip.py` prints, not exactly 50,000.
- The merge threshold (default 0.90) is a starting point. Too low merges things you want separate (the largest merges are printed so you can check); too high leaves overlaps and low percentages.
- Confidence is still a softmax over all categories, so it can look modest even for a correct top guess. Look at the ranking, not just the number.
- CLIP is less accurate than a model trained for a small label set on fine-grained or look-alike categories, and can pick obscure words.
- People are intentionally excluded from the label list. Text, logos, and abstract ideas are not covered.
- The first CLIP request after starting the app is slower while the model loads; later ones take about a second on a laptop CPU.
- No user accounts: all saved predictions are shared by anyone using the same running copy of the app.
- Flask's built-in development server is used, not a production server.

## Graduate enhancement
Not applicable (undergraduate team).
