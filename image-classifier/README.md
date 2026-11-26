# Image Classifier

**Team:** [Student A name] and [Student B name]

## Description
A web app where you upload a photo and a pretrained AI model identifies what is in it. The top 5 guesses
with confidence scores are shown, and every result is saved in a database so you can browse, reopen, or
delete previous predictions at any time (including after restarting the app).

**Workflow:** upload image -> AI classification -> saved to SQLite (+ image file on disk) -> results shown on the page -> history page loads saved records.

## Tools and AI model
| Part | Choice |
|---|---|
| Frontend | Single HTML page with plain JavaScript (`templates/index.html`) |
| Backend | Python 3 + Flask (`app.py`) |
| Database | SQLite file `classifier.db` (table `predictions`) |
| AI model | **MobileNetV2** trained on ImageNet (1,000 categories), open-source ONNX version from the ONNX Model Zoo |
| Inference | ONNX Runtime on CPU, fully local: **no API key and no internet needed after setup** |
| AI coding assistant | Claude (used to generate and revise the code) |

## What is stored
- `predictions` table: id, saved file name, original file name, top label, top confidence, top-5 results (JSON), timestamp.
- Uploaded images are saved in the `uploads/` folder; the database stores the reference to each file.

## How to run
```bash
# 1. (optional) create a virtual environment
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

# 2. install dependencies
pip install -r requirements.txt

# 3. one-time download of the model (~14 MB) and ImageNet labels
python setup_model.py

# 4. start the app
python app.py
```
Open http://127.0.0.1:5000 in your browser.

**Trying it:** upload any photo of an animal, vehicle, food, or everyday object (JPG/PNG/etc.). Refresh the page
or stop and restart `python app.py` and the history is still there.

### Manual model download
If `setup_model.py` fails (for example on a school network), download these two files by hand and put them in the `models/` folder:
- `mobilenetv2-12.onnx` from the ONNX Model Zoo (github.com/onnx/models, folder `validated/vision/classification/mobilenet/model`)
- `imagenet_classes.txt` (one ImageNet class name per line, 1,000 lines, in standard ImageNet order)

### Run the tests
```bash
python tests/test_app.py
```
These test the upload, save, history, delete, and error handling using a stand-in classifier, so the model is not required.

## Contributions
- **[Student A]:** [e.g., backend, database, API routes]
- **[Student B]:** [e.g., frontend page, model integration, testing]

## Known limitations
- The model only knows the 1,000 ImageNet categories, so it cannot recognize things outside them (people, specific brands, text, etc.) and will give its closest guess with low confidence.
- Some ImageNet categories are very fine-grained (e.g., many dog breeds) and may be confused.
- Runs on CPU, so each classification takes a fraction of a second to a second or two.
- No user accounts: all saved predictions are shared by anyone using the same running copy of the app.
- Flask's built-in development server is used, not a production server.

## Graduate enhancement
Not applicable (undergraduate team).
