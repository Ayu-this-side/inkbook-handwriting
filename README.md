# Inkbook

Inkbook is a local Flask app that turns an editable transcript into a ruled, handwritten PDF. Start with a scan or type your own text. A printed sample sheet is enough to try the app without training a neural network.

## Why use Qwen3-VL for handwritten notes?

Inkbook’s fine-tuned TrOCR reads one cropped line at a time. Qwen3-VL 2B reads the whole page, so it can use nearby sentences and list structure to interpret unclear handwriting. On one technical note, TrOCR read “convolution” as “nonmalation” and “YOLO” as “HOLD”. Qwen3-VL got both right and preserved all three bullet points.

| Same 39-word photo | Word errors | Character error rate |
| --- | ---: | ---: |
| Fine-tuned TrOCR | 20 (51.3%) | 27.5% |
| Qwen3-VL 2B | 2 (5.1%) | 0.7% |

This single example used unedited output and ignored case, punctuation and line breaks. Qwen3-VL still read “Why” as “way” and “those” as “these”. Review the editable transcript before exporting.

Pages stay on your computer. No paid API or handwriting-specific training is needed for this reader. CPU processing can take minutes per page. **Auto** still uses the existing reader selection, and all four handwriting generators work with either transcript.

## Run locally

**Only for Vision OCR** — Skip these two steps if you plan to type or use another reader.

1. [Download Ollama](https://ollama.com/download) for your operating system, install it and keep it running.
2. Open a new terminal or PowerShell window and run `ollama pull qwen3-vl:2b` once to download the model.

**Start Inkbook**

Use Python 3.13 from the project directory. On Windows, run these commands in PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

Open [Inkbook](http://127.0.0.1:5132). On macOS or Linux use .venv/bin/python in place of the Windows interpreter path.

1. Print [Sample.pdf](Sample.pdf). Write one character per box in dark ink. Scan upright and crop to the paper edges.
2. Upload the completed sheet under **Handwriting settings**. Multiple sheets add variations.
3. Upload a PDF, PNG or JPEG. To use Qwen, select **Vision OCR · Qwen3-VL** in the **Reader** menu. **Auto** does not select Qwen. Click **Read file** to replace the transcript, or type directly into the transcript box.
4. Correct recognition errors. The live preview refreshes after a short pause. Open **Handwriting settings** to change the model or attach a sample sheet.
5. Move **Letter spacing** to adjust gaps inside words and **Word spacing** to change the gap between words. **Ink intensity** adjusts every page from 40% to 160%. **Stroke smoothness** rounds uneven edges across all pages. Set it to 0% for the previous rendering or increase it toward 100% for softer curves. **Reset sliders** restores Option D (55% smoothness, a 46% blend of rounded contours with softened strokes), balanced ink at 100%, calibrated letter spacing and 6-point word spacing.
6. Use **Previous** and **Next** to review longer documents. **Download PDF** saves the exact PDF used for the live preview.

The letter slider changes spacing in 0.15-point increments. Saved word samples use estimated letter boundaries, so large adjustments may separate joined strokes. With a completed sheet, the app adjusts the positions of the individual glyphs instead.

The app accepts up to 40 MB per request, 20 pages per PDF and 12,000 transcript characters. OCR can misread cursive. Equations, diagrams and the source layout are not reconstructed.

## Optional neural profile

The public repository contains the training code and example annotations. Personal photos, extracted handwriting and trained weights are excluded. Training requires manual annotation and is specific to the page layout.

- Put your own notebook images in the data folder as page-1.png, page-2.png and so on. Use consecutive page numbers.
- Replace the labels in train.py and extra.txt with your own rows. Each row gives a page number, baseline in pixels, scale relative to a 30-pixel writing height, then space-separated word:left:right intervals. Coordinates start at the top left. For example, `1 343 1 Use:166:212` labels one word on the first page. Keep extra.txt empty if unused.
- Put a separate image in data/alphabet.png. Adjust the column centers, baselines and crop exceptions in alphabet.py to your image. The three columns contain lowercase letters, uppercase letters, and digits with punctuation in the order defined by chars. This custom image uses a different layout from Sample.pdf.

With the project environment active, run the following from the repository root.

```sh
python -m pip install torch
python alphabet.py
# Inspect glyphcheck.png and adjust crops before continuing.
python train.py
python neural.py
python demo.py
```

Training overwrites local model files. Back up any existing profile first. The segmentation step fits letter widths and finds cuts through low-ink regions. The neural network learns to predict character images using neighboring letters. The renderer reuses sampled whole words when available and generates unfamiliar words character by character. Joins and stroke quality can vary.

Restart the server with natural.npz and decoder.npz beside app.py. Leave the sample field empty to use the local model. The demo exports Example.pdf and a cropped preview.

## Checks and privacy

Run `python test_app.py` for a synthetic sheet, multipage PDF export and OCR smoke checks. Inspect the printed OCR results and preview.png. This does not measure handwriting similarity.

The development server runs on localhost. Keep personal samples and model files private. Only process material you have permission to use.

On Windows, double-click Start.cmd to open Inkbook on port 5132. Keep its server window open.
## Compare ANN and CNN + LSTM

With the original training steps complete and PyTorch installed, run `python hybrid.py`, then `python compare.py`. The first command fits fresh comparison models using one fixed word split and saves predictions to benchmark.npz. It then trains the full bidirectional LSTM with a convolutional image decoder in data/hybrid.pt. The original ANN stays in decoder.npz. The second command prints errors and ink overlap and creates Comparison.png.

The evaluation uses existing character cuts normalized to 16 by 49 pixels. The cuts were prepared before splitting, so these are generator-only scores, not independent page tests. The two comparison models use the same word split, batch size and update count. The first six distinct test words of length four through eight are displayed. The bottom rows use the full models with word retrieval disabled. In the app, the local model selector changes generation for words absent from the saved word library. Uploaded sample sheets bypass both models.


## Standalone CNN

Run python cnn.py after preparing aligned.npz, data/alphabet.png and benchmark.npz. This fits a held-out model for 1,000 updates and a fresh local model for 1,200 updates. A 1D convolution reads neighboring character embeddings and a 2D convolutional decoder generates ink masks. No recurrent layer is used. Run python cnn_compare.py with the previous benchmark files to compare raw predictions, or python check_cnn.py to test PDF generation. Like ANN and CNN + LSTM, the app uses saved words when available and a blend of isolated and contextual predictions for new words.


## Standalone RNN

Run python rnn.py with the same prerequisites as cnn.py. The bidirectional vanilla tanh RNN feeds a dense image decoder. It trains separate evaluation and full checkpoints. Run python rnn_compare.py with the other saved benchmark predictions to generate RNN-comparison.png. The local app uses the full model for new words when RNN is selected. Known words may come from the sample library.

## Local tuning experiment

Run `python tune.py` from the project directory with PyTorch and the existing aligned.npz, data/alphabet.png and benchmark.npz. Then run `python search_report.py` to produce validation.csv, test.csv and Preview.png in data/search. Results include input hashes, the PyTorch version and the word split. Rerunning overwrites the search directory's experiment outputs. Restart Inkbook to reload cached weights.

The CPU search uses seed 152, three threads, deterministic PyTorch algorithms, batch size 48 and AdamW. It draws five combinations without replacement from learning rates 0.0015, 0.003, 0.005 and 0.007, alphabet sampling weights 2, 5 and 10, and positive BCE weights 1.25, 1.75, 2.5 and 3.5. It also checks the original benchmark configuration (0.003, 10, 1). Each architecture sees identical candidates and 200, 400 and 600 step checkpoints. The cap is 14,400 search updates, plus up to 8,800 evaluation and final fitting updates. This is a small search, not a global optimum.

Validation uses 30 case-insensitive word types from the development set. Test words come from the previous benchmark. The selection score is thresholded Dice minus 0.05 times the absolute deviation of predicted/target ink area ratio from one, minus 0.5 times mean absolute error. Both masks use a 0.5 threshold. This heuristic discourages flooding the page with ink. It does not measure human judgments of style. The fixed control uses 1,000 updates for each architecture, as in the shared benchmark. The standalone original ANN training script uses a different character-based sampler and schedule. Both selected and control models are retrained on the same development words before test scoring. Final local checkpoints are trained separately with all available examples.

Test scores concern normalized character masks. They exclude PDF postprocessing, saved word retrieval, and letter spacing. Segmentation widths were fitted before splitting, and the test words have been examined in earlier experiments. Use independent pages for a fresh end-to-end assessment. Original checkpoints are retained for training and comparison only.

## Customize lowercase t, s, b, r, p, y, d, c, g and uppercase O

Run the tuning experiment first. To update only selected letters, supply a private photo and a JSON file containing just those letters. Each key maps to a baseline and example list. Each example contains left pixel, exclusive right pixel, word, zero-based character index and optionally a baseline override. Include an isolated example for each letter. For instance, `{"d":[187,[[187,267,"d",0],[449,499,"day",0]]]}` illustrates the format. Adjust coordinates for your own photo.

For faint ruled scans, add `--faint` to reduce notebook lines and adjust contrast per crop. Labels are case-sensitive. Use uppercase O for the letter, distinct from lowercase o and digit 0. Include the full loop below the baseline when cropping g.

Run `python update_letters.py --image data/yd.png --boxes data/yd.json` and restart Inkbook. Without arguments the script reads data/letter_update.png and data/letter_boxes.json. Use --output with a private staging folder to inspect checkpoints before installation. The trainer starts from each current data/letters checkpoint or its tuned data/search fallback. Only the supplied embedding rows change across ANN, CNN + LSTM, CNN and RNN. Existing masks for other letters are retained. The renderer bypasses stored words containing customized letters. Repeating the command continues fine-tuning. Search scores describe the earlier models, before these optional updates.

## Calibrate letter spacing

Place a photo of your writing in `data/letter_update.png`. Use a scale where tall letters are roughly 60 pixels high. In `data/spacing_boxes.json`, map each word to its left, top, right and bottom pixel coordinates, measured from the top left. For example, `{"tell": [310, 145, 447, 243]}` describes one crop. Include several words with different letter combinations.

Run `python calibrate_spacing.py` and restart Inkbook. Generated words use fitted letter widths and closer lowercase joins. Spaces between words and stored whole-word samples are unchanged. The profile stays in `data/spacing_refs.npz`. Move it aside and restart to restore the default spacing. No model retraining is required.
## Read and review handwritten notes

Auto looks for a locally saved transcript keyed by the exact file contents. Otherwise it uses the optional handwriting reader if available, falling back to standard OCR when the model is absent. Choose Handwriting OCR or Standard OCR to bypass saved text. Review names, punctuation, formulas and line breaks before exporting. OCR may guess words or miss lines. After editing the transcript, use **Save correction** to store the edited transcript in data/reviewed. Remove its text file to forget the correction. This does not train the handwriting generator.

For optional offline English handwriting recognition, install torch, transformers and sentencepiece. Place the files from [Microsoft TrOCR Small Handwritten](https://huggingface.co/microsoft/trocr-small-handwritten) in data/trocr, including config.json, generation_config.json, sentencepiece.bpe.model and pytorch_model.bin. Restart Inkbook. This reader works best with straight single-column lines. The default standard OCR remains available without these extra downloads.

Use the writing size and first-line controls for larger notes or an underlined title. The renderer accepts a right arrow or the ASCII sequence ->. Run python check_read.py to check transcript isolation and OCR box ordering.
The handwriting reader detects isolated right arrows and splits very wide lines at large central word gaps before decoding. This reduces horizontal compression but can lose context. Abbreviations and unusual symbols may still need review. Test new photos with Handwriting OCR to bypass the exact-file cache.

### Offline TrOCR personalization

Auto checks the exact-file correction first. If the local base reader and a trusted
`data/trocr/personal.pt` checkpoint are installed, both Auto and Handwriting OCR use
the personalized decoder. Handwriting OCR bypasses saved transcripts.
Original handwriting OCR always uses the base decoder. Restart after changing weights.

The following workflow is for the 35-page training layout. Edit the page sets and
screenshot exclusions in `tune_reader.py` for other documents. Keep related copies
of a page in the same split. Use a new, private folder for each dataset.

1. Run `python tune_reader.py prepare --pdf "path/to/scans.pdf" --folder data/run1`.
   This skips screenshot pages 4–9 and renders at 1400 pixels wide.
2. Inspect the numbered line images. Write UTF-8 `data/run1/transcripts.txt` with
   one record per contiguous group. For example, `7:2 First line|Second line`
   labels crops 7_2 and 7_3 (page numbers start at 1, crop numbers at 0).
   Skip any clipped or merged crops. Do not include the example in the dataset.
3. Run `python tune_reader.py cache --folder data/run1`, then
   `python tune_reader.py train --folder data/run1`. The frozen encoder features
   are cached locally. Only decoder cross-attention and associated norms are tuned.
   Validation pages 2, 15 and 23 select the best epoch by mean batch loss weighted
   by batch size. Test pages 3, 12, 18, 25 and 28 are used for line-level scoring.
4. Compare baseline.json and adapted.json and the printed error rates. Scoring uses
   raw decoded lines, including case and punctuation, with whitespace-split words.
   It excludes page segmentation and saved corrections. Only install candidate.pt
   as data/trocr/personal.pt after checking the results. Keep the base files intact.

### Notebook pages

The handwriting reader tracks regularly spaced ruling across the scan to reduce
curvature, suppresses long borders and separates cells using vertical dividers
or repeated gaps. It reads each detected row left to right, separating cells
with a slash. It does not recreate a table in the exported PDF. Pages without
a reliable ruling pattern use the original line detector. Check borderless
columns, short labels, equations and cropped margins before export.
Run `python check_vision.py` for simulated Ollama responses and error handling.
Run `python check_layout.py` for synthetic curvature, blank ruling and column
tests. The layout step runs at inference time and needs no new weights.
