# Train the eye-contact image model (CNN) on a free Kaggle GPU

Your PC only prepares a small zip of eye pictures (CPU, no GPU). All the heavy training runs on Kaggle's GPU, and
you bring back two small files.

## 1. On your PC: make the eye strips (5-15 min, CPU)

```
python tools/make_crops.py --columbia "C:\Users\yyedr\Downloads\columbia_gaze_data_set\Columbia Gaze Data Set" --glasses-ids 0003,0011,...
```

- Add `--web data/web_images` to include your Y/N-labelled web photos. It's picked up automatically if
  `data/web_images/labels.csv` exists. Photos you deleted with `--clean` can't be included.
- `--glasses-ids` lists the people wearing glasses on `data/gaze/columbia_people.jpg`. Without it, the report
  can't split glasses / no glasses for Columbia.
- Open `data/crops/preview.jpg`. The top rows are "looking", the bottom rows "away". Each strip should show both
  eyes, level. If they don't, stop and send me the preview.
- The result is `data/gaze_crops.zip` (tens of MB).

## 2. Kaggle account (once)

Sign up at kaggle.com, then go to Settings and verify your phone number. Without phone verification there's no
GPU and no internet in notebooks, and the script needs internet once to download the pretrained network.

## 3. Upload the data as a private dataset

1. kaggle.com, then **Datasets**, then **+ New Dataset**.
2. Drag in `data/gaze_crops.zip`. Kaggle unzips it for you.
3. Title: `gaze-crops`. Leave it **Private**. The Columbia photos are for non-commercial research only, so
   don't make the dataset public.
4. **Create**.

## 4. Open the notebook

1. kaggle.com, then **Code**, then **+ New Notebook**.
2. **File**, then **Import Notebook**, and upload `tools/gaze_cnn_kaggle.ipynb`.
3. In the right-hand panel:
   - **Add Input**, then **Your Datasets**, then `gaze-crops`.
   - **Session options**, then **Accelerator**: **GPU T4 x2**. Avoid P100, because recent PyTorch versions no
     longer support it.
   - **Internet**: **On**.

## 5. Run it

**Run All** (top bar). It takes about 10-20 minutes: 5 test rounds on unseen people, then one final model.
To close the tab while it runs, use **Save Version**, then **Save & Run All (Commit)**. The results then appear
under that version's **Output**.

The free GPU quota is about 30 hours a week, so one run uses well under 1 hour of it.

The table at the end compares, on people the models never saw:

| column   | what it is |
|----------|------------|
| old rule | today's hand-set thresholds |
| features | the small scikit-learn model on MediaPipe numbers (`train_gaze.py`) |
| CNN      | the fine-tuned image model |

It also prints **ms per frame**. The app checks 10 frames a second, so anything under ~20 ms is fine.

## 6. Bring the model home

1. In the notebook's right panel, open **Output** (`/kaggle/working`). Download **gaze_cnn.onnx** and
   **gaze_cnn.json**. The last cell also prints download links.
2. Put both files in the coach's `models/` folder.
3. `python run.py`. The app uses the image model first, then the feature model, then the old rule.
   If the CNN didn't beat the old rule in the test, the app refuses it (a warning line says so) and keeps the
   rule. To go back by hand, delete the two files.

## Run it on your own PC instead (capped)

```
pip install torch torchvision onnx onnxruntime
python tools/train_gaze_cnn.py --data data/crops --batch 16 --gpu-duty 0.5 --workers 0 --folds 1
python tools/train_gaze_cnn.py --data data/crops --device cpu --folds 1 --epochs 5    # no GPU at all
```

- `--gpu-duty 0.5` makes the GPU rest as long as it works, so it runs at about half power.
- `--folds 1` runs one test round instead of five.
- The files land in `models/`.
