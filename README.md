# Composed Image Retrieval

Give it a photo and a sentence, and it finds the image that fits both. I built the model, the training code and the demo for my computer vision course.

![A black motorcycle photo plus the sentence "A black Honda motorcycle parked in front of a garage", with the top five matches](outputs/demo_retrieval_0.png)

## Results

Searching 5,000 COCO validation images:

| Metric | Result | Course target |
|---|---|---|
| Recall@1 | about 23% | |
| Recall@5 | about 49% | |
| Recall@10 | about 62% | 40% |

Trained on 20,000 images for 15 epochs. More detail is in [performance_analysis.md](performance_analysis.md).

![Training loss and recall curves](training_curves.png)

## How it works

1. CLIP turns the photo and the sentence into embeddings. CLIP stays frozen.
2. A small PyTorch network combines the two into one query.
3. The gallery is ranked by how close each image is to that query.

## Hardest problem I solved

The model has to learn from examples of a photo, a sentence and the correct answer. The COCO dataset has photos and captions, but no such trios.

I made them during training. Each photo became an answer, its caption became the sentence, and a different photo from the same batch became the starting point. The model learns by picking the right answer out of the whole batch.

## Built with

Python, PyTorch, CLIP, Transformers, Gradio, OpenCV, COCO 2017

## Run it

The code was written for Kaggle, and its paths point to a COCO 2017 dataset there.

1. Open `final_complete_code_run_kaggle.ipynb.ipynb` in Kaggle with a GPU and add a COCO 2017 dataset.
2. To train from scratch, run `kaggle_notebook_FOR_MODEL_TRAINING.py`.
3. To search with the trained model, copy `best_model (3).pt` to the path in `MODEL_CKPT`, then run `python app.py`.

To run it on your own computer, change `VAL_IMG_DIR`, `MODEL_CKPT` and `SAVE_DIR` in `app.py`, and any other `/kaggle/` paths.
