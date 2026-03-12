# PASCAL VOC 2012 Object Detection with YOLOv8n

## 1. Overview

This project was completed for a Computer Vision object detection assignment. The goal was to manually re-annotate selected images from **PASCAL VOC 2012** and fine-tune a pre-trained object detector for an urban-scene use case. Only the following four classes were used:

* `car`
* `bus`
* `bicycle`
* `motorbike`

The assignment requires using **PASCAL VOC 2012 only**, **CVAT only** for annotation, and choosing exactly one of **YOLOv8n** or **RT-DETR-l** for fine-tuning. It also requires a full README with data statistics, setup instructions, annotation notes, training decisions, evaluation, error analysis, LLM usage, and future work.

I selected **YOLOv8n** as the final model.

## 2. Task Summary

The task is to build an object detector for a subset of PASCAL VOC 2012 by:

1. manually annotating images in **CVAT**
2. exporting annotations in the model-compatible format
3. preparing train / validation / test splits
4. fine-tuning a pre-trained detector
5. evaluating it with Ultralytics metrics on the test set
6. documenting the full process clearly

The assignment explicitly states that the model choice must be justified, not just stated, and that evaluation must include **mAP@0.5**, **mAP@0.5:0.95**, **class-wise precision/recall/F1**, **inference time**, and required visualizations such as PR curves and predicted boxes.

## 3. Selected Model: Why YOLOv8n?

I chose **YOLOv8n** instead of **RT-DETR-l** for practical, technical, and hardware-related reasons.

According to the assignment brief, YOLOv8n is a **one-stage, anchor-free CNN detector** with strong speed characteristics and good behavior on smaller objects, while RT-DETR-l is a **transformer-based detector** with better contextual reasoning in crowded scenes but significantly heavier compute cost.

### Why YOLOv8n was the better fit for this project

* I trained on a **CPU-only local laptop**, not on a T4 GPU or high-end training server.
* The dataset is relatively small and manually curated for only four classes.
* Faster iteration mattered more than maximizing model size.
* YOLOv8n is easier to fine-tune and monitor on limited hardware.
* It provides a strong baseline with practical inference speed.

### Why not RT-DETR-l?

RT-DETR-l has meaningful advantages:

* stronger contextual understanding
* better suitability for crowded scenes
* transformer-based global reasoning

However, those benefits come with trade-offs:

* slower training
* slower inference
* heavier compute and memory demands
* less practical for my hardware constraints

For this reason, YOLOv8n offered the best trade-off between **speed, simplicity, reproducibility, and solid detection quality** for this assignment.

## 4. Dataset and Data Statistics

The source dataset is **PASCAL VOC 2012**. The assignment requires using only this dataset and forbids adding any outside training data.

### Target classes

| Class ID | Class Name |
| -------- | ---------- |
| 0        | car        |
| 1        | bus        |
| 2        | motorbike  |
| 3        | bicycle    |

### Prepared dataset summary

After annotation export, matching, and split preparation, my processed dataset contained:

* **Total matched image-label pairs:** 93
* **Train images:** 74
* **Validation images:** 9
* **Test images:** 10

### Annotation counts by split

| Split      | car | bus | motorbike | bicycle |
| ---------- |----:|----:|----------:|--------:|
| Train      |  25 |  34 |        30 |      28 |
| Validation |   7 |   9 |         6 |      12 |
| Test       |   3 |  10 |         3 |      10 |
| Total      |  35 |  53 |        39 |      50 |

### Notes on the dataset

The assignment asks for a short class-wise annotation count table in the README and requires screenshots from CVAT for each class. It also states that each class should have at least 25 annotations in the train split.

In my dataset:

* `bus` and `motorbike` satisfy that threshold
* `car` and `bicycle` are below it in the train split

This is an important limitation and should be stated honestly because it may affect both class balance and final performance.

## 5. Annotation Process

The assignment requires **CVAT only** as the annotation platform and asks for annotation decisions, time spent, and at least one screenshot per class.

I completed the annotation work myself using **CVAT**.

### Annotation workflow

1. Created a CVAT project for the task
2. Added the four required labels:

   * `car`
   * `bus`
   * `bicycle`
   * `motorbike`
3. Uploaded selected VOC images
4. Drew rectangle bounding boxes manually
5. Exported the dataset in YOLO-compatible format
6. Verified exported labels before training

### Time spent

Approximate annotation time: **4 hours**

### Annotation decisions and difficult cases

The most difficult annotation cases were:

* **partial occlusion** by other vehicles or scene objects
* **small or distant objects**, especially bicycles and motorbikes
* **tight boxes around thin structures**, especially bicycles
* **class ambiguity** when only part of an object was visible

To keep the annotation process consistent, I tried to:

* place boxes tightly around the visible object extent
* avoid overly loose boxes
* keep labeling style consistent across all images
* preserve the same class mapping throughout the project

### Included screenshots

This repository includes:

* at least one CVAT screenshot for each class
*  Prediction examples for the test set can be found in /notebooks/runs/single_predictions
![](data/examplesfromcvat/cvat_bicycle.png)
![](data/examplesfromcvat/Screenshot 2026-03-11 104005.png)
![](data/examplesfromcvat/Screenshot 2026-03-11 103811.png)
![](data/examplesfromcvat/Screenshot 2026-03-11 103919.png)
![](data/examplesfromcvat/cvat_motor.png)
## 6. Project Structure

The project structure follows the notebook-oriented organization recommended by the task.

```text
project/
├── data/
│   ├── processed/
│   │   ├── images/
│   │   │   ├── train/
│   │   │   ├── val/
│   │   │   └── test/
│   │   ├── labels/
│   │   │   ├── train/
│   │   │   ├── val/
│   │   │   └── test/
│   │   └── data.yaml
├── notebooks/
    ├── runs/
│   ├── 01_data_prep.ipynb
│   ├── 02_training.ipynb
│   └── 03_evaluation.ipynb
├── requirements.txt
└── README.md
```

## 7. Setup and Reproducibility

The assignment requires that another person should be able to clone the repository and run the notebooks step by step. It also requires `SEED = 42`, proper `requirements.txt`, readable code, and docstrings in functions.

### Environment

This project was run on a personal laptop.

### Hardware

* **CPU:** 11th Gen Intel Core i5-1135G7 @ 2.40 GHz
* **RAM:** 8 GB
* **Graphics:** Intel Iris Xe Graphics
* **Training device:** CPU only

### Installation

```bash
pip install -r requirements.txt
```

### Main dependency

* `ultralytics`
* `torch`
* `numpy`
* `pandas`
* `matplotlib`
* `opencv-python`
* `pyyaml`
* `jupyter`

### Reproducibility

```python
SEED = 42
```

## 8. How to Run the Project

Run the notebooks in order:

1. `01_data_prep.ipynb`
2. `02_training.ipynb`
3. `03_evaluation.ipynb`

### Notebook purposes

#### `01_data_prep.ipynb`

* verifies image-label consistency
* detects duplicates
* matches images and labels
* creates train / val / test splits
* builds the processed YOLO-format dataset
* writes class statistics
* generates `data.yaml`

#### `02_training.ipynb`

* loads `yolov8n.pt`
* applies the final training configuration
* saves weights and plots
* tracks training and validation behavior

#### `03_evaluation.ipynb`

* loads the best checkpoint
* evaluates on the test split
* reports Ultralytics metrics
* saves predicted boxes for test examples
* previews confusion matrix and PR-related plots
* measures inference speed

## 9. Training Configuration

My final YOLOv8n training configuration was:

| Parameter          | Value        |
| ------------------ | ------------ |
| Model              | YOLOv8n      |
| Pretrained weights | `yolov8n.pt` |
| Epochs             | 100          |
| Image size         | 640          |
| Batch size         | 16           |
| Seed               | 42           |
| Optimizer          | AdamW        |
| Learning rate      | 0.01         |
| Patience           | 30           |

### Training time

Approximate training time: **40 minutes** on CPU

## 10. Why These Hyperparameters Were Chosen

### Epochs = 100

The allowed range is 50 to 100. I selected **100** because:

* the dataset is small
* the model is lightweight
* longer training gave the model more opportunity to adapt from COCO pretraining to the custom 4-class task

I preferred the upper bound to reduce the risk of underfitting.

### Image size = 640

This was fixed by the assignment and also matches the standard Ultralytics setup for YOLOv8n. It gives a reasonable balance between:

* object detail
* memory usage
* training time

### Batch size = 16

The task specifies 16 for YOLOv8n unless memory is insufficient. I kept **16** because it matches the recommended setup in the task.

### Seed = 42

Required by the assignment for reproducibility. Using a fixed seed helps make the data split and training behavior more stable and easier to compare fairly.

### Learning rate = 0.01

The assignment notes that **0.01 is the default learning rate for YOLOv8n**. I kept this value because:

* it is already well-tested for the YOLO training pipeline
* it avoids unnecessary instability from changing too many variables
* on a relatively small custom dataset, staying close to the proven default is a safer choice unless there is strong evidence to tune it away from default

### Optimizer = AdamW

I chose **AdamW** because:

* it is a strong modern optimizer for fine-tuning
* it handles weight decay more cleanly than classic Adam
* it is often stable on small and medium custom datasets
* it can work well when fast convergence is useful

This choice was especially practical for CPU-based experimentation, where I wanted stable training behavior without spending many runs on optimizer comparisons.

### Patience = 30

I set patience to **30** because:

* early stopping should not trigger too quickly on a small dataset
* a moderate-to-high patience value allows the model to continue improving after temporary plateaus
* it reduces the chance of stopping before the detector has fully adapted to the custom class subset

### Data augmentation

Typical Ultralytics YOLO training includes augmentation such as:

* mosaic
* flips
* HSV/color variation
* scale changes

I kept the training pipeline close to the standard Ultralytics YOLO setup because:

* it is already designed for general object detection robustness
* the dataset is not large enough to justify aggressive custom augmentation tuning
* moderate augmentation helps improve generalization without making the training distribution unrealistic

## 11. Results and Evaluation

### Final overall metrics

| Metric         |      Value |
| -------------- | ---------: |
| mAP@0.5        | **0.9085** |
| mAP@0.5:0.95   | **0.6978** |
| Mean Precision | **0.9443** |
| Mean Recall    | **0.8156** |

These results show that the final model performs strongly on the held-out test set, especially under the standard IoU=0.5 detection criterion.

### Inference timing examples

| Index | Image                    | Time (ms) |
| ----: | ------------------------ | --------: |
|     0 | 2007_000572.jpg_0001.jpg |   73.0370 |
|     1 | 2007_000584.jpg_0001.jpg |   54.7324 |
|     2 | 2007_001311.jpg_0001.jpg |   50.4996 |
|     3 | 2007_001587.jpg_0001.jpg |   54.8525 |
|     4 | 2007_001595.jpg_0001.jpg |   69.7158 |

Because the project was executed on a CPU-only laptop, these inference times are naturally slower than GPU-based examples.

## 12. Evaluation Metric Interpretation

### Overall
| Split | Images | Instances | Precision (P) | Recall (R) | F1 | mAP@0.5 | mAP@0.5:0.95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| all | 15 | 26 | 0.944 | 0.816 | 0.8753 | 0.908 | 0.698 |

### Per-class
| Class | Images | Instances | Precision (P) | Recall (R) | F1 | mAP@0.5 | mAP@0.5:0.95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| car | 2 | 3 | 0.941 | 1.000 | 0.9696 | 0.995 | 0.963 |
| bus | 7 | 10 | 1.000 | 0.562 | 0.7196 | 0.789 | 0.473 |
| motorbike | 2 | 3 | 0.910 | 1.000 | 0.9529 | 0.995 | 0.770 |
| bicycle | 6 | 10 | 0.927 | 0.700 | 0.7977 | 0.855 | 0.585 |

### Speed (per image)
- preprocess: 2.3 ms  
- inference: 85.0 ms  
- postprocess: 0.5 ms

### mAP@0.5

**mAP@0.5 = 0.9085** means the detector performs strongly when a predicted box is considered correct at IoU ≥ 0.5. This is the most readable summary metric for general detection quality.

### mAP@0.5:0.95

**mAP@0.5:0.95 = 0.6978** is stricter because it averages over multiple IoU thresholds. This lower value is expected and indicates that while the model detects objects well, there is still room for improvement in tighter localization.

### Precision

**Mean Precision = 0.9443** means that when the model predicts an object, it is usually correct. This suggests relatively few false positives.

### Recall

**Mean Recall = 0.8156** means the detector finds most real objects, but not all. This indicates some missed detections remain, especially in harder cases such as small, partially occluded, or ambiguous objects.

### Overall interpretation

The combination of:

* very strong mAP@0.5
* high precision
* good recall
* lower but still solid mAP@0.5:0.95

suggests that the model is already reliable as a lightweight detector, but localization strictness and object recovery can still improve further.

## Per-class interpretation (test set)

### Car
- **Metrics:** P=0.941, R=1.000, mAP@0.5=0.995, mAP@0.5:0.95=0.963  
- **Interpretation:** Best-performing class overall on this test split.
- **Why:** Cars have a stable, distinctive shape and appear frequently in road scenes, making them easier to learn and detect.
- **Note:** The test set contains only **3 car instances**, so these results may be optimistic and less statistically stable.

### Bus
- **Metrics:** P=1.000, R=0.562, mAP@0.5=0.789, mAP@0.5:0.95=0.473  
- **Interpretation:** Very conservative detector for buses.
- **Explanation:** Precision of **1.0** means when the model predicts “bus,” it is correct; recall of **0.562** means it misses many true buses.
- **Possible reasons:**
  - buses are partially visible or occluded in traffic scenes
  - some buses resemble large vans/trucks from certain angles
  - the confidence threshold can filter borderline bus detections
- **README-ready takeaway:** *Bus has high precision but low recall → the model avoids false positives but misses some true buses.*

### Motorbike
- **Metrics:** P=0.910, R=1.000, mAP@0.5=0.995, mAP@0.5:0.95=0.770  
- **Interpretation:** Strong detection and good localization for motorbikes on this test split.
- **Why this can happen:**
  - the motorbikes in the test set may be clear, large, and visually easy
  - the model may have learned the motorbike structure well from the available annotations
- **Note:** The test set contains only **3 motorbike instances**, so these results may vary with different test sampling.

### Bicycle
- **Metrics:** P=0.927, R=0.700, mAP@0.5=0.855, mAP@0.5:0.95=0.585  
- **Interpretation:** Good precision, moderate recall; localization drops under stricter IoU thresholds.
- **Why bicycles are harder:**
  - thin geometry (frame/spokes) makes tight box placement difficult
  - frequent partial occlusion (riders/vehicles)
  - bicycles often appear smaller or farther from the camera
- **README-ready takeaway:** *Bicycles are the hardest geometry; the model misses some instances and predicted boxes are less tight under strict IoU.*
## 13. Graphs and Visual Analysis

### Precision–Recall curve
![Alt text for the image](notebooks/runs/voc_detection_yolov8n/BoxPR_curve.png)

This plot shows how precision changes as recall changes. Curves closer to the top-right corner represent better detection quality. The PR curve is important because it reveals not just one metric value, but how the detector behaves across thresholds.

In my results, the overall PR behavior is strong, which matches the high mAP@0.5. Some classes are more stable than others, showing that performance is not perfectly uniform across all four categories.

### Precision–Confidence curve
![](notebooks/runs/voc_detection_yolov8n/BoxP_curve.png)
This curve shows that precision generally increases as the confidence threshold rises. That means low-confidence detections contain more false positives, while high-confidence detections are more trustworthy.

This plot is useful when deciding what confidence threshold should be used during deployment or for saving example predictions.

### Recall–Confidence curve
![](project/notebooks/runs/voc_detection_yolov8n/BoxR_curve.png)
This curve shows the trade-off from the opposite side: as confidence increases, recall drops. A very high threshold may produce cleaner detections, but it also causes the model to miss more true objects.

### F1–Confidence curve
![](notebooks/runs/voc_detection_yolov8n/BoxF1_curve.png)
This curve is especially useful because it combines precision and recall. The peak of the F1 curve indicates the confidence threshold where the detector is most balanced overall.

### Confusion matrix
![](notebooks/runs/voc_detection_yolov8n/confusion_matrix.png)
The confusion matrix helps explain classification behavior:

* diagonal values represent correct class predictions
* off-diagonal values represent class confusion
* background-related values indicate missed detections or false positives

My confusion matrix shows that the model generally places detections into the correct class, which means the remaining issues are more about missing some objects or imperfect localization than heavy confusion among all categories.

### Label distribution plot
![](notebooks/runs/voc_detection_yolov8n/labels.jpg)
The `labels.jpg` visualization is useful for understanding the dataset itself:

* class counts
* object center distribution
* box width and height distribution

This gives context for final performance. A smaller or more difficult class can naturally be harder to detect consistently.

## 14. Error Analysis

### Main error patterns observed

#### 1. Missed small or distant objects

Small objects contain less visual detail, so they are harder to detect, especially with a lightweight model and CPU-scale experimentation.

#### 2. Partial occlusion

Objects partly hidden behind other vehicles or scene elements are more difficult to detect and localize accurately.

#### 3. Thin-object localization difficulty

Bicycles and motorbikes are more challenging because their visible structure can be narrow, fragmented, and partially hidden.

#### 4. Loose or imperfect boxes

The difference between mAP@0.5 and mAP@0.5:0.95 suggests that some predicted boxes are good enough to count at lower IoU but are not always tight enough under stricter localization rules.

### Qualitative class observations

#### Car

Cars are comparatively easier because they appear often and have relatively stable visual structure.

#### Bus

Buses are visually distinctive and usually large, but some misses can still happen in cluttered traffic scenes.

#### Motorbike

Motorbikes can be small and narrow, making them harder to detect consistently in all positions.

#### Bicycle

Bicycles are often the hardest class because they are thin, detailed, and frequently occluded by riders or surrounding objects.

## 15. Saved Prediction Examples

The repository includes predicted bounding box examples on test images, as required by the assignment.

The saved prediction examples show that:

* large and clear objects are usually detected successfully
* small, partially visible, or thin objects are more challenging
* visually strong classes tend to be localized better than ambiguous ones

## 16. Tools Used

### CVAT

Used for manual annotation because the task explicitly requires CVAT.

### Jupyter Notebooks

Used to separate the workflow into:

* data preparation
* training
* evaluation

This made the work easier to inspect and debug.

### Ultralytics

Used because the assignment is built around Ultralytics-compatible workflows and expects metrics such as `results.box.map` and `results.box.map50`.

### Python libraries

Used for:

* file handling
* reproducibility
* data summarization
* training and evaluation
* result visualization

## 17. LLM Usage Disclosure

### LLM used

* **ChatGPT**

### What it was used for

I used ChatGPT only for:

* drafting and polishing the `README.md`
* generating some **basic helper functions**
* generating some **template code/docstring structure**

### What I did myself

I completed the core project work myself, including:

* dataset preparation
* annotation in CVAT
* model selection
* training
* evaluation
* saving and reviewing outputs
* interpreting the results

### What I did not outsource to the LLM

I did not rely on ChatGPT to:

* annotate the dataset
* choose labels during annotation
* run training
* run evaluation
* produce the actual model outputs
* generate the real metrics

### Main prompt summary

A concise description of the main prompt I used is:

> Help me write a complete README for my PASCAL VOC 2012 object detection assignment using YOLOv8n. Explain model choice, parameters, evaluation metrics, graphs, error analysis, tools used, and LLM usage clearly and in detail.

## 18. Difficulties and Solutions

### Difficulty 1: Manual annotation takes time

Manual annotation is slow, especially when trying to keep boxes consistent and tight.

**Solution:** I kept the label set fixed and used a consistent annotation style across all images.

### Difficulty 2: Small and thin objects are harder

Bicycles and motorbikes are harder to annotate and detect than larger vehicles.

**Solution:** I reviewed difficult cases carefully and tried to keep bounding boxes visually consistent.

### Difficulty 3: Limited hardware

Training and evaluation were done without a GPU.

**Solution:** I chose YOLOv8n because it is lightweight and practical for CPU-based experimentation.

### Difficulty 4: Balancing performance and simplicity

A more complex model such as RT-DETR-l may have offered stronger contextual reasoning, but would have been harder to train locally.

**Solution:** I chose the model that best matched the hardware and project scope while still producing strong results.

## 19. Future Work

If I had more time, I would improve the project in the following ways:

### 1. Increase annotation balance

I would rebalance the train split so that each class clearly satisfies the recommended minimum annotation count.

### 2. Compare against RT-DETR-l

A direct comparison would strengthen the model-selection discussion and make the trade-offs more empirical.

### 3. Tune augmentation more carefully

I would test different augmentation strengths to see whether recall on harder classes can be improved.

### 4. Tune confidence threshold and evaluation settings

I would use the PR and F1 curves more systematically to optimize operating thresholds.

### 5. Train on GPU

A GPU environment would make it easier to run more experiments, compare hyperparameters, and possibly improve final metrics.

### 6. Expand error analysis

I would include a more systematic gallery of false positives and false negatives grouped by failure type.

## 20. Final Conclusion

This project demonstrates a full object detection pipeline built on **PASCAL VOC 2012** for four selected transportation-related classes: `car`, `bus`, `bicycle`, and `motorbike`. The workflow covered manual annotation in **CVAT**, dataset preparation, fine-tuning with **YOLOv8n**, test-set evaluation, inference timing, and qualitative error analysis.

The final results are strong for a lightweight detector trained on a relatively small manually prepared dataset:

* **mAP@0.5:** 0.9085
* **mAP@0.5:0.95:** 0.6978
* **Mean Precision:** 0.9443
* **Mean Recall:** 0.8156

These results support the decision to use **YOLOv8n** as a practical and efficient model for this task. The model is strong at general detection and class assignment, while the main remaining limitations are stricter localization quality and occasional missed detections in difficult cases.
