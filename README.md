# When the slides come from a new lab: tissue classification under stain shift

A small study of a practical problem in digital pathology: a model trained on slides from one lab is used on slides from another lab, where staining and scanning differ. How much does it lose, does its confidence still mean anything, and what cheap fixes help?

**This is a personal learning project. It is not affiliated with, reviewed by, or endorsed by Genentech, Roche or the dataset authors.**

## Data

PathMNIST from MedMNIST v2 (CC BY 4.0): 28x28 H&E tiles of colorectal tissue in 9 classes (adipose, background, debris, lymphocytes, mucus, smooth muscle, normal mucosa, cancer-associated stroma, tumor epithelium).

- Train (89,996) and validation (10,004) tiles come from NCT-CRC-HE-100K, one center.
- Test tiles (7,180) come from CRC-VAL-HE-7K, a **different center**.

So validation accuracy is "same lab" and test accuracy is "new lab". The file is not in this repo; get `pathmnist.npz` from MedMNIST.

![example tiles](outputs/example_tiles.png)

## What I did

1. Trained a small CNN (5 conv layers, about 7 minutes per model on a laptop CPU) twice: once plain, once with random stain jitter (per-channel color gain and bias, saturation and contrast changes) during training.
2. Compared same-lab and new-lab accuracy, per-class recall and confusions.
3. Measured calibration (expected calibration error, ECE) and tried temperature scaling fitted on the same-lab validation set, which is what you would have before deployment.
4. Tested selective prediction: let the model abstain on its least confident tiles and send them to a pathologist.
5. Trained a domain classifier on the model's features to see how separable the two labs are.

## Results

| | Plain model | With stain jitter |
|---|---|---|
| Accuracy, same lab (val) | 97.7% | 94.1% |
| Accuracy, new lab (test) | **86.8%** | **92.5%** |
| ECE, new lab | 0.056 | 0.008 |
| ECE, new lab after temperature scaling | 0.070 (worse) | 0.010 |
| New-lab accuracy on the 80% most confident tiles | 93.1% | 98.5% |
| New-lab accuracy on the 50% most confident tiles | 97.7% | 99.8% |
| Debris recall, new lab | 46% | 87% |
| Stroma recall, new lab | 50% | 61% |

![shift results](outputs/shift_reliability.png)

What I take from it:

1. **Same-lab validation hides the problem.** The plain model scores 97.7% on held-out tiles from its own lab and 86.8% on the new lab. A validation split from the training site is not evidence that the model will work elsewhere.
2. **Calibrating on same-lab data can make things worse.** Temperature scaling fitted on validation sharpened the plain model's probabilities (T = 0.85), which raised its new-lab calibration error from 0.056 to 0.070. Calibration has to be checked on data from the deployment site.
3. **Cheap stain augmentation buys a lot.** It cost 3.6 points in the same lab but gained 5.7 points in the new lab and made the confidence scores nearly honest (ECE 0.008). Debris went from 46% to 87% recall.
4. **Abstention works best when confidence is honest.** With the jittered model, keeping the 80% most confident tiles gives 98.5% accuracy; the remaining 20% would go to a person.
5. **The shift is not just average color.** Mean RGB is almost identical between labs, yet a simple classifier on the model's features tells the labs apart with AUC 0.89. The remaining errors are mostly stroma vs smooth muscle, which look alike in H&E and at 28 pixels.

## Limits

- One seed per model, no confidence intervals; the gaps are large, but I would rerun with several seeds before trusting the smaller numbers.
- 28x28 tiles are far below real whole-slide resolution, and this is human colorectal tissue, not preclinical toxicology tissue.
- Stain jitter here is a crude color transform, not proper H&E stain separation (for example Macenko normalization or HED augmentation).

## What I would try next

- A pretrained pathology foundation model as a frozen feature extractor with a linear probe, compared with this small CNN under the same shift.
- Proper stain normalization and HED-space augmentation.
- Out-of-distribution detection on feature space (for example Mahalanobis distance) so the model can flag slides from an unfamiliar lab before predicting.
- Multiple instance learning from tiles to slide-level labels.

## Run it

```
pip install numpy torch scikit-learn matplotlib
python shift_study.py path/to/pathmnist.npz
```

Writes `outputs/results.json` and the figures.

Sara Elshamy, M.S. Data Science student, University of Rochester.
