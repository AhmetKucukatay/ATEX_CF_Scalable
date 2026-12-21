# Sparse Adversarial Attacks with Grad-CAM and Learnable Masks

**Graded Assignment 1 — EE 48012 / 58012: Security, Privacy and Robustness in Machine Learning**

This project studies sparse adversarial attacks on CIFAR-10 using a clean CIFAR-adapted ResNet-18. Adversarial examples are constructed as

\[
x' = x + m \odot \delta,
\qquad \|\delta\|_\infty \leq \varepsilon = 2/255,
\qquad \|m\|_0 \leq k = \rho HW.
\]

Here, the binary spatial mask \(m\) is shared across RGB channels, and \(\rho\) is either **0.25** or **0.50** (256 or 512 of the 1,024 spatial pixels). Pixel values are constrained to \([0,1]\).

- **Part A:** Select a fixed top-\(k\) mask from Grad-CAM (or use a random-mask baseline), then optimize the perturbation with masked PGD.
- **Part B:** Learn the top-\(k\) mask and candidate perturbations jointly, then evaluate the learned mask using a separate masked PGD attack. Compare Grad-CAM and random mask initialization.

Untargeted attacks succeed when the predicted class differs from the true label \(y\). Targeted attacks aim for \(t=(y+1)\bmod 10\) and succeed only when the prediction equals \(t\). All attack success rates (ASRs) are computed **only on test images that the clean model classifies correctly**.

## Setup

Run commands from this project's root directory, unless stated otherwise.

```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell (use instead of the line above):
# .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

The CIFAR-10 test set is loaded from `data/` and downloaded automatically if missing.

## Clean model and checkpoint

We use the CIFAR-adapted ResNet-18 from **`lab-2` of the [course repository](https://github.com/SU-Intelligent-systems-Lab/EE-48012-Special-Topics-in-EE-Security-Privacy-and-Robustness-in-Machine-Learning)**: a 3×3, stride-1 stem, no initial max-pooling, and the input normalization used in the course implementation.

The model was trained for 100 epochs using momentum SGD and cosine learning-rate scheduling. The training command below belongs to **the course repository's training implementation, not this project's `main.py`**:

```bash
python main.py --arch resnet18 --mode train --optimizer momentum --scheduler cosine --lr 0.1 --epochs 100
```

Place the trained checkpoint at:

```text
checkpoints/resnet18_clean_seed0.pt
```

The checkpoint (~90 MB) is not included in this repository. Our checkpoint achieves **94.67% test accuracy** (9,467 correctly classified images out of 10,000). An independently trained checkpoint may yield different results.

Generate the clean-correct test indices before running attacks:

```bash
python main.py --mode clean
```

This creates `results/correct_idx.pt`. Without `--n-eval`, each attack uses all **9,467** clean-correct test images; `--n-eval N` uses the first `N` of these images.

## Implementation

| File | Purpose |
| --- | --- |
| `main.py` | Loads the model and dispatches experiment modes |
| `parameters.py` | Command-line options and defaults |
| `data.py` | Unshuffled CIFAR-10 test loader, based on the course `lab-2` data utilities |
| `models/`, `utils.py` | Model architecture, input normalization, and checkpoint/data utilities adapted from `lab-2` |
| `gradcam.py` | Grad-CAM maps for selected layers and logit scores |
| `masks.py` | Top-\(k\) Grad-CAM masks and random masks |
| `attacks.py` | Masked \(\ell_\infty\) PGD |
| `learned_mask.py` | Part B: joint mask-score and perturbation optimization using hard top-\(k\) and STE |
| `evaluate.py` | Clean accuracy, ASR, timing, and perturbation-constraint checks |
| `figures.py` | Grad-CAM and learned-mask comparison figures |
| `report_tables.py` | Generates report tables and plots from saved ASR JSON files |

Each attack run saves `results/asr/<run>.json`, including its configuration, ASR, elapsed time, and constraint checks: maximum perturbation magnitude, changes outside the mask, and number of changed spatial pixels.

### Attack settings

Unless overridden, experiments use **50 masked PGD steps**, random initialization of the perturbation, step size \(\alpha=2.5\varepsilon/50\), and cross-entropy-based objectives. The default seed is **0** and batch size is **128**. Grad-CAM uses **`layer4`** (512 channels, 4×4 spatial resolution) and the **true-class logit \(z_y\)** for mask construction, including in targeted attacks.

### Part B: learned-mask optimization

For each image, we initialize learnable spatial mask scores from either the true-class Grad-CAM map or random uniform scores. Each of **50 joint iterations** uses a **hard top-\(k\) binary mask in the forward pass** and a **straight-through estimator (STE)** in the backward pass.

Writing \(g=\partial J/\partial x'\), the mask-score gradient is approximated by

\[
\frac{\partial J}{\partial S_{ij}} \approx \sum_c g_{cij}\,\delta_{cij}.
\]

By default, scores are updated by **per-image normalized gradient ascent** with learning rate **0.3**: the score gradient is divided by its largest absolute spatial value. An Adam-based alternative is also available (`--mask-optimizer adam`). Candidate perturbations are updated on **all** pixels using `sign(g)` and projected to the \(\ell_\infty\) and valid-image bounds. This is a **surrogate perturbation update**: the exact gradient with respect to \(\delta\) would contain the mask factor \(m\).

After the joint iterations, we select the final binary top-\(k\) mask and run a **fresh 50-step masked PGD attack** on it. Thus Part B uses **50 joint optimization iterations plus 50 final PGD iterations**, while Part A uses 50 PGD iterations. They do not have identical computational budgets.

## Reproducing the report

The loops below use **Bash** syntax. Windows PowerShell users can run the same `python main.py` commands inside `foreach` loops; an example is provided at the end.

### Part A — fixed Grad-CAM and random masks

| Report output | Command |
| --- | --- |
| Compare `layer3` vs `layer4` maps and masks | `python main.py --mode compare_layers --rho 0.25` (repeat with `--rho 0.5`) |
| Grad-CAM maps/masks for \(z_y\), \(z_t\), and \(z_t-z_y\) | `python main.py --mode gradcam_figure --cam-layer layer4 --rho 0.25` |
| Count zero-valued Grad-CAM maps for alternative score choices | `python main.py --mode zero_maps --cam-layer layer4 --n-eval 1000` |
| PGD step-count comparison | Loop 1 |
| Targeted Grad-CAM score comparison | Loop 2 |
| Final Part A ASR table | Loop 3 |

```bash
# Loop 1: PGD steps, untargeted, rho = 0.25, first 1,000 clean-correct images
for K in 10 20 50 100; do
  for M in gradcam random; do
    python main.py --mode attack --mask "$M" --cam-layer layer4 --rho 0.25 --steps "$K" --n-eval 1000
  done
done

# Loop 2: Targeted Grad-CAM score choices, rho = 0.25, first 1,000 images
for K in 50 100; do
  for S in y t margin margin_abs; do
    python main.py --mode attack --targeted --mask gradcam --cam-layer layer4 --cam-score "$S" --rho 0.25 --steps "$K" --n-eval 1000
  done
  python main.py --mode attack --targeted --mask random --rho 0.25 --steps "$K" --n-eval 1000
done

# Loop 3: Main Part A results, all 9,467 clean-correct images
for R in 0.25 0.5; do
  for T in "" "--targeted"; do
    for M in gradcam random; do
      python main.py --mode attack --mask "$M" --cam-layer layer4 --rho "$R" $T
    done
  done
done
```

### Part B — learned masks

| Report output | Command |
| --- | --- |
| Mask-optimizer and learning-rate comparison | Loop 4 |
| Final ASR table: Grad-CAM vs random initialization | Loop 5 |
| Three-image comparison: fixed Grad-CAM mask and two learned masks | `python main.py --mode learned_figure --cam-layer layer4 --rho 0.25 --n-images 3` |

```bash
# Loop 4: Learning-rate sweep through the project CLI,
# untargeted, rho = 0.25, first 1,000 clean-correct images
for I in gradcam random; do
  for LR in 0.01 0.03 0.1 0.3 1.0; do
    python main.py --mode attack --mask learned --mask-init "$I" --cam-layer layer4 --mask-optimizer normalized --mask-lr "$LR" --rho 0.25 --n-eval 1000
  done
  for LR in 0.005 0.01 0.02; do
    python main.py --mode attack --mask learned --mask-init "$I" --cam-layer layer4 --mask-optimizer adam --mask-lr "$LR" --rho 0.25 --n-eval 1000
  done
done

# Loop 5: Main Part B results, all 9,467 clean-correct images;
# normalized optimizer and mask learning rate 0.3 are the defaults
for R in 0.25 0.5; do
  for T in "" "--targeted"; do
    for I in gradcam random; do
      python main.py --mode attack --mask learned --mask-init "$I" --cam-layer layer4 --rho "$R" $T
    done
  done
done
```

**Hyperparameter-selection note:** The mask optimizer and learning rate were explored using the **first 1,000 clean-correct test images** and the same final setting (`normalized`, learning rate **0.3**) is applied to both initialization methods. The final 9,467-image evaluation **includes** those 1,000 images; therefore, learning-rate selection is **not** based on an independent validation set. The learning-rate results reported should come from **Loop 4 executed through this project's CLI**, rather than from exploratory one-off scripts with different batch sizes or seed-reset behavior.

### Tables and plots

After the evaluation runs, generate the Markdown tables and figures from the saved JSON files:

```bash
python report_tables.py
```

The report-generation script produces the ASR summary tables and saves:

- `results/plot_steps.png` — ASR versus PGD steps.
- `results/plot_mask_lr.png` — ASR versus mask learning rate.

### PowerShell example: main Part B table

```powershell
foreach ($R in 0.25, 0.5) {
    foreach ($T in $false, $true) {
        foreach ($I in "gradcam", "random") {
            $extra = @()
            if ($T) { $extra += "--targeted" }
            python main.py --mode attack --mask learned --mask-init $I --cam-layer layer4 --rho $R --steps 50 --batch-size 128 @extra
        }
    }
}
```

The `zero_maps` mode and `report_tables.py` must be implemented before their documented commands are run.
