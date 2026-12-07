# CMPE 401 – Instructor-defined Project 2
## Time Series Modelling with Deep Learning: Transformer Classification & LSTM Forecasting

**Author:** Allan Zhang
**Repositories:**
- Transformer classification (FordA): https://github.com/TheTureFADED/Timeseries-classification-with-a-Transformer-model
- LSTM forecasting (Jena Climate): https://github.com/TheTureFADED/Timeseries-forecasting-for-weather-prediction

**Based on the official Keras examples:**
- [Timeseries classification with a Transformer model](https://keras.io/examples/timeseries/timeseries_classification_transformer/) (Theodoros Ntakouris)
- [Timeseries forecasting for weather prediction](https://keras.io/examples/timeseries/timeseries_weather_forecasting/) (Prabhanshu Attri, Yashika Sharma, Kristi Takach, Falak Shah)

My work in this repository is the runs, the bug analysis, the modifications and the benchmark.

---

## TL;DR

- **Transformer (FordA):** the code currently on the Keras page **does not train** (test accuracy 51.59%, chance level). Its pooling layer uses `channels_last`, but the outputs printed on the page come from an older `channels_first` version. With `channels_first` restored I reproduced the published result exactly: **84.32% test accuracy**.
- **Why it works at all:** LayerNorm over a single input channel outputs a constant, so the attention blocks add almost nothing; the raw signal survives through the residual connections and the MLP head does most of the work. Adding a 64-channel embedding so attention could actually work made the model **worse: 75.0% ± 3.3% over two runs**.
- **LSTM (Jena):** the baseline reproduces (best val MSE **0.1343 ± 0.0066** over 4 runs) but overfits after epoch 2 in 3 of 4 runs. Best result so far: **0.1098** with dropout 0.2 + 20 epochs (not yet a clean single-variable comparison).
- **Main lessons:** published code and published outputs can disagree; identical code can differ by several points between runs; and a simple model on the raw signal is a strong baseline. All three agree with the published literature (Section 8).

---

## 1. Objective

| | Task A: Classification | Task B: Forecasting |
|---|---|---|
| Example | Transformer classification | LSTM weather forecasting |
| Dataset | FordA (engine sensor, UCR archive) | Jena Climate (weather station, 2009–2016) |
| Question | Does this 500-step signal come from a faulty engine? | What will the temperature be ~12 hours from now? |
| Data size | 3,601 train / 1,320 test series | ~420k rows, 10-minute intervals |
| Input | 500 time steps × 1 feature | 120 hourly steps (5 days) × 7 features |
| Output | one of 2 classes | one real number |
| Loss / metric | cross-entropy / accuracy | mean squared error (MSE) |

**Classification vs. forecasting.** Classification maps a whole sequence to one label. Forecasting predicts a future value of the signal, so the target is continuous and the data must be split by time (train on the past, validate on the future) to avoid leaking future information.

**Transformer vs. LSTM.** An LSTM reads the sequence one step at a time and carries a memory state forward. A Transformer uses self-attention to compare all time steps with each other at once, so it has no built-in sense of order unless position information is added.

## 2. Repository structure

```
├── notebooks/
│   ├── transformer/
│   │   ├── run1_channels_last.ipynb             # was timeseries_classification_transformer.ipynb
│   │   ├── run2_channels_last.ipynb             # was ..._11_05_v2.ipynb
│   │   ├── run3_channels_first.ipynb            # was ..._11_14.ipynb
│   │   ├── run4_embed64.ipynb                   # was ..._11_14_transfor4block.ipynb
│   │   └── run4b_embed64_repeat.ipynb           # was ..._11_15.ipynb
│   └── lstm/
│       ├── baseline_run1.ipynb                  # was timeseries_weather_forecasting_10_04.ipynb
│       ├── baseline_run2.ipynb                  # was ..._11_05.ipynb
│       ├── baseline_run3.ipynb                  # was ..._11_05_v2.ipynb
│       ├── baseline_run4.ipynb                  # was timeseries_weather_forecasting.ipynb
│       ├── M1_lr0.01.ipynb                      # was twf_learningRate0001.ipynb (lr is 0.01)
│       ├── M2_hl64_lr0.0005.ipynb               # was ..._11_05_v3.ipynb
│       ├── M3_hl128_lr0.0005.ipynb              # was ..._11_06_hl128_lr000005.ipynb
│       └── M4_dropout0.2_ep20.ipynb             # was ..._11_08_dropout.ipynb
├── results/          # figures and CSV logs
└── README.md
```
Suggested names on the left; current file names in the comments. Two other notebooks are not used as results: `..._transformer_10_04.ipynb` (failed at `import keras`, it ran on a kernel without Keras) and `..._transformer_11_05.ipynb` (stopped after epoch 1).

All notebooks run on Google Colab with a T4 GPU: Runtime → Change runtime type → T4 GPU → Run all.

---

## 3. Task 1 – Reproducing the Transformer baseline (FordA)

### 3.1 Settings (unchanged from Keras)
`head_size=256`, `num_heads=4`, `ff_dim=4`, `num_transformer_blocks=4`, `mlp_units=[128]`, `dropout=0.25`, `mlp_dropout=0.4`, Adam lr = 1e-4, batch size 64, max 150 epochs, `EarlyStopping(patience=10, restore_best_weights=True)`, 20% validation split.

### 3.2 Results

| Run | Change | Params | Epochs (best) | Train acc | Best val acc | **Test acc** | Test loss |
|---|---|---:|---|---:|---:|---:|---:|
| Keras page (published output) | — | 93,130 | 150 | ~95% | ~84% | **84.32%** | 0.354 |
| Run 1 | none (`channels_last`) | 29,258 | 53 (early stop) | 51.1% | 51.9% | **51.59%** | 0.693 |
| Run 2 | none (`channels_last`) | 29,258 | 15 (early stop) | 51.4% | 50.8% | **51.59%** | 0.693 |
| Run 3 | pooling → `channels_first` | 93,130 | 126 (116) | 94.4% | 84.7% | **84.32%** | 0.348 |
| Run 4 | Run 3 + `Conv1D(64, 1)` embedding | 1,128,978 | 49 (39) | 86.8% | ~74% | **72.73%** | 0.535 |
| Run 4b | repeat of Run 4 (same code) | 1,128,978 | 59 (49) | 90.2% | ~76% | **77.35%** | 0.508 |

Time per epoch on a T4 GPU: ~15 s (Runs 1–3), ~22 s (Runs 4, 4b).

### 3.3 Why the original code did not train

**1. The code on the Keras page does not match its own outputs.** The page's code uses
`GlobalAveragePooling1D(data_format="channels_last")`, but the model summary printed on the same page shows the pooling output as `(None, 500)` and the next Dense layer with 64,128 parameters. That is only possible with `channels_first`:

| Pooling setting | Pooling output | Dense(128) params |
|---|---|---|
| `channels_last` (code on page, my Runs 1–2) | `(None, 1)` | 1×128 + 128 = 256 |
| `channels_first` (old code, my Run 3) | `(None, 500)` | 500×128 + 128 = 64,128 ✅ page |

The page's outputs were produced by an older `channels_first` version and were not regenerated after the code changed. The same mismatch is reported in [keras-io issue #1813](https://github.com/keras-team/keras-io/issues/1813). My Run 3 reproduces the published model summary (93,130 parameters) and test accuracy (84.32%, i.e. 1,113 of 1,320 test series correct) exactly.

**2. `channels_last` pooling erases the signal.** It averages over the 500 time steps. FordA series are z-normalized per sample (mean ≈ 0), so every sample becomes almost the same number. The classifier can only predict one class: loss stays at 0.693 = ln 2, and test accuracy equals the majority-class share (51.59%) in both runs.

**3. LayerNorm over one channel outputs a constant.** LayerNorm normalizes each time step across its features. With 1 feature, x − mean(x) = 0, so the output is the learned offset β, the same at every time step. The attention and feed-forward paths therefore add only a constant. The raw signal survives only through the residual connections (`res = x + inputs`).

**Why Run 3 still reaches 84%:** `channels_first` averages over the size-1 channel axis, keeping all 500 values, so the MLP head classifies the raw (shifted) signal directly. The 84% comes mostly from the MLP, not from attention.

### 3.4 Making attention work (Runs 4 and 4b)

To give LayerNorm and attention real input, I added `layers.Conv1D(filters=64, kernel_size=1)` before the encoder blocks (the only change from Run 3). The parameter count rose 12× (93,130 → 1,128,978). The model learned (loss fell from 0.69), but it generalized worse:

- validation loss stalled around 0.48–0.55 while training accuracy kept rising → overfitting;
- test accuracy dropped to **75.0% ± 3.3%** (two runs: 72.73%, 77.35%);
- the two identical runs differed by **4.6 points**, while Run 3 matched the Keras page to the exact sample: the larger model is much less stable.

Likely reasons: 12× more parameters for ~3,600 training samples; no position information (self-attention ignores order, and a 1×1 embedding treats each time step independently), whereas in Run 3 the MLP saw the 500 values in order; and hyperparameters (lr, `head_size`, dropout) tuned for the small model.

**Conclusion:** making the Transformer blocks "work" did not make the model better on FordA. A simple model on the raw, ordered signal is a strong baseline here. This matches published findings (Section 8).
<!-- Optional future run: num_transformer_blocks=0 (MLP only) to test this directly; or kernel_size=3 with 2 blocks -->

---

## 4. Task 1 – Reproducing the LSTM baseline (Jena Climate)

### 4.1 Settings (unchanged from Keras)
7 selected features, normalized with training statistics; sampled hourly (`step=6`); input = past 720 raw steps (5 days → 120 hourly steps); target = temperature 72 raw steps (12 h) after the window. Model: `Input → LSTM(32) → Dense(1)`, 5,153 parameters. Adam lr = 0.001, batch size 256, 10 epochs, MSE loss, `EarlyStopping(patience=5)` + `ModelCheckpoint` (best weights).

**Parameter check:** LSTM = 4 × (32 × (32 + 7) + 32) = 5,120; Dense = 32 + 1 = 33; total 5,153 ✅ matches `model.summary()`.

### 4.2 Results (same code, no seed)

| Run | Best val MSE | Best epoch | Stopped at |
|---|---:|---:|---:|
| 1 (Oct 4) | 0.1261 | 10 | 10 (limit) |
| 2 (Nov 5) | 0.1402 | 2 | 7 (early stop) |
| 3 (Nov 5, v2) | 0.1320 | 2 | 7 (early stop) |
| 4 | 0.1391 | 2 | 7 (early stop) |
| **Mean ± std** | **0.1343 ± 0.0066** | | |

Time per epoch on a T4 GPU: ~56–63 s.

<!-- TODO: add the author's final val_loss from the Keras page log for comparison -->

**Observations:**
- In 3 of 4 runs the best validation loss is at **epoch 2**; afterwards training loss keeps falling (≈0.127 → 0.104) while validation loss rises → **overfitting starts early**.
- The run-to-run spread (0.014 between best and worst) is as large as many of the effects tested below, so single runs must be read with care.

### 4.3 What Task 1 taught me
- **LSTM:** results change between identical runs → differences are **random variation**.
- **Transformer:** results were identical and at chance → the failure was **structural** (a code bug), not bad luck.

---

## 5. Task 2 – Improving the LSTM forecaster

### 5.1 Protocol
Each change is chosen from what the baseline curves showed (observation → hypothesis → change), and only one variable changes per experiment. Results are compared against the baseline's run-to-run spread.
<!-- TODO: add keras.utils.set_random_seed(42) to every final run, and ideally 2–3 seeds per setting -->

### 5.2 Results so far

| ID | Change from baseline | Params | Best val MSE | Best epoch / stopped | Clean? |
|---|---|---:|---:|---|---|
| Baseline | — (LSTM 32, lr 0.001, 10 epochs) | 5,153 | 0.1343 ± 0.0066 | 2 / 7 (3 of 4 runs) | — |
| M1 | lr **0.01** | 5,153 | 0.2096 | 8 / 10 (limit) | ✅ one change |
| M2* | LSTM **64** + lr **0.0005** | 18,497 | 0.1256 | 2 / 7 | ❌ two changes |
| M3* | LSTM **128** + lr **0.0005** | 69,761 | 0.1397 | 2 / 7 | ❌ two changes |
| M4* | **dropout 0.2** + epochs **20** | 5,153 | **0.1098** | 19 / 20 (limit) | ❌ two changes |

**M1 – learning rate 0.01.** *Observation:* the baseline already reaches its best point in 2 epochs. *Result:* clearly worse (best 0.2096 at epoch 8) and unstable: validation loss jumped 0.42 → 0.24 → 0.42 in the first three epochs. The step size is too large.

**M2\* vs M3\* – hidden size.** Both use lr 0.0005, so this pair is a clean hidden-size comparison: 64 units → 0.1256, 128 units → 0.1397. Bigger was not better; both still peak at epoch 2 and then overfit. (The 0.014 gap is about 2× the baseline std, so it is a likely trend, not proof.)

**M4\* – dropout + longer training.** *Observation:* the baseline overfits early. *Result:* validation loss kept falling to epoch 19 (0.1624 → 0.1098; train 0.1871 → 0.0938). But at epoch 10 it was 0.1245, about the same as the baseline run that reached epoch 10 (0.1261). So most of the gain came from epochs 11–19 (training longer), and the effect of dropout alone is not yet clear.

### 5.3 Remaining clean runs
<!-- TODO: fill in after running -->

| ID | Change | Purpose | Best val MSE |
|---|---|---|---|
| New baseline | LSTM 32, lr 0.0005, seed 42 | makes 32 / 64 / 128 units a clean set with M2*, M3* | |
| E1 | epochs 20, **no** dropout | separates dropout from training length (vs M4*) | |
| E2 | dropout 0.2, epochs 10 | dropout alone | |
| Reference | persistence: T(t+12h) = T(now) | does the LSTM beat a trivial forecast? | |

---

## 6. Benchmark summary

| Model | Dataset | Setting | Params | Metric | Result |
|---|---|---|---:|---|---|
| Transformer (page code) | FordA | `channels_last` | 29,258 | test acc | 51.59% (fails) |
| Transformer (fixed) | FordA | `channels_first` | 93,130 | test acc | **84.32%** |
| Transformer + embedding | FordA | `Conv1D(64,1)` | 1,128,978 | test acc | 75.0% ± 3.3% (2 runs) |
| LSTM baseline | Jena | LSTM 32, lr 0.001 | 5,153 | val MSE | 0.1343 ± 0.0066 (4 runs) |
| LSTM best so far | Jena | dropout 0.2, 20 epochs | 5,153 | val MSE | **0.1098** (1 run) |

<!-- TODO: update the LSTM rows after the clean runs -->

---

## 7. Questions

**Which model did you find easier to understand, and why?**
<!-- TODO: answer in your own words -->

**What improvement did you try, and what did you learn from it?**
<!-- TODO: answer in your own words -->

---

## 8. Related work

**Original architectures**
- **LSTM** – Hochreiter & Schmidhuber (1997) introduced the gated memory cell that the forecasting model uses.
- **Transformer** – Vaswani et al. (2017) introduced self-attention; the Keras example adapts its encoder block to time series.
- **Layer Normalization** – Ba, Kiros & Hinton (2016) define normalization across the features of each position, which is why it fails with a single input feature (Section 3.3).
- **Dropout** – Srivastava et al. (2014); Gal & Ghahramani (2016) for dropout in recurrent networks (Section 5).

**Time-series classification and the FordA benchmark**
- **The UCR archive** (Dau et al., 2019) is the source of FordA, a 2-class sensor dataset with 3,601 training and 1,320 test series of length 500.
- **Wang, Yan & Oates (2017)** proposed MLP, FCN and ResNet as simple end-to-end baselines without feature engineering. Their FCN also uses global average pooling.
- **Ismail Fawaz et al. (2019)** trained 8,730 deep models on 97 datasets and found ResNet to be the strongest deep baseline overall.
- **Published FordA accuracies** for comparison: MLP ≈ 77%, FCN ≈ 91–92%, ResNet ≈ 93–97%, LSTM-FCN ≈ 97% (Wang et al., 2017; Karim et al., 2018). My best Transformer (84.32%) is above the published MLP but below convolutional models, consistent with my finding that this model behaves mostly like an MLP on the raw signal.

**Transformers for time series**
- **Zerveas et al. (2021)** add a learned input projection (as in my Run 4) and positional encodings to a Transformer encoder for multivariate time-series classification and regression.
- **Zeng et al. (2023)** question whether Transformers are effective for time-series forecasting: self-attention is permutation-invariant, so order information is partly lost, and one-layer linear models (DLinear) outperformed several Transformer forecasters. This supports my Run 4 result.
- **Nie et al. (2023), PatchTST** fix part of this by splitting a series into patches used as input tokens, instead of one token per time step.

**Reproducibility and tuning practice**
- **Henderson et al. (2018)** show that random seeds alone can change results enough to mislead, which is why I repeat runs and report mean ± std.
- **Karpathy (2019)**, the **Google Deep Learning Tuning Playbook** (Godbole et al., 2023), and **Goodfellow et al. (2016, Ch. 11)** recommend fixing seeds, checking the model and loss at initialization, and changing one thing at a time.

---

## 9. How to reproduce

1. Open a notebook in Colab (`https://colab.research.google.com/github/TheTureFADED/<repo>/blob/main/<path>.ipynb`).
2. Runtime → Change runtime type → T4 GPU.
3. Runtime → Restart and run all. Both datasets download automatically.
4. Check the model summary (output shapes and parameter count), the epoch log, and the final `model.evaluate` output.

Results can vary between runs and GPUs, especially without a fixed seed (Sections 3.4 and 4.2).
<!-- TODO: record Python / TensorFlow / Keras versions: import tensorflow as tf; print(tf.__version__, keras.__version__) -->

---

## 10. AI usage statement

I used **Claude (Anthropic)** as an assistant during this project. All experiments were run by me in Google Colab, and I checked every number reported in this README against my own notebook outputs.

**What Claude helped with:**
- **Planning:** explaining the project handout and suggesting a step-by-step plan and timeline.
- **Analysing results:** reading my uploaded notebooks and extracting the training logs, model summaries and final metrics into tables.
- **Debugging the Transformer:** helping identify the `channels_last` pooling issue and the single-channel LayerNorm problem, finding that the Keras page's printed outputs come from an older `channels_first` version, and pointing to keras-io issue #1813.
- **Suggesting changes:** the `channels_first` fix (Run 3) and the `Conv1D(64, 1)` embedding (Runs 4, 4b).
- **Experiment design:** recommending a fixed random seed, one change per run, repeated runs with mean ± std, and a persistence baseline (including its code).
- **Documentation:** compiling the experiment log, drafting the structure and parts of the text of this README, and finding the related work in Section 8.

**What I did myself:**
- Ran all baseline and modified notebooks and made the code changes in Colab.
- Decided which experiments to keep and how to interpret them.
- Wrote the answers to the project questions in Section 7. <!-- only keep this line if true -->
- <!-- add anything else you did -->

---

## References

- Ba, J. L., Kiros, J. R., & Hinton, G. E. (2016). Layer Normalization. *arXiv:1607.06450*.
- Dau, H. A., Bagnall, A., Kamgar, K., Yeh, C.-C. M., Zhu, Y., Gharghabi, S., Ratanamahatana, C. A., & Keogh, E. (2019). The UCR Time Series Archive. *IEEE/CAA Journal of Automatica Sinica*, 6(6), 1293–1305. https://arxiv.org/abs/1810.07758
- Gal, Y., & Ghahramani, Z. (2016). A Theoretically Grounded Application of Dropout in Recurrent Neural Networks. *NeurIPS 2016*. arXiv:1512.05287
- Godbole, V., Dahl, G. E., Gilmer, J., Shallue, C. J., & Nado, Z. (2023). *Deep Learning Tuning Playbook*. Google Research. https://github.com/google-research/tuning_playbook
- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Ch. 11 "Practical Methodology". MIT Press. https://www.deeplearningbook.org
- Henderson, P., Islam, R., Bachman, P., Pineau, J., Precup, D., & Meger, D. (2018). Deep Reinforcement Learning that Matters. *AAAI 2018*. https://arxiv.org/abs/1709.06560
- Hochreiter, S., & Schmidhuber, J. (1997). Long Short-Term Memory. *Neural Computation*, 9(8), 1735–1780.
- Ismail Fawaz, H., Forestier, G., Weber, J., Idoumghar, L., & Muller, P.-A. (2019). Deep learning for time series classification: a review. *Data Mining and Knowledge Discovery*, 33(4), 917–963. https://doi.org/10.1007/s10618-019-00619-1
- Karim, F., Majumdar, S., Darabi, H., & Chen, S. (2018). LSTM Fully Convolutional Networks for Time Series Classification. *IEEE Access*, 6. https://arxiv.org/abs/1709.05206
- Karpathy, A. (2019). A Recipe for Training Neural Networks. http://karpathy.github.io/2019/04/25/recipe/
- Nie, Y., Nguyen, N. H., Sinthong, P., & Kalagnanam, J. (2023). A Time Series is Worth 64 Words: Long-term Forecasting with Transformers. *ICLR 2023*. https://arxiv.org/abs/2211.14730
- Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I., & Salakhutdinov, R. (2014). Dropout: A Simple Way to Prevent Neural Networks from Overfitting. *JMLR*, 15, 1929–1958.
- Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention Is All You Need. *NeurIPS 2017*. https://arxiv.org/abs/1706.03762
- Wang, Z., Yan, W., & Oates, T. (2017). Time series classification from scratch with deep neural networks: A strong baseline. *IJCNN 2017*. https://arxiv.org/abs/1611.06455
- Zeng, A., Chen, M., Zhang, L., & Xu, Q. (2023). Are Transformers Effective for Time Series Forecasting? *AAAI 2023*, 37(9), 11121–11128. https://doi.org/10.1609/aaai.v37i9.26317
- Zerveas, G., Jayaraman, S., Patel, D., Bhamidipaty, A., & Eickhoff, C. (2021). A Transformer-based Framework for Multivariate Time Series Representation Learning. *KDD 2021*, 2114–2124. https://doi.org/10.1145/3447548.3467401
# Instructor-Defined-Project-
