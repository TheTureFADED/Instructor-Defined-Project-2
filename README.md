# Instructor-defined Project 2
## Time Series Modelling with Deep Learning: Classification using Transformer and Forecasting using LSTM

**Author:** Allan Zhang

**Repository:** [Instructor-Defined-Project-2](https://github.com/TheTureFADED/Instructor-Defined-Project-2)

**Based on the official Keras examples:** [Timeseries classification with a Transformer model](https://keras.io/examples/timeseries/timeseries_classification_transformer/) (Theodoros Ntakouris) and [Timeseries forecasting for weather prediction](https://keras.io/examples/timeseries/timeseries_weather_forecasting/) (Prabhanshu Attri, Yashika Sharma, Kristi Takach, Falak Shah).

---

## TL;DR

The Transformer code currently on the Keras page **does not train** (51.59% test accuracy, chance level), because its pooling layer was changed to `channels_last` after the published outputs were produced. With `channels_first` restored, I reproduced the published result: **84.8% ± 0.6%** over two runs (page: 84.32%). Adding an embedding so attention could actually work made the model worse (75.0% ± 3.3%).

The LSTM baseline reproduces the published result (**0.1319 ± 0.0070** validation MSE over 7 runs; page: 0.1267) but overfits after epoch 2. Lowering the learning rate from 0.001 to 0.00005 and training for 20 epochs removed the overfitting and gave the best result, **0.1060** (−19.5% vs the seeded baseline). A bigger LSTM did not help.

---

## 1. Objective

This project reproduces two Keras time-series examples, compares them in a small benchmark, and improves one of them (the LSTM) through controlled experiments. **Classification** maps a whole sequence to one label: the Transformer decides whether a 500-step engine-sensor signal (FordA, 3,601 train / 1,320 test series) comes from a faulty engine, measured by test accuracy. **Forecasting** predicts a future value: the LSTM predicts the temperature 12 hours ahead from the past 5 days of 7 weather features (Jena Climate, 2009–2016), measured by validation MSE (lower is better).

The two models work differently. An LSTM reads the sequence one step at a time and carries a memory state forward, while a Transformer uses self-attention to compare all time steps with each other at once, so it has no built-in sense of order unless position information is added.

## 2. Repository structure

```
├── notebooks/
│   ├── transformer/   # run1–2 (channels_last), run3/3b (channels_first), run4/4b (embedding)
│   └── lstm/          # baseline_run1–5 and 7, L2 (baseline run 6, seed 42), L1/L3/L4 (learning rate, seed 42), M1–M4 (no seed)
├── results/
│   ├── all_runs.csv              # every run: change, seed, params, epochs, metric
│   ├── lstm_lr_sweep_val_loss.png
│   ├── lstm_baseline_variation.png
│   └── lstm_loss/                # loss figure from each LSTM notebook
├── notes/
│   └── sidenotes.md              # why pooling and LayerNorm fail in the Transformer
└── README.md
```

Every notebook is saved **with its outputs** (model summary, training log, final evaluation and plots), so all results can be checked without re-running. Two early notebooks in `notebooks/transformer/unused/` are not used as results: one failed at `import keras` (no Keras on that kernel) and one stopped after epoch 1.

---

## 3. Task 1 – Transformer baseline (FordA)

All runs use the Keras settings (4 blocks, 4 heads, head size 256, `ff_dim=4`, MLP 128, dropout 0.25/0.4, Adam lr 1e-4, batch 64, up to 150 epochs, early stopping with patience 10).

| Run | Change | Params | Epochs | Test acc | Test loss |
|---|---|---:|---:|---:|---:|
| Keras page | — | 93,130 | 150 | **84.32%** | 0.354 |
| Run 1 / Run 2 | none (`channels_last`) | 29,258 | 53 / 15 | **51.59%** | 0.693 |
| Run 3 / Run 3b | pooling → `channels_first` | 93,130 | 126 / 123 | **84.32% / 85.23%** | 0.348 / 0.349 |
| Run 4 / Run 4b | + `Conv1D(64, 1)` embedding | 1,128,978 | 49 / 59 | **72.73% / 77.35%** | 0.535 / 0.508 |

**Why the original code failed.** The page's code uses `GlobalAveragePooling1D(data_format="channels_last")`, but the model summary printed on the same page (pooling output `(None, 500)`, a Dense layer with 64,128 parameters, 93,130 in total) only matches `channels_first`; with `channels_last` the Dense layer has 256 parameters and the model 29,258. The outputs were therefore produced by an older version and not regenerated (also reported in [keras-io issue #1813](https://github.com/keras-team/keras-io/issues/1813)). `channels_last` averages over the 500 time steps, and since FordA series are normalized to mean ≈ 0, every sample becomes almost the same number: the loss stays at 0.693 = ln 2 and the model predicts one class (51.59%). In addition, LayerNorm over a single input channel always outputs a constant, so the attention blocks add almost nothing; the signal survives only through the residual connections, and with `channels_first` the MLP head effectively classifies the raw 500-step signal.

<details><summary><b>Why the pooling and the LayerNorm fail (worked example)</b></summary>

FordA has only **1 feature per time step**, so each sample is **(500, 1)**.

**Pooling.** `GlobalAveragePooling1D` averages over one axis. `channels_last` averages over the **500 time steps**, giving 1 number per sample; `channels_first` treats the input as 500 channels × 1 step and averages over the size-1 axis, so all **500 values pass through**. Each FordA series is normalized to mean ≈ 0, so averaging over time gives ≈ 0 for every sample. For example, A = [2, −1, −3, 2] and B = [−2, 3, 1, −2] look completely different but both average to 0, so the classifier cannot tell them apart. It always predicts the more common class (51.59%), and the loss stays at 0.693 = ln 2.

**LayerNorm.** LayerNorm normalizes each time step across its features: LN(x) = γ · (x − mean(x)) / std(x) + β. With 64 features the mean and std are meaningful, but with **1 feature** x − mean(x) = 0, so the output is always the learned constant β at every time step for every sample. In each block, the attention and feed-forward outputs pass through LayerNorm and become constants; the raw signal survives only through the residual connections (`res = x + inputs`). After 4 blocks the output is just the input plus a constant, so the Transformer part is effectively switched off.

| Version | LayerNorm | Pooling | Classifier sees | Result |
|---|---|---|---|---|
| Keras code now (`channels_last`) | broken | averages over time | ≈ same number for every sample | 51.6% |
| Fixed (`channels_first`) | still broken | keeps all 500 values | the raw signal (+ constant) | ~85% (MLP does the work) |
| + `Conv1D(64, 1)` embedding | works (64 features) | averages over 64 features | 500 values mixed by order-blind attention | ~75% |

Full notes: [notes/sidenotes.md](notes/sidenotes.md).

</details>

**Making attention work.** A `Conv1D(64, 1)` embedding before the blocks gives LayerNorm and attention real input, but it made the model worse (75.0% ± 3.3%), overfit, and much less stable (4.6 points between identical runs vs 0.9 for Run 3). Likely causes are 12× more parameters for ~3,600 samples, no position information, and settings tuned for the small model. On FordA, a simple model on the ordered raw signal is a strong baseline.

---

## 4. Task 1 – LSTM baseline (Jena Climate)

The model is `Input → LSTM(32) → Dense(1)` (5,153 parameters), trained with Adam (lr 0.001), batch size 256, 10 epochs, MSE loss and early stopping (patience 5). The input is the past 720 raw steps sampled hourly (120 steps × 7 features), and the target is the temperature 12 hours later.

| Run | 1 | 2 | 3 | 4 | 5 | 6 (seed 42) | 7 | **Mean ± std** | Keras page |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Best val MSE | 0.1261 | 0.1402 | 0.1320 | 0.1391 | 0.1340 | 0.1317 | 0.1203 | **0.1319 ± 0.0070** | 0.1267 |
| Best epoch | 10 | 2 | 2 | 2 | 2 | 10 | 10 | | 10 |

The published result (0.1267) lies inside my range of 0.120–0.140, so the baseline **reproduces**. In 4 of 7 runs the best validation loss is at epoch 2; after that, training loss keeps falling while validation loss rises, so **overfitting starts early**. Because identical code varies by up to 0.020 between runs, small differences in later experiments must be read with care. This contrast also separated the two Task 1 results: the LSTM varied randomly between runs, while the Transformer failed identically every time, which pointed to a structural bug rather than bad luck.

![LSTM baseline variation](results/lstm_baseline_variation.png)

<details><summary>Training vs validation loss of each baseline run (notebook figures)</summary>

<table>
<tr><td align="center"><img src="results/lstm_loss/baseline_run1.png" width="300"><br><sub>Run 1 · best 0.1261</sub></td><td align="center"><img src="results/lstm_loss/baseline_run2.png" width="300"><br><sub>Run 2 · best 0.1402</sub></td></tr>
<tr><td align="center"><img src="results/lstm_loss/baseline_run3.png" width="300"><br><sub>Run 3 · best 0.1320</sub></td><td align="center"><img src="results/lstm_loss/baseline_run4.png" width="300"><br><sub>Run 4 · best 0.1391</sub></td></tr>
<tr><td align="center"><img src="results/lstm_loss/baseline_run5.png" width="300"><br><sub>Run 5 · best 0.1340</sub></td><td align="center"><img src="results/lstm_loss/L2_baseline_seed42.png" width="300"><br><sub>Run 6 (seed 42) · best 0.1317</sub></td></tr>
<tr><td align="center"><img src="results/lstm_loss/baseline_run7.png" width="300"><br><sub>Run 7 · best 0.1203</sub></td></tr>
</table>

</details>

---

## 5. Task 2 – Improving the LSTM forecaster

Each change was chosen from what the baseline curves showed. The seeded runs change only one setting at a time; the earlier unseeded hidden-size and dropout runs changed two (see Section 10). The final runs use `keras.utils.set_random_seed(42)`; two runs with the same seed gave identical results for their first 10 epochs, so the seed makes training reproducible on the Colab T4.

| Modification | Setting | Seed | Best val MSE | Best epoch |
|---|---|---|---:|---:|
| Baseline | lr 0.001, 10 epochs | 42 | 0.1317 | 10 |
| **1. Learning rate** | lr 0.01 / 0.005 | none / 42 | 0.2096 / 0.1487 | 8 / 7 |
| | lr **0.00005** | 42 | **0.1197** | 10 |
| **2. Training length** | lr 0.00005, **20 epochs** | 42 | **0.1060** | 20 |
| **3. Hidden size** | 64 / 128 units (lr 0.0005) | none | 0.1256 / 0.1397 | 2 / 2 |
| Other | dropout 0.2 + 20 epochs | none | 0.1098 | 19 |

**Learning rate and training length.** Larger learning rates were unstable and worse. At lr 0.00005, validation loss fell every epoch and training and validation loss stayed close, so the model no longer overfit. Since it was still improving at epoch 10, training for 20 epochs brought it to **0.1060**, with training ≈ validation (0.1058 vs 0.1060): the best result in the project, 19.5% better than the seeded baseline. The early overfitting was mostly a learning-rate problem.

**Hidden size and dropout.** A bigger LSTM did not help: 64 and 128 units (both at lr 0.0005) peaked at epoch 2 and then overfit, and 128 was worse than 64. The dropout run changed two settings at once (dropout and 20 epochs), and its validation loss at epoch 10 (0.1245) was close to the baseline, so its gain most likely came from training longer rather than from dropout.

![LSTM learning-rate sweep](results/lstm_lr_sweep_val_loss.png)

**Training vs validation loss (notebook figures).** Learning rate (blue = training, red = validation; the plots count epochs from 0):

<table>
<tr><td align="center"><img src="results/lstm_loss/L1_lr0.005_seed42.png" width="300"><br><sub>lr 0.005 · best 0.1487</sub></td><td align="center"><img src="results/lstm_loss/L2_baseline_seed42.png" width="300"><br><sub>lr 0.001 (baseline) · best 0.1317</sub></td></tr>
<tr><td align="center"><img src="results/lstm_loss/L3_lr0.00005_seed42.png" width="300"><br><sub>lr 0.00005, 10 ep · best 0.1197</sub></td><td align="center"><img src="results/lstm_loss/L4_lr0.00005_ep20_seed42.png" width="300"><br><sub>lr 0.00005, 20 ep · best 0.1060</sub></td></tr>
<tr><td align="center"><img src="results/lstm_loss/M1_lr0.01.png" width="300"><br><sub>lr 0.01 (no seed) · best 0.2096</sub></td></tr>
</table>

Hidden size and dropout:

<table>
<tr><td align="center"><img src="results/lstm_loss/M2_hl64_lr0.0005.png" width="300"><br><sub>64 units · best 0.1256</sub></td><td align="center"><img src="results/lstm_loss/M3_hl128_lr0.0005.png" width="300"><br><sub>128 units · best 0.1397</sub></td></tr>
<tr><td align="center"><img src="results/lstm_loss/M4_dropout0.2_ep20.png" width="300"><br><sub>dropout 0.2 + 20 ep · best 0.1098</sub></td></tr>
</table>

---

## 6. Benchmark summary

| Model | Dataset | Setting | Params | Metric | Result |
|---|---|---|---:|---|---|
| Transformer (page code) | FordA | `channels_last` | 29,258 | test acc | 51.59% |
| Transformer (fixed) | FordA | `channels_first` | 93,130 | test acc | **84.8% ± 0.6%** |
| Transformer + embedding | FordA | `Conv1D(64,1)` | 1,128,978 | test acc | 75.0% ± 3.3% |
| LSTM baseline | Jena | lr 0.001, 10 epochs | 5,153 | val MSE | 0.1319 ± 0.0070 (7 runs) |
| LSTM best | Jena | lr 0.00005, 20 epochs | 5,153 | val MSE | **0.1060** |

The fixed Transformer reproduces the published accuracy, and the LSTM improves on the published validation loss by about 16% (0.1060 vs 0.1267). For the LSTM, the improvement came from the training settings (learning rate and epochs); in both models, a bigger architecture did not help.

---

## 7. Questions

**Which model did you find easier to understand, and why?**

The LSTM felt easier, because I could understand how the model was doing by watching the training and validation loss curves. From the curves I could detect fitting problems (overfitting or underfitting), which made it easier to change the hyperparameters and fine-tune it.

**What improvement did you try, and what did you learn from it?**

For the LSTM, I tried changing the learning rate (0.01, 0.005, 0.001 and 0.00005), the number of epochs (10 → 20), the hidden size (64 and 128 units) and dropout. I used a fixed random seed (42) so that each run changed only one thing and the results could be reproduced. For the Transformer, I found that the published code does not match what the authors show on their page: after changing the pooling to `channels_first` the model trained and reached about 85%, and then I also tried adding an embedding layer.

I learned how to read the training and validation loss curves together. When the training loss kept falling but the validation loss went up, I knew the model was overfitting; when both were still falling at the last epoch, I knew it could train longer. To find the best way to fix it, I searched online: Stack Overflow, a deep learning textbook and other websites. If I could not find a solution myself, I asked AI to help.

In the end, the improvements came from changing the hyperparameters: a smaller learning rate (0.00005) and more epochs (20) gave the best LSTM result, 0.1060 compared with 0.1317 for the baseline. Making the architecture bigger did not help: the bigger LSTMs overfit faster, and the Transformer with the embedding layer was less accurate (about 75%) than the simple fixed version.

---

## 8. Related work

The two models build on the LSTM (Hochreiter & Schmidhuber, 1997) and the Transformer (Vaswani et al., 2017). Layer Normalization (Ba et al., 2016) normalizes across the features of each position, which explains why it fails with a single input feature. The dropout experiments follow Srivastava et al. (2014) and Gal & Ghahramani (2016) for dropout in recurrent networks. FordA comes from the UCR archive (Dau et al., 2019). Simple deep baselines without feature engineering (MLP, FCN, ResNet) were proposed by Wang et al. (2017), and hybrid models such as LSTM-FCN (Karim et al., 2018) add an LSTM branch to a convolutional network. On FordA, Ismail Fawaz et al. (2019) report mean test accuracies of 73.0% for an MLP, 90.4% for FCN and 92.0% for ResNet. My best Transformer (84.8%) sits between the MLP and the convolutional models, consistent with it behaving mostly like an MLP on the raw signal.

Later work adds an input projection and positional encodings to time-series Transformers (Zerveas et al., 2021) or uses patches as tokens (Nie et al., 2023), and Zeng et al. (2023) show that self-attention partly loses order information, with simple linear models often beating Transformer forecasters, which supports my embedding result. Henderson et al. (2018) show that random seeds alone can mislead, and Karpathy (2019), the Google Deep Learning Tuning Playbook (Godbole et al., 2023) and Goodfellow et al. (2016, Ch. 11) recommend fixed seeds and one change at a time, the protocol used here.

---

## 9. Usage and reproduction

**Requirements:** a Google account. Everything runs in Google Colab (Python, TensorFlow and Keras are pre-installed); no local setup is needed. Both datasets download automatically inside the notebooks.

**Steps:**
1. Open a notebook in Colab: `https://colab.research.google.com/github/TheTureFADED/Instructor-Defined-Project-2/blob/main/notebooks/<folder>/<name>.ipynb`
2. Runtime → Change runtime type → **T4 GPU**. On CPU the Transformer takes about 20 minutes per epoch instead of 15 seconds.
3. Runtime → **Restart session and run all**.
4. Check the model summary (output shapes and parameter count), the epoch log and the final `model.evaluate` output against the tables above.

| To reproduce | Notebook | Expected result | Time on T4 |
|---|---|---|---|
| Transformer, fixed baseline | `notebooks/transformer/run3_channels_first.ipynb` | ~84–85% test accuracy, 93,130 params | ~30 min |
| Transformer, original bug | `notebooks/transformer/run1_channels_last.ipynb` | 51.59%, 29,258 params | ~10 min |
| Transformer + embedding | `notebooks/transformer/run4_embed64.ipynb` | ~73–77% | ~20 min |
| LSTM baseline (seed 42) | `notebooks/lstm/L2_baseline_seed42.ipynb` | 0.1317 val MSE | ~10 min |
| LSTM best (seed 42) | `notebooks/lstm/L4_lr0.00005_ep20_seed42.ipynb` | 0.1060 val MSE | ~20 min |

**Trained models:** model weights are not stored in this repository (they are small and quick to retrain). Each notebook trains its model from scratch; the seeded LSTM notebooks (seed 42) reproduce the reported numbers exactly on a Colab T4, while unseeded runs vary within the ranges shown in Sections 3–4.

**Environment:** Google Colab default runtime (Oct–Nov 2026) on an NVIDIA T4 GPU; exact library versions were not recorded.

---

## 10. Limitations and future work

Some comparisons are not fully controlled: the hidden-size and dropout runs were made before the fixed seed was introduced and changed the learning rate or the number of epochs at the same time, so dropout on its own was not isolated. The LSTM was compared with the baseline and the published log but not with a simple persistence forecast ("temperature in 12 h = temperature now"), and the error was not converted to °C. Most settings were run once, so small differences should be read as trends rather than proof.

Natural next steps are seeded runs of the remaining handout examples (dropout alone, two stacked LSTM layers, input length, batch size), more epochs at learning rate 0.00005 (the curve was still falling at epoch 20), and, for the Transformer, `channels_last` pooling after the embedding, a wider feed-forward layer and positional information, which address the likely causes of the embedding result.

---

## 11. AI usage statement

I used Claude (Anthropic) as an assistant throughout this project. Claude helped me plan the infrastructure, search for project resources, detect and fix bugs, read my notebook outputs and turn the training logs and model summaries into tables. For the Transformer example, it helped identify the `channels_last` pooling issue and the single-channel LayerNorm problem, pointed to keras-io issue #1813, and suggested the `channels_first` fix and the `Conv1D(64, 1)` embedding experiment. It also recommended the experimental protocol (a fixed random seed, one change per run, repeated runs reported as mean ± std), compiled the experiment log, drafted the structure and parts of the text of this README, produced the comparison charts from my logged results, and helped find the related work in Section 8.

All experiments were run in Google Colab, and every number reported here was checked against the saved notebook outputs.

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

---

*The notebooks are modified versions of the official Keras examples (keras-io, Apache License 2.0); original authors are credited at the top of this README.*