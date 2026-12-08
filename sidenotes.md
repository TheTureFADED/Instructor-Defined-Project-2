# Side notes – Why pooling and LayerNorm fail in the Transformer run

Both problems come from one fact: **FordA has only 1 feature per time step**. Each sample has shape **(500, 1)**: 500 time steps × 1 channel. Most layers in this model expect several channels, and with only one, two of them silently stop working.

---

## 1. Why the pooling doesn't work (`channels_last`)

`GlobalAveragePooling1D` averages over **one axis** and throws it away. The `data_format` setting decides which axis:

| Setting | Treats (500, 1) as | Averages over | Output |
|---|---|---|---|
| `channels_last` | 500 steps × 1 channel | the **500 time steps** | **1 number** per sample |
| `channels_first` | 500 channels × 1 step | the **1 step** (does nothing) | **500 numbers** per sample |

**Why averaging over time destroys the signal:** each FordA series is normalized to **mean ≈ 0**. Averaging all 500 values of a series gives its mean, which is **≈ 0 for every sample**, faulty engine or not.

*Example:* two different signals, A = [2, −1, −3, 2] and B = [−2, 3, 1, −2]. They look completely different, but both average to **0**. After `channels_last` pooling, the classifier sees **0 and 0**, so it cannot tell them apart.

So the classifier sees the same input for every sample, learns to always predict the more common class (51.59% = that class's share of the test set), and the loss stays at **0.693 = ln 2**, the loss of a 50/50 guess.

`channels_first` "works" only because it averages over an axis of size 1, which changes nothing: all **500 values pass through** to the Dense layer. That is also why the parameter count jumps: the Dense layer goes from 1×128 + 128 = **256** to 500×128 + 128 = **64,128** parameters (29,258 → 93,130 in total).

---

## 2. Why the LayerNorm doesn't work (1 channel)

LayerNorm normalizes **each time step across its features**:

$$\text{LN}(x) = \gamma \cdot \frac{x - \text{mean}(x)}{\text{std}(x)} + \beta$$

The mean and std are taken over the features **at one time step**, not over time.

- **With 64 features** at a time step, e.g. [0.3, −1.2, 0.8, …], the mean and std are meaningful, and the output keeps the *pattern* across those features.
- **With 1 feature**, e.g. [0.7], the mean is 0.7, so x − mean = **0**. The output is always **0 · γ + β = β**: the same learned constant at **every time step, for every sample**.

So inside each Transformer block:
1. **Attention output → LayerNorm → constant β.**
2. **Residual add:** `res = β + inputs`. The raw signal survives **only** because the residual connection adds the input back.
3. **Feed-forward output → LayerNorm → another constant.**
4. **Residual add:** the input plus another constant.

After 4 blocks, the output is just **the raw input + a constant**. The attention and feed-forward layers learn nothing useful, because whatever they compute is erased by the LayerNorm that follows. The "Transformer" part is effectively switched off.

---

## 3. How the two combine

| Version | LayerNorm | Pooling | What the classifier sees | Result |
|---|---|---|---|---|
| Keras code now (`channels_last`) | broken → blocks output input + constant | averages over time | ≈ the same number for every sample | **51.6%** (guessing) |
| Fixed (`channels_first`) | still broken | keeps all 500 values | the **raw signal** (+ constant) | **~85%**, but the MLP head does the work, not attention |
| + `Conv1D(64, 1)` embedding | **works** (64 features) | averages over the 64 features | 500 values, but mixed by order-blind attention | **~75%** (worse and unstable) |

**Summary:** with a single input channel, LayerNorm turns every attention and feed-forward output into a constant, so only the residual connections carry the signal. `channels_last` pooling then averages that signal over time to ≈ 0 for every sample, while `channels_first` keeps all 500 values, which lets the MLP head classify the raw signal.
