# Ready-to-import notebooks

Same notebook as `../LEARNS_v0.0018.ipynb`, with the SETTINGS block at the top of Cell 1 already filled in.

| File | Run it on | What it does |
|---|---|---|
| `prep_16k_100m_cpu.ipynb` | Kaggle, accelerator **None**, Internet on | Trains the shared 16,384-token tokenizer and prepares 2B tokens (enough for 30m and 100m), then stops. No GPU quota spent. |
| `train_100m_2xT4.ipynb` | Kaggle, **GPU T4 ×2**, Internet on, the prep version added as input | Trains 100m from the prepared data (`LEARNS_DATA_FROM=auto`). |

Both need the `HF_TOKEN` secret for the code data (The Stack). Without it they run without code.
