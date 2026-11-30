| Model | Type | Training | Test accuracy % |
|---|---|---|---|
| **AfroXLMR-large-76L** (released, used by the notebook) | Afro-centric | multilingual stage 1 + char/affix + CRF, 1 run | **98.23** (unseen words 95.25) |
| AfroXLMR-large-76L | Afro-centric | plain fine-tune, 5 runs | 98.36 ± 0.06 |
| AfroXLMR-large | Afro-centric | plain fine-tune, 5 runs | 98.25 ± 0.13 |
| AfroXLMR-large-76L | Afro-centric | plain fine-tune, Colab T4, 1 run | 98.32 |
| XLM-RoBERTa-large | General | plain fine-tune, Colab T4, 1 run | 97.34 |
| AfriBERTa-large | Afro-centric | plain fine-tune, Colab T4, 1 run | 97.76 |
| mBERT (cased) | General | plain fine-tune, Colab T4, 1 run | 96.78 |
| CRF baseline (hand-made features) | none | 1 run | 96.81 |
| Published best: AfroXLMR-large ([Dione et al., 2023](https://aclanthology.org/2023.acl-long.609/)) | Afro-centric | 5 runs | 98.4 |
