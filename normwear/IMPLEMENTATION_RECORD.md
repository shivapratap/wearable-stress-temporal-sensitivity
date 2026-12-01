# Study 2A NormWear reproducibility record

This project record identifies the NormWear implementation used in the complementary representation analysis. It is not a public data or code deposit.

- Official repository release: [`v1.0.0-alpha`](https://github.com/Mobile-Sensing-and-UbiComp-Laboratory/NormWear/releases/tag/v1.0.0-alpha)
- Repository commit: `ae87d940d907e1a0d104d313bde968aa8ce23099`
- Main checkpoint: `normwear_pretrain_ckpt.pth`
- Checkpoint SHA-256: `36d0bca18356ccfc8e8916058bf838f26f1212a646f5780b487ad78581a92561`
- Checkpoint size: 544,579,503 bytes
- Adapter source: `02_code/feasibility/study2e_normwear_adapter_v1.py`
- Adapter SHA-256: `88cef0d5433c27802d6899dbe97c69ef0a5a3f436fce7bf13bb27813d2c6bc09`
- Environment lock: `data/study2e/normwear_adapter_requirements.lock`
- Environment lock SHA-256: `86e58f45029b51114c6e376098d7247e55fafbf91d5b16f7a70e8eb5ae98cd8f`
- Embedding input protocol: SciPy polyphase resampling to 65 Hz with linear edge extension; ten 390-sample segments; linear detrending and Gaussian smoothing (sigma 1.3, reflected boundary); CLS patch index 0, averaged across ten segments within channel and concatenated across channels.
- Checkpoint exposure: the cited NormWear paper lists WESAD for downstream evaluation, not among its reported pretraining datasets. Exact exposure history of this checkpoint is incomplete; Non-EEG pretraining exposure is unverified.

The manuscript reports scientific processing and endpoint details; this record preserves implementation identifiers for project traceability. Public availability has not been established.
