# Reference Anchors

These are the papers the fine-tuning APIs and recipes follow. They are not a complete bibliography;
[method defaults](method_defaults.md) records where Meristax's defaults deviate from them.

## Transfer recipes and regularization

- Kumar et al. 2022, LP-FT / feature distortion.
- Li et al. 2018, L2-SP.
- Li et al. 2019, DELTA.
- Lee et al. 2019, Mixout.
- Kirkpatrick et al. 2017, EWC.
- Foret et al. 2021, SAM, as an optimizer-side reference only.
- He et al. 2022, MAE (partial fine-tuning: tune the last blocks, freeze the others).

## Parameter-efficient methods

- Hu et al. 2021, LoRA.
- Dettmers et al. 2023, QLoRA (LoRA on every linear layer but the output layer).
- Liu et al. 2024, DoRA.
- Kalajdzievski 2023, rsLoRA.
- Meng et al. 2024, PiSSA.
- Hayou et al. 2024, LoRA+.
- Zhang et al. 2023, AdaLoRA.
- Zhang et al., LoRA-FA (v3, corrected B-gradient).
- Albert et al. 2025, RandLoRA.
- Paischer et al. 2024, EVA initialization.
- Gao et al. 2024, FourierFT.
- Kopiczko et al. 2023/2024, VeRA.
- Qiu et al. 2023, OFT; Liu et al. 2024, BOFT.
- Houlsby et al. 2019, adapters.
- Pfeiffer et al. 2020/2021, adapter variants and AdapterFusion.
- Chen et al. 2022, AdaptFormer.
- Jia et al. 2022, Visual Prompt Tuning.
- Lester et al. 2021, prompt tuning.
- Li and Liang 2021, prefix tuning.
- Liu et al. 2021, P-tuning v2.
- Liu et al. 2022, IA3.
- Lian et al. 2022, SSF.

## Model merging

- Wortsman et al. 2022, WiSE-FT and model soups.
- Ilharco et al. 2022/2023, task vectors.
- Yadav et al. 2023, TIES.
- Yu et al. 2023/2024, DARE.
- Davari and Belilovsky 2023/2024, Model Breadcrumbs.
- Stoica et al. 2024/2025, KnOTS.
- Matena and Raffel 2021/2022, Fisher merging.
- Jin et al. 2022/2023, RegMean.
