# Design Sitemap

An index of Meristax's design specs. Each spec is the authoritative description of the behavior it covers.

| Document                                             | Author        | Primary Component                                                                                                                                                                       |
| ---------------------------------------------------- | ------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [01-sam3.md](01-sam3.md)                             | clementpoiret | [`meristax.vision.models.sam3`](../../src/meristax/vision/models/sam3/): SAM 3.1 image and video segmentation. Accepted.                                                                |
| [02-pretrained-weights.md](02-pretrained-weights.md) | clementpoiret | `meristax.serialization`, `meristax._hub`, `meristax.finetune.serialization`: Safetensors checkpoints, stateful models, and Hub org. Accepted.                                          |
| [03-core-qat-and-qlora.md](03-core-qat-and-qlora.md) | clementpoiret | `meristax.quantize`, `meristax.core`, `meristax.finetune`, `meristax.serialization`: Core QAT, QLoRA/QDoRA/LoftQ, rematerialized resolution, and packed safetensors checkpoints. Draft. |
