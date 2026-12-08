"""Named model-variant registries that are authoritative factory inventories."""

from dataclasses import dataclass
from importlib import import_module
from types import ModuleType

ast = import_module("meristax.audio.models.ast")
language = import_module("meristax.language.models")
tabpfn = import_module("meristax.tabular.models.tabpfn")
t0 = import_module("meristax.timeseries.models.t0")
attnet = import_module("meristax.vision.models.attnet")
convnext = import_module("meristax.vision.models.convnext")
deq = import_module("meristax.vision.models.deq")
iformer = import_module("meristax.vision.models.iformer")
lowformer = import_module("meristax.vision.models.lowformer")
mobilenet = import_module("meristax.vision.models.mobilenet")
reduceformer = import_module("meristax.vision.models.reduceformer")
sam3 = import_module("meristax.vision.models.sam3.model")
vit = import_module("meristax.vision.models.vit")


@dataclass(frozen=True)
class ModelVariantRegistryCase:
    family: str
    module: ModuleType
    registry: dict[str, tuple[dict, dict]]


MODEL_VARIANT_REGISTRIES = (
    ModelVariantRegistryCase("ast", ast, ast._AST_REGISTRY),
    ModelVariantRegistryCase(
        "causal_text_transformer", language, language._CAUSAL_TEXT_REGISTRY
    ),
    ModelVariantRegistryCase("tabpfn", tabpfn, tabpfn._TABPFN_REGISTRY),
    ModelVariantRegistryCase("t0", t0, t0._T0_REGISTRY),
    ModelVariantRegistryCase("attnet", attnet, attnet._ATTNET_REGISTRY),
    ModelVariantRegistryCase("convnext", convnext, convnext._CONVNEXT_REGISTRY),
    ModelVariantRegistryCase("deq", deq, deq._DEQ_REGISTRY),
    ModelVariantRegistryCase("iformer", iformer, iformer._IFORMER_REGISTRY),
    ModelVariantRegistryCase("lowformer", lowformer, lowformer._LOWFORMER_REGISTRY),
    ModelVariantRegistryCase("mobilenetv3", mobilenet, mobilenet._MOBILENET_REGISTRY),
    ModelVariantRegistryCase(
        "reduceformer", reduceformer, reduceformer._REDUCEFORMER_REGISTRY
    ),
    ModelVariantRegistryCase("sam31", sam3, sam3._SAM3_REGISTRY),
    ModelVariantRegistryCase("vit", vit, vit._VIT_REGISTRY),
)
