import re
from collections.abc import Sequence
from typing import Any, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
from jax.tree_util import DictKey, GetAttrKey, SequenceKey
from loguru import logger


def stringify_name(path: tuple) -> str:
    """Convert a JAX tree path into a dot-separated parameter name."""

    stringified = []
    for p in path:
        if isinstance(p, GetAttrKey):
            stringified.append(p.name)
        elif isinstance(p, SequenceKey):
            stringified.append(str(p.idx))
        elif isinstance(p, DictKey):
            stringified.append(str(p.key))
        else:
            raise TypeError(f"Unsupported tree path entry {p!r} in {path!r}.")
    return ".".join(stringified)


# Equinox names some weights `scale` (norms) or `kernel`; PyTorch calls them `weight`.
_EQUINOX_WEIGHT_COMPONENT = re.compile(r"(?<![^.])(?:scale|kernel)(?![^.])")


def torch_parameter_name(path: tuple, replace_cfg: dict[str, str]) -> str:
    """Map an Equinox parameter path to the PyTorch parameter name it converts from."""

    name = _EQUINOX_WEIGHT_COMPONENT.sub("weight", stringify_name(path))
    for old, new in replace_cfg.items():
        name = name.replace(old, new)
    return name


def expand_torch_tensor(tensor, pos: str, n: int):
    """Add ``n`` singleton axes before or after a Torch tensor."""

    padding = [None] * n
    match pos:
        case "before":
            return tensor[*padding, ...]
        case "after":
            return tensor[..., *padding]
        case _:
            raise ValueError(
                f"Invalid `pos`, expected one of [`before`, `after`], got: {pos}"
            )


def convert_params_from_torch(
    jax_model: eqx.Module,
    replace_cfg: dict[str, str],
    expand_cfg: dict[str, list],
    squeeze_cfg: dict[str, int | None],
    torch_whitelist: Sequence[str],
    jax_whitelist: Sequence[str],
    strict: bool = True,
    source: Literal["torchhub", "timm", "custom"] = "torchhub",
    torch_hub_cfg: dict | None = None,
    torch_model=None,
    timm_cfg: list | None = None,
    return_torch: bool = False,
):
    """
    Load weights from a torch hub model into an Equinox module.

    Args:
        jax_model (eqx.Module): A preexisting Jax model corresponding to the checkpoint to download.
        torch_hub_cfg (dict): Arguments passed to `torch.hub.load()`.
        replace_cfg (Dict[str, str]): Rename parameters from key to value.
        expand_cfg (Dict[str, list]): Config to reshape params, see `expand_torch_tensor`
        sqeeze_cfg (Dict[str, int|None]): Config to squeeze tensors, opposite of expand.
        torch_whitelist (Set[str]): Parameters to exclude from format conversion.
        jax_whitelist (Set[str]): Parameters to exclude from format conversion.
        strict (bool): Whether to crash on missing parameters one of the models.
        source (str): Torch Hub or timm.
        torch_hub_cfg (dict): args to pass to `torch.hub.load`.
        torch_model [torch.nn.Module]: Custom torch model
        timm_cfg (Optional[list]): args to pass to `timm.create_model`.
        return_torch (bool): Return both jax and torch models.
    """
    try:
        import timm
        import torch
    except ImportError as exc:
        raise ImportError(
            "PyTorch and timm are required for model conversion. Install Meristax "
            "with the 'torch' extra (for example, pip install \"meristax[torch]\")."
        ) from exc

    # Load the pytorch model
    match source:
        case "custom":
            if torch_model is None:
                raise ValueError(
                    "The `custom` source is selected but `torch_model` is None."
                )
        case "torchhub":
            if torch_hub_cfg is None:
                raise ValueError(
                    "The `torchhub` source is selected but `torch_hub_cfg` is None."
                )
            torch_model = torch.hub.load(**torch_hub_cfg)
        case "timm":
            if timm_cfg is None:
                raise ValueError(
                    "The `timm` source is selected but `timm_cfg` is None."
                )
            torch_model = timm.create_model(*timm_cfg)
        case _:
            raise ValueError(f"Unknown conversion source: {source!r}")

    torch_params = dict(torch_model.named_parameters())

    # Extract the parameters from the defined Jax model
    jax_params = eqx.filter(jax_model, eqx.is_array)
    jax_params_flat, jax_param_pytree = jax.tree_util.tree_flatten_with_path(jax_params)

    torch_params_flat = []
    for path, param in jax_params_flat:
        # Match the parameters' path of pytorch
        param_path = torch_parameter_name(path, replace_cfg)

        shape = param.shape

        if param_path not in torch_params:
            _msg = f"{param_path} ({shape}) not found in PyTorch model."
            if strict and param_path not in jax_whitelist:
                logger.error(_msg)
                raise AttributeError(_msg)

            if param_path in jax_whitelist:
                p = param
                logger.warning(
                    f"{_msg} Appending original parameters to flat param list because of `jax_whitelist`."
                )
            else:
                p = param
                logger.warning(
                    f"{_msg} Keeping the original JAX parameter because strict=False."
                )

            torch_params_flat.append(p)
            continue

        logger.info(f"Converting {param_path}...")
        torch_param = torch_params[param_path]

        if param_path in expand_cfg:
            torch_param = expand_torch_tensor(torch_param, *expand_cfg[param_path])
        if param_path in squeeze_cfg:
            torch_param = torch.squeeze(torch_param, dim=squeeze_cfg[param_path])

        if shape != torch_param.shape:
            _msg = f"`{param_path}`: expected shape ({shape}) does not match its pytorch implementation ({torch_param.shape})."
            logger.error(_msg)
            raise ValueError(_msg)

        torch_param = torch_param.detach().cpu().resolve_conj().resolve_neg()
        try:
            array = torch_param.numpy()
        except TypeError:
            array = torch_param.float().numpy()
        torch_params_flat.append(jnp.asarray(array, dtype=param.dtype))
        _ = torch_params.pop(param_path)

    loaded_params = jax.tree_util.tree_unflatten(jax_param_pytree, torch_params_flat)

    for path, param in torch_params.items():
        logger.warning(
            f"PyTorch parameters `{path}` ({param.shape}) were not converted."
        )
        if strict and path not in torch_whitelist:
            _msg = f"The PyTorch model contains parameters ({path}) that do not have a Jax counterpart."
            logger.error(_msg)
            raise AttributeError(_msg)

    if return_torch:
        return loaded_params, torch_model
    return loaded_params


def convert_torch_to_equinox(
    jax_model: eqx.Module,
    replace_cfg: dict | None = None,
    expand_cfg: dict | None = None,
    squeeze_cfg: dict | None = None,
    torch_whitelist: Sequence[str] = (),
    jax_whitelist: Sequence[str] = (),
    strict: bool = True,
    source: Literal["torchhub", "timm", "custom"] = "torchhub",
    torch_hub_cfg: dict | None = None,
    torch_model=None,
    timm_cfg: list | None = None,
    return_torch: bool = False,
) -> eqx.Module | tuple[eqx.Module, Any]:
    """
    Convert a PyTorch model from torch.hub to Equinox format.

    Args:
        jax_model: The Equinox model
        replace_cfg: Dict of parameter name replacements
        expand_cfg: Dict of dimensions to expand
        squeeze_cfg: Dict of dimensions to squeeze
        torch_whitelist: List of parameters allowed to be in PT model but not in Jax
        jax_whitelist: List of parameters allowed to be in Jax model but not in PT
        strict: Wether to raise an issue if not all weights are converted
        source (str): Torch Hub or timm.
        torch_hub_cfg (dict): torch.hub.load config
        torch_model [torch.nn.Module]: Custom torch model
        timm_cfg (Optional[list]): args to pass to `timm.create_model`.
        return_torch (bool): Return both jax and torch models.

    Returns:
        eqx.Module: Converted Equinox model in inference mode
    """
    replace_cfg = {} if replace_cfg is None else replace_cfg
    expand_cfg = {} if expand_cfg is None else expand_cfg
    squeeze_cfg = {} if squeeze_cfg is None else squeeze_cfg
    dynamic, static = eqx.partition(jax_model, eqx.is_array)
    converted_params = convert_params_from_torch(
        dynamic,
        replace_cfg,
        expand_cfg,
        squeeze_cfg,
        torch_whitelist,
        jax_whitelist,
        strict,
        source,
        torch_hub_cfg,
        torch_model,
        timm_cfg,
        return_torch,
    )
    if return_torch:
        converted_params, converted_torch = converted_params

    converted_model = eqx.nn.inference_mode(
        eqx.combine(converted_params, static), value=True
    )
    if return_torch:
        return converted_model, converted_torch.eval()
    return converted_model
