"""Imports the original EasyEdit FT and dataset code without its __init__.

``import easyeditor`` executes every package ``__init__``, which pulls in
all algorithms. In the ``lalmke-mend`` environment (transformers 4.46, used
for the paper's DeSTA and Qwen runs) this fails because EFK imports
``AudioFlamingo3ForConditionalGeneration``. Here, the packages on the path
to the modules we need are registered as empty namespace modules, so only
those module files run. The editing and prompt code is therefore the
original code, not a copy.

``LALM_edit_dataset.py`` also imports ``transformers.audio_utils.load_audio``
at module level. It is used only by ``AudioFlamingo3Dataset``. When the
installed transformers lacks it, a stub that raises on call is installed.
"""

import importlib
import os
import sys
import types

from common import EASYEDIT_DIR

_PKG_ROOT = os.path.join(EASYEDIT_DIR, "easyeditor")
_PACKAGES = (
    "easyeditor",
    "easyeditor.models",
    "easyeditor.models.ft",
    "easyeditor.trainer",
    "easyeditor.util",
    "easyeditor.dataset",
    "easyeditor.dataset.processor",
)


def _register_packages() -> None:
    """Registers empty package modules so their __init__ files are skipped."""
    for name in _PACKAGES:
        if name in sys.modules:
            continue
        module = types.ModuleType(name)
        module.__path__ = [os.path.join(_PKG_ROOT, *name.split(".")[1:])]
        module.__package__ = name
        sys.modules[name] = module


def _ensure_load_audio() -> None:
    """Installs a raising ``load_audio`` stub if transformers lacks it."""
    audio_utils = importlib.import_module("transformers.audio_utils")
    if hasattr(audio_utils, "load_audio"):
        return

    def load_audio(*args, **kwargs):
        raise RuntimeError(
            "transformers.audio_utils.load_audio is unavailable in this "
            "environment; run AudioFlamingo3 with lalmke-phi4.")

    audio_utils.load_audio = load_audio


# Snapshot of DeSTA-ntu/Llama-3.1-8B-Instruct in EasyEdit/.cache that the
# paper's DeSTA FT runs used (outputs dated 2025-08-30 and 2026-01-24). The
# hub copy updated on 2026-01-27 moved the chat template to
# chat_template.jinja, which transformers 4.46 cannot read, and also changed
# tokenizer.json.
DESTA_LLM_REPO = "DeSTA-ntu/Llama-3.1-8B-Instruct"
DESTA_LLM_REVISION = "6de5ebc026ac99a48dc0661e4e9debb307db722c"


def pin_desta_tokenizer(cache_dir: str) -> None:
    """Pins every load of the DeSTA LLM tokenizer to the original snapshot.

    Both ``DeSTA25AudioDataset.__init__`` and
    ``DeSTA25AudioModel._setup_generation`` call
    ``AutoTokenizer.from_pretrained(DESTA_LLM_REPO, ...)``. This wraps that
    classmethod so those calls resolve to ``DESTA_LLM_REVISION`` in
    ``cache_dir`` without editing either code base.

    Args:
      cache_dir: The EasyEdit cache holding the original snapshot.
    """
    from transformers import AutoTokenizer

    original = AutoTokenizer.from_pretrained.__func__

    def from_pretrained(cls, name, *args, **kwargs):
        if name == DESTA_LLM_REPO:
            kwargs["cache_dir"] = cache_dir
            kwargs["revision"] = DESTA_LLM_REVISION
        return original(cls, name, *args, **kwargs)

    AutoTokenizer.from_pretrained = classmethod(from_pretrained)


_register_packages()
_ensure_load_audio()

_ft_main = importlib.import_module("easyeditor.models.ft.ft_lalm_main")
_ft_hparams = importlib.import_module("easyeditor.models.ft.ft_lalm_hparams")
_datasets = importlib.import_module("easyeditor.dataset.LALM_edit_dataset")

apply_ft_to_lalm = _ft_main.apply_ft_to_lalm
FTLALMHyperParams = _ft_hparams.FTLALMHyperParams
DATASET_CLASSES = {
    "DeSTA": _datasets.DeSTA25AudioDataset,
    "Qwen": _datasets.Qwen2AudioDataset,
    "AudioFlamingo3": _datasets.AudioFlamingo3Dataset,
}
