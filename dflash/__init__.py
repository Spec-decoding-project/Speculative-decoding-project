"""The dflash package: the DFlash block-diffusion drafter and the decoding methods built on it.

Core modules:
    restart_layers.py   DLayer: LoRA-tuned copies of the drafter's last layer(s), used as a second
                        drafter or as a corrector of the first draft's candidates
    redraft.py          the decoding loop and its plug-ins: plain DFlash, DDTree, second drafters,
                        correctors
    replay.py           decoding a saved answer again without the target's check, to count what
                        each method would have accepted
    model.py            the DFlash drafter and plain DFlash decoding (from the upstream repository)
    validation.py       the check that speculative output equals the target decoding alone

Supporting modules:
    follow.py, pair_scores.py   counts and trained scores that re-rank a tree's candidates
    stand_in.py                 a predictor of target states the target has not produced yet
    adapt.py                    low-rank (LoRA) adapters for the drafter
    shortlist.py, sharp.py      a faster output head over few tokens; sharper attention for long texts
    benchmark.py, cli.py        the `dflash` command (generate, benchmark)
    draft_editor.py, pair_editor.py, hindsight.py, online.py, secondary.py   earlier experiments

Usage:
    from dflash import DFlashDraftModel, sample

The names in __all__ are loaded on first use, so importing the package (for example to read the
command line's help) does not import PyTorch or the models.
"""

__all__ = [
    "DFlash2DraftModel",
    "DFlashDraftModel",
    "extract_context_feature",
    "load_and_process_dataset",
    "sample",
]


def __getattr__(name):
    if name == "load_and_process_dataset":
        from .benchmark import load_and_process_dataset

        return load_and_process_dataset

    if name in {"DFlashDraftModel", "DFlash2DraftModel", "extract_context_feature", "sample"}:
        from .model import (
            DFlash2DraftModel,
            DFlashDraftModel,
            extract_context_feature,
            sample,
        )

        return {
            "DFlashDraftModel": DFlashDraftModel,
            "DFlash2DraftModel": DFlash2DraftModel,
            "extract_context_feature": extract_context_feature,
            "sample": sample,
        }[name]

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
