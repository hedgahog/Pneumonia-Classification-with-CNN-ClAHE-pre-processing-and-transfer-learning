"""Command-line options shared by the two transfer-learning scripts (03, 04)."""
from . import config


def _fraction(value):
    v = float(value)
    if not 0.0 < v <= 1.0:
        raise ValueError("must be in (0, 1]")
    return v


def add_two_stage_args(parser, head_lr=config.HEAD_LR):
    parser.add_argument("--stage1-epochs", type=int, default=config.STAGE1_EPOCHS,
                        help=f"Stage 1 (frozen base, head only) epochs (default {config.STAGE1_EPOCHS})")
    parser.add_argument("--epochs", type=int, default=config.EPOCHS,
                        help=f"Stage 2 (fine-tuning) epochs (default {config.EPOCHS})")
    parser.add_argument("--head-lr", type=float, default=head_lr,
                        help=f"Stage 1 learning rate (default {head_lr})")
    parser.add_argument("--finetune-lr", type=float, default=config.FINETUNE_LR,
                        help=f"Stage 2 learning rate (default {config.FINETUNE_LR})")
    parser.add_argument("--unfreeze-fraction", type=_fraction, default=config.UNFREEZE_FRACTION,
                        help=f"Fraction of the base's layers unfrozen in stage 2 "
                             f"(default {config.UNFREEZE_FRACTION})")
    parser.add_argument("--dropout", type=float, default=config.TRANSFER_DROPOUT,
                        help=f"Dropout before the output layer (default {config.TRANSFER_DROPOUT})")
    return parser
