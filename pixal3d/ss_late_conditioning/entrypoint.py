from ..tetris_crop_runtime.entrypoint import main as base_main, register as base_register
from .config import MODEL


def register(config):
    from .. import models
    from .models import LateConditioningSSFlowModel

    base_register(config)
    setattr(models, MODEL, LateConditioningSSFlowModel)
    if "ordered_index" in config["dataset"]["args"]:
        from .. import datasets, trainers
        from ..ss_ordered.dataset import OrderedDataset
        from ..ss_ordered.trainer import OrderedTrainer

        setattr(datasets, config["dataset"]["name"], OrderedDataset)
        setattr(trainers, config["trainer"]["name"], OrderedTrainer)


if __name__ == "__main__":
    base_main(register_fn=register)
