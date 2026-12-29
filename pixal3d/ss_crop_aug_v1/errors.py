"""Expected geometry rejection uses the existing bounded corpus replacement."""
from ..datasets.comob_stage2_ss import ComobStage2SSReadError


class CropAugGeometryRejected(ComobStage2SSReadError):
    """A valid source pair cannot be represented by this selected crop policy."""
