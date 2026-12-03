"""Nr3D dense captioning (``data/Nr3D/nr3d_{train,val}.{json,txt}``): the ScanRefer dataset on Nr3D annotations."""
from datasets.unified_densecap_scanrefer import Dataset as _ScanReferDensecap


class Dataset(_ScanReferDensecap):
    ANN_DIR = "Nr3D"
    ANN_STEM = "nr3d_{split}"
    TASK_NAME = "nr3d"
    LABEL = "Nr3D"
