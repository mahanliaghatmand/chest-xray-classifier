"""Label names for the NIH ChestX-ray14 data on Hugging Face (chehablab/NIHChestXR).

The dataset stores each label as an integer index, so the training notebook ended up
with classes "0".."14". Index 0 is "No Finding" and the model learned it as a 15th output.
"""

LABEL_NAMES = {
    0: "No Finding",
    1: "Atelectasis",
    2: "Cardiomegaly",
    3: "Effusion",
    4: "Infiltration",
    5: "Mass",
    6: "Nodule",
    7: "Pneumonia",
    8: "Pneumothorax",
    9: "Consolidation",
    10: "Edema",
    11: "Emphysema",
    12: "Fibrosis",
    13: "Pleural Thickening",
    14: "Hernia",
}

NO_FINDING_ID = "0"


def class_name(class_id: str) -> str:
    return LABEL_NAMES[int(class_id)]
