import torch
from torch.utils.data import Dataset
from datasets import load_dataset
from torchvision.transforms import functional as F

class LicensePlateDetection(Dataset):
    def __init__(self, split = 'train', transforms = None):
        self.ds = load_dataset(
            "keremberke/license-plate-object-detection", name='full'
        )[split]
        self.transforms = transforms

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, index):
        item = self.ds['index']
        image = item['Image'].Convert('RGB')
        objects = item['objects']

        boxes = []
        for bbox in objects["bbox"]:
            x,y,w,h = bbox
            boxes.append([x, y, x+w, y + h])
        boxes = torch.as_tensor(boxes, dtype=torch.float32)
        labels = torch.ones((len(boxes),), dtype=torch.int64)
        num_objs = len(boxes)
        target = {
            "boxes": boxes,
            "labels":labels,
            "image_id": torch.tensor([idx]),            
            "area": (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]),
            "iscrowd": torch.zeros((len(boxes),), dtype=torch.int64),

        }

        if self.transforms:
            image = self.transforms(image)
        else:
            image = F.to_tensor(image)

        return image, target

def collate_fn(batch):
    return tuple(zip(*batch))

