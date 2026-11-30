import torch
from tqdm import tqdm
from pathlib import Path
import pandas as pd


from dataset import get_dataloaders
from transforms import TrainTransform, ValTransform
from model import load_model
from huggingface_hub import snapshot_download
from args import parse_args


args = parse_args()

def load_model_from_hf(args):

    model_id = f"PlantNet/plantnet-300k-v2-{args.model}"
    model_dir = snapshot_download(model_id)
    return load_model(args.model, f"{model_dir}/model.pth", device=args.device)

model = load_model_from_hf(args)

train_transform = TrainTransform(
        crop_size=args.crop_size,
        scale_min=args.scale_min,
    )
eval_transform = ValTransform(
        resize_size=args.resize_size,
        crop_size=args.crop_size,
    )

_, _, test_loader, num_classes = get_dataloaders(
    args, train_transform, eval_transform
)

print(test_loader.dataset.metadata.columns)


def infer_test(model, data_loader, args):

    device = torch.device(args.device)
    use_amp = device.type == "cuda"
    outputs = []

    
    with torch.inference_mode():
        for images, labels in tqdm(data_loader, desc="Evaluation", leave=False):
            images = images.to(device, non_blocking=use_amp)
            labels = labels.to(device, non_blocking=use_amp)
            
            with torch.autocast(
                device_type=device.type, dtype=torch.float16, enabled=use_amp
            ):
                output = model(images)
                outputs.append(output.logits)

        logits = torch.cat(outputs, dim=0).cpu()

        logits = pd.DataFrame(logits, columns=[f"class_logit_{i}" for i in range(logits.shape[1])])
    
    metadata = data_loader.dataset.metadata

    final_info = pd.concat([metadata, logits], axis=1)

    final_info.to_csv("testset_inference.csv")
            

infer_test(model, test_loader, args)