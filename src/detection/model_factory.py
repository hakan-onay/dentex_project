import torch
import torchvision
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor


def load_ssl_weights_into_fasterrcnn_backbone(model, ssl_checkpoint_path, device):
    ssl_state = torch.load(ssl_checkpoint_path, map_location=device)

    backbone_state = model.backbone.body.state_dict()
    matched = {}
    unmatched = []

    for k, v in ssl_state.items():
        if not k.startswith("encoder."):
            continue

        new_key = k.replace("encoder.", "")

        if new_key in backbone_state and backbone_state[new_key].shape == v.shape:
            matched[new_key] = v
        else:
            unmatched.append((k, new_key))

    backbone_state.update(matched)
    model.backbone.body.load_state_dict(backbone_state)

    print(f"SSL eşleşen backbone parametre sayısı: {len(matched)}")
    print(f"Eşleşmeyen parametre sayısı: {len(unmatched)}")

    return model


def get_faster_rcnn_model(
    num_classes: int,
    ssl_checkpoint_path=None,
    device="cpu",
    init_mode="random"
):
    if init_mode == "coco":
        model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights="DEFAULT")
    elif init_mode == "random":
        model = torchvision.models.detection.fasterrcnn_resnet50_fpn(
            weights=None,
            weights_backbone=None
        )
    else:
        raise ValueError(f"Geçersiz init_mode: {init_mode}")

    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

    if ssl_checkpoint_path is not None:
        model = load_ssl_weights_into_fasterrcnn_backbone(
            model=model,
            ssl_checkpoint_path=ssl_checkpoint_path,
            device=device
        )

    return model