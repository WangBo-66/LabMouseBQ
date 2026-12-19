from pathlib import Path
from ultralytics import YOLO

ROOT = Path("")


def main():
    model = YOLO(str(ROOT / ""))

    model.train(
        data=str(ROOT / ""),

        epochs=200,
        patience=0,       # 关闭早停，按200轮训练
        imgsz=640,
        batch=16,
        device=0,
        workers=4,

        project=str(ROOT / ""),
        name="SCAPE-Pose",

        pretrained=True,
        seed=42,
        amp=True,
        cache=False,
        val=True,
        plots=True,
        save=True,

        degrees=15.0,
        translate=0.1,
        scale=0.5,
        shear=0.0,
        fliplr=0.0,        # 确认关键点翻转关系后再考虑开启
        flipud=0.0,
        mosaic=0.5,
        close_mosaic=10,
        mixup=0.0,
        copy_paste=0.0,
    )


if __name__ == "__main__":
    main()
