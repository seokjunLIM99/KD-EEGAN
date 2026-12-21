# KD-EEGAN

Place paired images with matching filenames in `<dataset>/trainA` (degraded) and `<dataset>/trainB` (clear). Put the pretrained files at `weights/teacher.pth`, `weights/yolov9-smoke.pt`, and `weights/vgg16.weight`.

## Train

```bash
python train.py
```
## Dataset

The dataset used in our study is available for download via the following link:

- [Download Dataset (Google Drive)](https://drive.google.com/drive/folders/1LZN_3D6Gz4LCiPDkBBKe303-8wkPAe5E?usp=sharing)
