# ComfyUI-BEN3

[BEN3-Background Erase Network](https://github.com/PramaLLC/BEN3) BEN3 next-generation image and video background removal model, developed by BackgroundErase / Prama LLC. 

---

## 1. install and model  安装和模型
[PramaLLC/BEN3](https://huggingface.co/PramaLLC/BEN3/tree/main)  

```
git clone https://github.com/smthemex/ComfyUI-BEN3.git

ComfyUI/
├── custom_nodes/ComfyUI-BEN3/          ← 本插件
└── models/background_removal/
    └──ban3.pt # or  ben3.safetensors               ← 权重
```

## 2. Example 示例
![](https://github.com/smthemex/ComfyUI-BEN3/blob/main/example_workflows/example.png)

## Citation
```
@misc{meyer2026mhfnetmultihypothesisfusionnetwork,
    title={MHFNet: Multi-Hypothesis Fusion Network for Dichotomous Image Segmentation},
    author={Maxwell Meyer and Jack Spruyt},
    year={2026},
    eprint={2611.38399},
    archivePrefix={arXiv},
    primaryClass={cs.CV},
    url={https://arxiv.org/abs/2611.38399}
}
```