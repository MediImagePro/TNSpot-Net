# Compress Experiment (For BiliBili魔鬼面具)
### Model:rtdetr-r18.yaml Dataset:Visdrone2019

```
------------------ train base model ------------------
model = RTDETR('ultralytics/cfg/models/rt-detr/rtdetr-r18.yaml')
model.train(data='dataset/data.yaml',
            cache=False,
            imgsz=640,
            epochs=300,
            batch=4,
            workers=4,
            device='0',
            # resume='', # last.pt path
            project='runs/train',
            name='visdrone',
            )
nohup python train.py > logs/rtdetr-r18-visdrone.log 2>&1 & tail -f logs/rtdetr-r18-visdrone.log
nohup python val.py > logs/rtdetr-r18-visdrone-test.log 2>&1 & tail -f logs/rtdetr-r18-visdrone-test.log
nohup python get_FPS.py --weights runs/train/visdrone/weights/best.pt --batch 8 --warmup 100 --testtime 200 > logs/rtdetr-r18-visdrone-fps.log 2>&1 & tail -f logs/rtdetr-r18-visdrone-fps.log
------------------ Lamp Exp1 ------------------
param_dict = {
    # origin
    'model': 'runs/train/visdrone/weights/best.pt',
    'data':'/root/dataset/dataset_visdrone/data.yaml',
    'imgsz': 640,
    'epochs': 300,
    'batch': 4,
    'workers': 4,
    'cache': False,
    'device': '0',
    'project':'runs/prune',
    'name':'rtdetr-r18-visdrone-lamp-exp1',
    
    # prune
    'prune_method':'lamp',
    'global_pruning': False, # 全局剪枝参数
    'speed_up': 1.5,
    'reg': 0.0005,
    'sl_epochs': 500,
    'sl_hyp': 'ultralytics/cfg/hyp.scratch.sl.yaml',
    'sl_model': None,
}
nohup python compress.py > logs/rtdetr-r18-visdrone-lamp-exp1.log 2>&1 & tail -f logs/rtdetr-r18-visdrone-lamp-exp1.log
nohup python val.py > logs/rtdetr-r18-visdrone-lamp-exp1-test.log 2>&1 & tail -f logs/rtdetr-r18-visdrone-lamp-exp1-test.log
nohup python get_FPS.py --weights runs/prune/rtdetr-r18-visdrone-lamp-exp1-prune/weights/prune.pt --batch 8 --device 0 --warmup 100 --testtime 200 > logs/rtdetr-r18-visdrone-lamp-exp1-fps.log 2>&1 & tail -f logs/rtdetr-r18-visdrone-lamp-exp1-fps.log

------------------ Lamp Exp2 ------------------
param_dict = {
    # origin
    'model': 'runs/train/visdrone/weights/best.pt',
    'data':'/root/dataset/dataset_visdrone/data.yaml',
    'imgsz': 640,
    'epochs': 300,
    'batch': 4,
    'workers': 4,
    'cache': False,
    'device': '0',
    'project':'runs/prune',
    'name':'rtdetr-r18-visdrone-lamp-exp2',
    
    # prune
    'prune_method':'lamp',
    'global_pruning': False, # 全局剪枝参数
    'speed_up': 1.7,
    'reg': 0.0005,
    'sl_epochs': 500,
    'sl_hyp': 'ultralytics/cfg/hyp.scratch.sl.yaml',
    'sl_model': None,
}
nohup python compress.py > logs/rtdetr-r18-visdrone-lamp-exp2.log 2>&1 & tail -f logs/rtdetr-r18-visdrone-lamp-exp2.log
nohup python val.py > logs/rtdetr-r18-visdrone-lamp-exp2-test.log 2>&1 & tail -f logs/rtdetr-r18-visdrone-lamp-exp2-test.log
nohup python get_FPS.py --weights runs/prune/rtdetr-r18-visdrone-lamp-exp2-prune/weights/prune.pt --batch 8 --device 0 --warmup 100 --testtime 200 > logs/rtdetr-r18-visdrone-lamp-exp2-fps.log 2>&1 & tail -f logs/rtdetr-r18-visdrone-lamp-exp2-fps.log

------------------ Lamp Exp3 ------------------
param_dict = {
    # origin
    'model': 'runs/train/visdrone/weights/best.pt',
    'data':'/root/dataset/dataset_visdrone/data.yaml',
    'imgsz': 640,
    'epochs': 300,
    'batch': 4,
    'workers': 4,
    'cache': False,
    'device': '0',
    'project':'runs/prune',
    'name':'rtdetr-r18-visdrone-lamp-exp3',
    
    # prune
    'prune_method':'lamp',
    'global_pruning': False, # 全局剪枝参数
    'speed_up': 1.3,
    'reg': 0.0005,
    'sl_epochs': 500,
    'sl_hyp': 'ultralytics/cfg/hyp.scratch.sl.yaml',
    'sl_model': None,
}
nohup python compress.py > logs/rtdetr-r18-visdrone-lamp-exp3.log 2>&1 & tail -f logs/rtdetr-r18-visdrone-lamp-exp3.log
nohup python val.py > logs/rtdetr-r18-visdrone-lamp-exp3-test.log 2>&1 & tail -f logs/rtdetr-r18-visdrone-lamp-exp3-test.log
nohup python get_FPS.py --weights runs/prune/rtdetr-r18-visdrone-lamp-exp3-prune/weights/prune.pt --batch 8 --device 0 --warmup 100 --testtime 200 > logs/rtdetr-r18-visdrone-lamp-exp3-fps.log 2>&1 & tail -f logs/rtdetr-r18-visdrone-lamp-exp3-fps.log

------------------ Lamp Exp4 ------------------
param_dict = {
    # origin
    'model': 'runs/train/visdrone/weights/best.pt',
    'data':'/root/dataset/dataset_visdrone/data.yaml',
    'imgsz': 640,
    'epochs': 300,
    'batch': 4,
    'workers': 4,
    'cache': False,
    'device': '0',
    'project':'runs/prune',
    'name':'rtdetr-r18-visdrone-lamp-exp4',
    
    # prune
    'prune_method':'lamp',
    'global_pruning': False, # 全局剪枝参数
    'speed_up': 1.4,
    'reg': 0.0005,
    'sl_epochs': 500,
    'sl_hyp': 'ultralytics/cfg/hyp.scratch.sl.yaml',
    'sl_model': None,
}
nohup python compress.py > logs/rtdetr-r18-visdrone-lamp-exp4.log 2>&1 & tail -f logs/rtdetr-r18-visdrone-lamp-exp4.log
nohup python val.py > logs/rtdetr-r18-visdrone-lamp-exp4-test.log 2>&1 & tail -f logs/rtdetr-r18-visdrone-lamp-exp4-test.log
nohup python get_FPS.py --weights runs/prune/rtdetr-r18-visdrone-lamp-exp4-prune/weights/prune.pt --batch 8 --device 0 --warmup 100 --testtime 200 > logs/rtdetr-r18-visdrone-lamp-exp4-fps.log 2>&1 & tail -f logs/rtdetr-r18-visdrone-lamp-exp4-fps.log
```

### Model:rtdetr-r18.yaml Dataset:CrowdHuman
```
------------------ train base model ------------------
model = RTDETR('ultralytics/cfg/models/rt-detr/rtdetr-r18.yaml')
model.train(data='dataset/data.yaml',
            cache=False,
            imgsz=640,
            epochs=300,
            batch=4,
            workers=4,
            device='0',
            # resume='', # last.pt path
            project='runs/train',
            name='crowdhuman',
            )
nohup python train.py > logs/rtdetr-r18-crowdhuman.log 2>&1 & tail -f logs/rtdetr-r18-crowdhuman.log
nohup python val.py > logs/rtdetr-r18-crowdhuman-test.log 2>&1 & tail -f logs/rtdetr-r18-crowdhuman-test.log
nohup python get_FPS.py --weights runs/train/crowdhuman/weights/best.pt --batch 8 --warmup 100 --testtime 200 > logs/rtdetr-r18-crowdhuman-fps.log 2>&1 & tail -f logs/rtdetr-r18-crowdhuman-fps.log
------------------ Lamp Exp1 ------------------
param_dict = {
    # origin
    'model': 'runs/train/crowdhuman/weights/best.pt',
    'data':'/root/dataset/dataset_crowdhuman/data.yaml',
    'imgsz': 640,
    'epochs': 300,
    'batch': 4,
    'workers': 4,
    'cache': False,
    'device': '0',
    'project':'runs/prune',
    'name':'rtdetr-r18-crowdhuman-lamp-exp1',
    
    # prune
    'prune_method':'lamp',
    'global_pruning': False, # 全局剪枝参数
    'speed_up': 1.4,
    'reg': 0.0005,
    'sl_epochs': 500,
    'sl_hyp': 'ultralytics/cfg/hyp.scratch.sl.yaml',
    'sl_model': None,
}
nohup python compress.py > logs/rtdetr-r18-crowdhuman-lamp-exp1.log 2>&1 & tail -f logs/rtdetr-r18-crowdhuman-lamp-exp1.log
nohup python val.py > logs/rtdetr-r18-crowdhuman-lamp-exp1-test.log 2>&1 & tail -f logs/rtdetr-r18-crowdhuman-lamp-exp1-test.log
nohup python get_FPS.py --weights runs/prune/rtdetr-r18-crowdhuman-lamp-exp1-prune/weights/prune.pt --batch 8 --device 0 --warmup 100 --testtime 200 > logs/rtdetr-r18-crowdhuman-lamp-exp1-fps.log 2>&1 & tail -f logs/rtdetr-r18-crowdhuman-lamp-exp1-fps.log
```

### Model:rtdetr-r18.yaml Dataset:Seaship 20%
```
------------------ train base model ------------------
model = RTDETR('ultralytics/cfg/models/rt-detr/rtdetr-r18.yaml')
model.train(data='/root/dataset/dataset_seaship/data_exp.yaml',
            cache=False,
            imgsz=640,
            epochs=300,
            batch=8,
            workers=4,
            device='0',
            # resume='', # last.pt path
            project='runs/train',
            name='seaship',
            )
nohup python train.py > logs/rtdetr-r18-seaship.log 2>&1 & tail -f logs/rtdetr-r18-seaship.log
nohup python val.py > logs/rtdetr-r18-seaship-test.log 2>&1 & tail -f logs/rtdetr-r18-seaship-test.log
nohup python get_FPS.py --weights runs/train/seaship/weights/best.pt --batch 8 --warmup 100 --testtime 200 > logs/rtdetr-r18-seaship-fps.log 2>&1 & tail -f logs/rtdetr-r18-seaship-fps.log
------------------ group_taylor Exp1 ------------------
param_dict = {
    # origin
    'model': 'runs/train/seaship/weights/best.pt',
    'data':'/root/dataset/dataset_seaship/data_exp.yaml',
    'imgsz': 640,
    'epochs': 300,
    'batch': 8,
    'workers': 4,
    'cache': False,
    'device': '0',
    'project':'runs/prune',
    'name':'rtdetr-r18-seaship-group_taylor-exp1',
    
    # prune
    'prune_method':'group_taylor',
    'global_pruning': True, # 全局剪枝参数
    'speed_up': 1.7,
    'reg': 0.0005,
    'sl_epochs': 500,
    'sl_hyp': 'ultralytics/cfg/hyp.scratch.sl.yaml',
    'sl_model': None,
}
nohup python compress.py > logs/rtdetr-r18-seaship-group_taylor-exp1.log 2>&1 & tail -f logs/rtdetr-r18-seaship-group_taylor-exp1.log
nohup python val.py > logs/rtdetr-r18-seaship-group_taylor-exp1-test.log 2>&1 & tail -f logs/rtdetr-r18-seaship-group_taylor-exp1-test.log
nohup python get_FPS.py --weights runs/prune/rtdetr-r18-seaship-group_taylor-exp1-prune/weights/prune.pt --batch 8 --device 0 --warmup 100 --testtime 200 > logs/rtdetr-r18-seaship-group_taylor-exp1-fps.log 2>&1 & tail -f logs/rtdetr-r18-seaship-group_taylor-exp1-fps.log
------------------ group_norm Exp1 ------------------
param_dict = {
    # origin
    'model': 'runs/train/seaship/weights/best.pt',
    'data':'/root/dataset/dataset_seaship/data_exp.yaml',
    'imgsz': 640,
    'epochs': 300,
    'batch': 8,
    'workers': 4,
    'cache': False,
    'device': '0',
    'project':'runs/prune',
    'name':'rtdetr-r18-seaship-group_norm-exp1',
    
    # prune
    'prune_method':'group_norm',
    'global_pruning': True, # 全局剪枝参数
    'speed_up': 1.7,
    'reg': 0.0005,
    'sl_epochs': 500,
    'sl_hyp': 'ultralytics/cfg/hyp.scratch.sl.yaml',
    'sl_model': None,
}
nohup python compress.py > logs/rtdetr-r18-seaship-group_norm-exp1.log 2>&1 & tail -f logs/rtdetr-r18-seaship-group_norm-exp1.log
nohup python val.py > logs/rtdetr-r18-seaship-group_norm-exp1-test.log 2>&1 & tail -f logs/rtdetr-r18-seaship-group_norm-exp1-test.log
nohup python get_FPS.py --weights runs/prune/rtdetr-r18-seaship-group_norm-exp1-prune/weights/prune.pt --batch 8 --device 0 --warmup 100 --testtime 200 > logs/rtdetr-r18-seaship-group_norm-exp1-fps.log 2>&1 & tail -f logs/rtdetr-r18-seaship-group_norm-exp1-fps.log
------------------ Lamp Exp1 ------------------
param_dict = {
    # origin
    'model': 'runs/train/seaship/weights/best.pt',
    'data':'/root/dataset/dataset_seaship/data_exp.yaml',
    'imgsz': 640,
    'epochs': 300,
    'batch': 8,
    'workers': 4,
    'cache': False,
    'device': '0',
    'project':'runs/prune',
    'name':'rtdetr-r18-seaship-lamp-exp1',
    
    # prune
    'prune_method':'lamp',
    'global_pruning': True, # 全局剪枝参数
    'speed_up': 1.7,
    'reg': 0.0005,
    'sl_epochs': 500,
    'sl_hyp': 'ultralytics/cfg/hyp.scratch.sl.yaml',
    'sl_model': None,
}
nohup python compress.py > logs/rtdetr-r18-seaship-lamp-exp1.log 2>&1 & tail -f logs/rtdetr-r18-seaship-lamp-exp1.log
nohup python val.py > logs/rtdetr-r18-seaship-lamp-exp1-test.log 2>&1 & tail -f logs/rtdetr-r18-seaship-lamp-exp1-test.log
nohup python get_FPS.py --weights runs/prune/rtdetr-r18-seaship-lamp-exp1-prune/weights/prune.pt --batch 8 --device 0 --warmup 100 --testtime 200 > logs/rtdetr-r18-seaship-lamp-exp1-fps.log 2>&1 & tail -f logs/rtdetr-r18-seaship-lamp-exp1-fps.log
------------------ L1 Exp1 ------------------
param_dict = {
    # origin
    'model': 'runs/train/seaship/weights/best.pt',
    'data':'/root/dataset/dataset_seaship/data_exp.yaml',
    'imgsz': 640,
    'epochs': 300,
    'batch': 8,
    'workers': 4,
    'cache': False,
    'device': '0',
    'project':'runs/prune',
    'name':'rtdetr-r18-seaship-l1-exp1',
    
    # prune
    'prune_method':'l1',
    'global_pruning': True, # 全局剪枝参数
    'speed_up': 1.7,
    'reg': 0.0005,
    'sl_epochs': 500,
    'sl_hyp': 'ultralytics/cfg/hyp.scratch.sl.yaml',
    'sl_model': None,
}
nohup python compress.py > logs/rtdetr-r18-seaship-l1-exp1.log 2>&1 & tail -f logs/rtdetr-r18-seaship-l1-exp1.log
nohup python val.py > logs/rtdetr-r18-seaship-l1-exp1-test.log 2>&1 & tail -f logs/rtdetr-r18-seaship-l1-exp1-test.log
nohup python get_FPS.py --weights runs/prune/rtdetr-r18-seaship-l1-exp1-prune/weights/prune.pt --batch 8 --device 0 --warmup 100 --testtime 200 > logs/rtdetr-r18-seaship-l1-exp1-fps.log 2>&1 & tail -f logs/rtdetr-r18-seaship-l1-exp1-fps.log
------------------ group_hessian Exp1 ------------------
param_dict = {
    # origin
    'model': 'runs/train/seaship/weights/best.pt',
    'data':'/root/dataset/dataset_seaship/data_exp.yaml',
    'imgsz': 640,
    'epochs': 300,
    'batch': 8,
    'workers': 4,
    'cache': False,
    'device': '0',
    'project':'runs/prune',
    'name':'rtdetr-r18-seaship-group_hessian-exp1',
    
    # prune
    'prune_method':'group_hessian',
    'global_pruning': True, # 全局剪枝参数
    'speed_up': 1.7,
    'reg': 0.0005,
    'sl_epochs': 500,
    'sl_hyp': 'ultralytics/cfg/hyp.scratch.sl.yaml',
    'sl_model': None,
}
nohup python compress.py > logs/rtdetr-r18-seaship-group_hessian-exp1.log 2>&1 & tail -f logs/rtdetr-r18-seaship-group_hessian-exp1.log
nohup python val.py > logs/rtdetr-r18-seaship-group_hessian-exp1-test.log 2>&1 & tail -f logs/rtdetr-r18-seaship-group_hessian-exp1-test.log
nohup python get_FPS.py --weights runs/prune/rtdetr-r18-seaship-group_hessian-exp1-prune/weights/prune.pt --batch 8 --device 0 --warmup 100 --testtime 200 > logs/rtdetr-r18-seaship-group_hessian-exp1-fps.log 2>&1 & tail -f logs/rtdetr-r18-seaship-group_hessian-exp1-fps.log
------------------ Slim Exp1 ------------------
param_dict = {
    # origin
    'model': 'runs/train/seaship/weights/best.pt',
    'data':'/root/dataset/dataset_seaship/data_exp.yaml',
    'imgsz': 640,
    'epochs': 300,
    'batch': 8,
    'workers': 4,
    'cache': False,
    'device': '0',
    'project':'runs/prune',
    'name':'rtdetr-r18-seaship-slim-exp1',
    
    # prune
    'prune_method':'slim',
    'global_pruning': True, # 全局剪枝参数
    'speed_up': 1.7,
    'reg': 0.0005,
    'sl_epochs': 500,
    'sl_hyp': 'ultralytics/cfg/hyp.scratch.sl.yaml',
    'sl_model': None,
}
nohup python compress.py > logs/rtdetr-r18-seaship-slim-exp1.log 2>&1 & tail -f logs/rtdetr-r18-seaship-slim-exp1.log
nohup python val.py > logs/rtdetr-r18-seaship-slim-exp1-test.log 2>&1 & tail -f logs/rtdetr-r18-seaship-slim-exp1-test.log
nohup python get_FPS.py --weights runs/prune/rtdetr-r18-seaship-slim-exp1-prune/weights/prune.pt --batch 8 --device 0 --warmup 100 --testtime 200 > logs/rtdetr-r18-seaship-slim-exp1-fps.log 2>&1 & tail -f logs/rtdetr-r18-seaship-slim-exp1-fps.log
```

### 使用教程 视频链接:https://pan.baidu.com/s/1UDGfJEEo1yH93K_Qpy75Lw?pwd=n4yf
1. rtdetr剪枝使用教程一
2. Torch-Pruning库的安装教程 代码包链接:https://pan.baidu.com/s/1vbPxQzHAxmukWj1klowx_Q?pwd=igur
3. 多个改进点的跳层思路
4. 剪枝通道对比图和测fps的一些细节视频

### 怎么把剪枝的代码移植到自己的rtdetr项目中 视频链接:https://pan.baidu.com/s/1ORVSa25nBbvVqdkb1Phj3Q?pwd=mkdx
1. compress.py
2. compress.md
3. plot_channel_image.py
4. ultralytics/models/rtdetr/compress.py
5. ultralytics/models/rtdetr/c2f_transfer.py
6. ultralytics/nn/extra_modules/MyPruner.py
7. ultralytics/nn/extra_modules/prune_module.py
8. ultralytics/cfg/default.yaml
9. ultralytics/cfg/hyp.scratch.sl.yaml

### 改进示例剪枝教程 视频链接:https://pan.baidu.com/s/1gJpi8jUsxXrBY1dhjCex7A?pwd=di17
1. rtdetr-r18.yaml
2. yolov8-detr.yaml
3. rtdetr-goldyolo.yaml
4. rtdetr-C2f-FFCM.yaml
5. rtdetr-RGCSPELAN.yaml
6. rtdetr-slimneck-ASF.yaml
7. rtdetr-Faster.yaml
8. rtdetr-RepNCSPELAN.yaml
9. rtdetr-SOEP.yaml
10. rtdetr-MutilBackbone-DAF.yaml
11. rtdetr-CSP-MutilScaleEdgeInformationSelect.yaml