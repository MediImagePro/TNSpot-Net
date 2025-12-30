import warnings, os
# os.environ["CUDA_VISIBLE_DEVICES"]="-1"    # 代表用cpu训练 不推荐！没意义！ 而且有些模块不能在cpu上跑
os.environ["CUDA_VISIBLE_DEVICES"]="0"     # 代表用第一张卡进行训练  0：第一张卡 1：第二张卡

warnings.filterwarnings('ignore')
from ultralytics import RTDETR


if __name__ == '__main__':
    # model = RTDETR(r'E:\RTDETR-prune\rtdetr-repvit.yaml')
    model = RTDETR(r'E:\RTDETR-prune\repvit-slimneck.yaml')

   # model.load(r'E:\RTDETR-prune\runs\train\SE-MLCA-repvit-DSconv-Dwconv-CAA\weights\best.pt') # loading pretrain weights
    model.train(data='TN3k/mydata.yaml',
                cache=False,
                imgsz=640,
                epochs=150,
                workers=2,
                patience=50,
                device='0',
                #resume=r'E:\RTDETR-prune\runs\train\DDTI-R34\weights\last.pt', # last.pt path
                project='runs/train',
                name='TN3K-MIFFM'
