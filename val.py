import warnings
warnings.filterwarnings('ignore')
from ultralytics import RTDETR



if __name__ == '__main__':
    model = RTDETR('')
    model.val(data='TN3k2.0/mydata.yaml',
              split='val',
              imgsz=640,
              batch=4,
              # save_json=True, # if you need to cal coco metrice
              project='runs/val',
              name='repvit-Gsconv',
