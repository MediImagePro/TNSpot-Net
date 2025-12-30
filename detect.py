import warnings
warnings.filterwarnings('ignore')
from ultralytics import RTDETR

# 预测框粗细和颜色修改问题可看<使用说明.md>

if __name__ == '__main__':
    model = RTDETR(r'E:\RTDETR-prune\runs\train\DDTI-our\weights\best.pt') # select your model.pt path
    model.predict(source='TN3k2.0/images/test',
                  conf=0.25,
                  project=r'E:\RTDETR-prune\可视化',
                  name='TN3Kours',
                  save=True,
                  #visualize=True,# visualize model features maps
                  line_width=2, # line width of the bounding boxes
                  # show_conf=False, # do not show prediction confidence
                   show_labels=True, # do not show prediction labels
                  # save_txt=True, # save results as .txt file
                  # save_crop=True, # save cropped images with results
                  )