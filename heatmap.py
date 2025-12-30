import warnings
warnings.filterwarnings('ignore')
warnings.simplefilter('ignore')

import torch, cv2, os
import numpy as np
from PIL import Image
from ultralytics.nn.tasks import attempt_load_weights
from pytorch_grad_cam import GradCAMPlusPlus, GradCAM, XGradCAM, EigenCAM, HiResCAM, LayerCAM, RandomCAM, EigenGradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image


# ========== letterbox 函数 ==========
def letterbox(im, new_shape=(640, 640), color=(114, 114, 114),
              auto=True, scaleFill=False, scaleup=True, stride=32):
    shape = im.shape[:2]  # current shape [height, width]
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)

    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    if not scaleup:
        r = min(r, 1.0)

    ratio = r, r
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]
    if auto:
        dw, dh = np.mod(dw, stride), np.mod(dh, stride)
    elif scaleFill:
        dw, dh = 0.0, 0.0
        new_unpad = (new_shape[1], new_shape[0])
        ratio = new_shape[1] / shape[1], new_shape[0] / shape[0]

    dw /= 2
    dh /= 2

    if shape[::-1] != new_unpad:
        im = cv2.resize(im, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    im = cv2.copyMakeBorder(im, top, bottom, left, right,
                            cv2.BORDER_CONSTANT, value=color)
    return im, ratio, (dw, dh)


# ========== GradCAM 目标 ==========
class RTDETRTarget:
    """ 使用预测框的最高分类分数作为目标 """
    def __init__(self, pred, index=0):
        self.scores = pred[:, 4:]
        self.boxes = pred[:, :4]
        self.index = index
        self.class_idx = int(self.scores[index].argmax())
        self.score = self.scores[index, self.class_idx]

    def __call__(self, model_output):
        return self.score


# ========== 主类 ==========
class rtdetr_heatmap:
    def __init__(self, weight, device, method, layer_idx,
                 conf_threshold=0.25, show_box=True):
        self.device = torch.device(device)

        # 加载模型
        ckpt = torch.load(weight)
        self.model_names = ckpt['model'].names
        base_model = attempt_load_weights(weight, self.device)
        base_model.eval()
        for p in base_model.parameters():
            p.requires_grad_(True)
        self.model = base_model

        # 打印所有卷积层
        modules_list = list(self.model.named_modules())
        print("\n===== 可选的 Conv 层列表 =====")
        for i, (name, module) in enumerate(modules_list):
            if isinstance(module, torch.nn.Conv2d):
                print(f"{i}: {name} {module}")
        print("=================================\n")

        # 根据序号选择 target layers
        self.target_layers = [modules_list[i][1] for i in layer_idx]

        # GradCAM 方法
        self.method = eval(method)(self.model, self.target_layers,
                                   use_cuda=self.device.type == 'cuda')

        # 其它参数
        self.conf_threshold = conf_threshold
        self.show_box = show_box
        self.colors = np.random.randint(0, 255, (len(self.model_names), 3)).tolist()

    def process(self, img_path, save_path):
        # 1. 读取并预处理图像
        img = cv2.imread(img_path)
        ori_h, ori_w = img.shape[:2]
        img_resized = letterbox(img, auto=False, scaleFill=True)[0]
        img_resized = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
        img_resized = np.float32(img_resized) / 255.0
        tensor = torch.from_numpy(
            np.transpose(img_resized, axes=[2, 0, 1])
        ).unsqueeze(0).to(self.device)

        # 2. 模型前向推理
        self.model.zero_grad()
        raw_pred = self.model(tensor)  # 可能是 list/tuple
        if isinstance(raw_pred, (list, tuple)):
            pred = raw_pred[0]
        else:
            pred = raw_pred
        pred = pred.squeeze(0)  # [300, 4+num_classes]

        # 3. 获取类别分数和类别 ID
        scores, cls_ids = pred[:, 4:].max(dim=1)  # 在类别维度上取最大
        keep = scores > self.conf_threshold

        # 4. 过滤低置信度目标
        pred, cls_ids, scores = pred[keep], cls_ids[keep], scores[keep]

        if pred.shape[0] == 0:
            print("⚠️ 没有检测到目标")
            return

        # 5. 选第一个目标作为 GradCAM target
        target = RTDETRTarget(pred)

        # 6. 生成 CAM
        grayscale_cam = self.method(input_tensor=tensor, targets=[target])[0, :]
        cam_image = show_cam_on_image(img_resized, grayscale_cam, use_rgb=True)

        # 7. 绘制检测框
        if self.show_box:
            for det, cls_id, score in zip(pred, cls_ids, scores):
                box = det[:4].detach().cpu().numpy()
                xmin, ymin, xmax, ymax = map(int, box)

                # ✅ 确保 cls_id 是 int
                cls_id = int(cls_id.item() if torch.is_tensor(cls_id) else cls_id)

                color = (
                    int(self.colors[cls_id][0]),
                    int(self.colors[cls_id][1]),
                    int(self.colors[cls_id][2])
                )

                cv2.rectangle(cam_image, (xmin, ymin), (xmax, ymax), color, 2)
                cv2.putText(cam_image, f"{self.model_names[cls_id]} {score:.2f}",
                            (xmin, ymin - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        # 8. 保存结果图
        cam_image = cv2.resize(cam_image, (ori_w, ori_h))
        Image.fromarray(cam_image).save(save_path)
        print(f"✅ 结果已保存到: {save_path}")

    def run(self, img_path, save_path):
        os.makedirs(save_path, exist_ok=True)
        self.process(img_path, os.path.join(save_path, "result.png"))


# ========== 运行入口 ==========
params = {
    'weight': r"E:\RTDETR-prune\runs\train\DDTI-ours2\weights\best.pt",
    'device': 'cuda:0',
    'method': 'GradCAM',
    'layer_idx': [126,214,324],   # 你可以换不同层
    'conf_threshold': 0.2,
    'show_box': True
}

if __name__ == '__main__':
    model = rtdetr_heatmap(**params)
    model.run(
        r"E:\RTDETR-prune\DDTI11\images\test\0031.jpg",
        r"E:\RTDETR-prune\runs\detect\DDTI-热力图"
    )
