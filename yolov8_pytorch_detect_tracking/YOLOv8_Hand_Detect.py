#!/usr/bin/env python

# Copyright (c) 2024，WuChao D-Robotics.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# 注意: 此程序现在使用PyTorch框架
# Attention: This program now uses PyTorch framework.

import cv2
import numpy as np
from time import time
import argparse
import logging 
import os
from pathlib import Path

# PyTorch导入
import torch
import torch.nn.functional as F

# 尝试导入ultralytics YOLO (YOLOv8官方库)
try:
    from ultralytics import YOLO
except ImportError:
    print("警告: ultralytics未安装，请安装: pip install ultralytics")
    YOLO = None

# 日志模块配置
logging.basicConfig(
    level = logging.DEBUG,
    format = '[%(name)s] [%(asctime)s.%(msecs)03d] [%(levelname)s] %(message)s',
    datefmt='%H:%M:%S')
logger = logging.getLogger("PyTorch_YOLO")

def main():
    parser = argparse.ArgumentParser(description='YOLOv8 Hand Detection with PyTorch')
    parser.add_argument('--model-path', type=str, default='yolov8n_hand.pt', 
                        help="""Path to PyTorch .pt YOLO model.""") 
    parser.add_argument('--test-img', type=str, default='test.jpg', 
                       help='Path to Load Test Image.')
    parser.add_argument('--video-path', type=str, default='', 
                       help='Path to input video file for detection.')
    parser.add_argument('--camera-id', type=int, default=-1, 
                       help='Camera ID for real-time detection (default: -1 for no camera)')
    parser.add_argument('--img-save-path', type=str, default='py_result.jpg', 
                       help='Path to save output image.')
    parser.add_argument('--video-save-path', type=str, default='output_video.mp4', 
                       help='Path to save output video.')
    parser.add_argument('--classes-num', type=int, default=3, help='Classes Num to Detect.')
    parser.add_argument('--nms-thres', type=float, default=0.7, help='IoU threshold.')
    parser.add_argument('--score-thres', type=float, default=0.25, help='confidence threshold.')
    parser.add_argument('--device', type=str, default='cuda', 
                       help='Device to use: cuda, cpu, or mps (for Mac)')
    parser.add_argument('--show-display', action='store_true', 
                       help='Show real-time display (only for video/camera mode)')
    opt = parser.parse_args()
    logger.info(opt)

    # 实例化模型
    model = YOLOv8_Detect(opt.model_path, opt.score_thres, opt.nms_thres, opt.classes_num, opt.device)
    
    # 检测模式判断
    if opt.video_path:
        # 视频文件检测模式
        process_video(model, opt.video_path, opt.video_save_path, opt.show_display)
    elif opt.camera_id >= 0:
        # 摄像头实时检测模式
        process_camera(model, opt.camera_id, opt.video_save_path, opt.show_display)
    else:
        # 单张图片检测模式
        process_image(model, opt.test_img, opt.img_save_path)


def process_image(model, image_path, save_path):
    """处理单张图片"""
    logger.info(f"Processing image: {image_path}")
    
    # 读图
    img = cv2.imread(image_path)
    if img is None:
        logger.error(f"Failed to load image: {image_path}")
        return
    
    # 推理
    results = model.detect(img)
    
    # 渲染
    logger.info("\033[1;32m" + "Draw Results: " + "\033[0m")
    for class_id, score, x1, y1, x2, y2 in results:
        print("(%d, %d, %d, %d) -> %s: %.2f" % (x1, y1, x2, y2, coco_names[class_id], score))
        draw_detection(img, (x1, y1, x2, y2), score, class_id)
    
    # 保存结果
    cv2.imwrite(save_path, img)
    logger.info("\033[1;32m" + f"Image saved in path: \"./{save_path}\"" + "\033[0m")


def process_video(model, video_path, save_path, show_display=False):
    """处理视频文件"""
    logger.info(f"Processing video: {video_path}")
    
    # 打开视频文件
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        logger.error(f"Failed to open video: {video_path}")
        return
    
    # 获取视频属性
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    logger.info(f"Video info: {width}x{height}, FPS: {fps}, Total frames: {total_frames}")
    
    # 创建视频写入器
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(save_path, fourcc, fps, (width, height))
    
    frame_count = 0
    start_time = time()
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        frame_count += 1
        
        # 检测当前帧
        results = model.detect(frame)
        
        # 绘制检测结果
        for class_id, score, x1, y1, x2, y2 in results:
            draw_detection(frame, (x1, y1, x2, y2), score, class_id)
        
        # 显示处理进度
        if frame_count % 30 == 0:
            elapsed_time = time() - start_time
            fps_processed = frame_count / elapsed_time
            logger.info(f"Processed {frame_count}/{total_frames} frames, FPS: {fps_processed:.2f}")
        
        # 写入输出视频
        out.write(frame)
        
        # 实时显示
        if show_display:
            cv2.imshow('YOLOv8 Hand Detection', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    
    # 释放资源
    cap.release()
    out.release()
    if show_display:
        cv2.destroyAllWindows()
    
    total_time = time() - start_time
    logger.info(f"Video processing completed: {frame_count} frames in {total_time:.2f}s, Average FPS: {frame_count/total_time:.2f}")
    logger.info(f"Output video saved: {save_path}")


def process_camera(model, camera_id, save_path, show_display=True):
    """处理摄像头实时视频流"""
    logger.info(f"Starting camera detection: Camera ID {camera_id}")
    
    # 打开摄像头
    cap = cv2.VideoCapture(camera_id)
    if not cap.isOpened():
        logger.error(f"Failed to open camera: {camera_id}")
        return
    
    # 获取摄像头属性
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    logger.info(f"Camera info: {width}x{height}, FPS: {fps}")
    
    # 创建视频写入器（如果指定了保存路径）
    out = None
    if save_path:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(save_path, fourcc, fps, (width, height))
    
    frame_count = 0
    start_time = time()
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                logger.error("Failed to capture frame from camera")
                break
                
            frame_count += 1
            
            # 检测当前帧
            results = model.detect(frame)
            
            # 绘制检测结果
            for class_id, score, x1, y1, x2, y2 in results:
                draw_detection(frame, (x1, y1, x2, y2), score, class_id)
            
            # 显示FPS
            elapsed_time = time() - start_time
            current_fps = frame_count / elapsed_time
            cv2.putText(frame, f"FPS: {current_fps:.1f}", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            # 写入输出视频
            if out:
                out.write(frame)
            
            # 实时显示
            if show_display:
                cv2.imshow('YOLOv8 Hand Detection - Camera', frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
    
    except KeyboardInterrupt:
        logger.info("Camera detection interrupted by user")
    
    # 释放资源
    cap.release()
    if out:
        out.release()
    cv2.destroyAllWindows()
    
    total_time = time() - start_time
    logger.info(f"Camera detection completed: {frame_count} frames in {total_time:.2f}s, Average FPS: {frame_count/total_time:.2f}")
    if save_path:
        logger.info(f"Output video saved: {save_path}")


class YOLOv8_Detect:
    """YOLOv8检测模型（PyTorch版本）"""
    
    def __init__(self, model_path: str, conf_thres: float, nms_thres: float, classes_num: int, device: str = 'cuda'):
        self.conf_thres = conf_thres
        self.nms_thres = nms_thres
        self.classes_num = classes_num
        
        # 设置设备
        if device == 'cuda' and torch.cuda.is_available():
            self.device = torch.device('cuda')
        elif device == 'mps' and torch.backends.mps.is_available():
            self.device = torch.device('mps')
        else:
            self.device = torch.device('cpu')
        
        logger.info(f"Using device: {self.device}")
        
        # 加载模型
        try:
            if YOLO is not None:
                # 使用ultralytics YOLO
                self.model = YOLO(model_path)
                logger.info(f"YOLOv8模型加载成功: {model_path}")
                
                # 获取模型输入尺寸
                self.model_input_size = 640  # YOLOv8默认输入尺寸
                logger.info(f"Model input size: {self.model_input_size}")
            else:
                # 备选方案：使用自定义加载方式
                self.model = torch.load(model_path, map_location=self.device)
                if isinstance(self.model, dict):
                    # 如果是权重字典，需要构建模型结构
                    self.model = self._build_model_from_weights(self.model)
                self.model.to(self.device)
                self.model.eval()
                self.model_input_size = 640  # 假设输入尺寸为640
                logger.info(f"自定义模型加载成功: {model_path}")
                
        except Exception as e:
            logger.error(f"❌ Failed to load model: {e}")
            raise e
        
        # 图像预处理参数
        self.mean = np.array([0.485, 0.456, 0.406])
        self.std = np.array([0.229, 0.224, 0.225])

    def _build_model_from_weights(self, weights):
        """从权重构建模型（备选方案）"""
        # 注意：这是一个示例，实际使用时需要根据您的模型结构调整
        try:
            from ultralytics.nn.tasks import DetectionModel
            model = DetectionModel(cfg='yolov8n.yaml', ch=3, nc=self.classes_num)
            model.load_state_dict(weights)
            return model
        except:
            logger.warning("无法构建模型，请确保安装了ultralytics")
            return None

    def letterbox(self, img, new_shape=640, color=(114, 114, 114), auto=True, stride=32):
        """Letterbox缩放图像"""
        shape = img.shape[:2]
        if isinstance(new_shape, int):
            new_shape = (new_shape, new_shape)

        # 计算缩放比例
        r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
        ratio = r, r
        new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
        
        # 计算填充
        dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]
        if auto:
            dw, dh = np.mod(dw, stride), np.mod(dh, stride)
        
        dw /= 2
        dh /= 2

        # 缩放
        if shape[::-1] != new_unpad:
            img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
        
        # 填充
        top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
        left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
        img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
        
        # 保存参数用于后处理
        self.ratio = ratio
        self.padding = (left, top)
        
        return img

    def preprocess(self, img):
        """预处理图像"""
        # 保存原始图像尺寸
        self.orig_img_h, self.orig_img_w = img.shape[:2]
        
        # Letterbox缩放
        img = self.letterbox(img, self.model_input_size)
        
        # BGR转RGB
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # 归一化
        img = img.astype(np.float32) / 255.0
        img = (img - self.mean) / self.std
        
        # 转换为张量
        img = img.transpose(2, 0, 1)
        img = np.ascontiguousarray(img)
        img = torch.from_numpy(img).unsqueeze(0).to(self.device)
        
        return img

    def detect(self, img):
        """检测图像中的目标"""
        if img is None:
            return []
        
        # 预处理
        input_tensor = self.preprocess(img)
        
        # 推理
        with torch.no_grad():
            if hasattr(self.model, 'predict'):
                # 使用ultralytics YOLO
                results = self.model.predict(
                    img, 
                    conf=self.conf_thres, 
                    iou=self.nms_thres,
                    device=self.device,
                    verbose=False
                )[0]
                
                # 解析结果
                detections = []
                if results.boxes is not None and len(results.boxes) > 0:
                    boxes = results.boxes.xyxy.cpu().numpy()
                    scores = results.boxes.conf.cpu().numpy()
                    classes = results.boxes.cls.cpu().numpy().astype(int)
                    
                    for box, score, cls_id in zip(boxes, scores, classes):
                        x1, y1, x2, y2 = box.astype(int)
                        detections.append((int(cls_id), float(score), x1, y1, x2, y2))
                
                return detections
                
            else:
                # 自定义模型推理
                outputs = self.model(input_tensor)
                # 这里需要根据您的模型输出格式实现后处理
                # 示例：假设输出为 [batch, num_dets, 6] 格式 (x1,y1,x2,y2,conf,cls)
                detections = self.postprocess(outputs)
                return detections

    def postprocess(self, outputs):
        """后处理（自定义模型使用）"""
        # 这是一个示例函数，实际使用时需要根据模型输出调整
        detections = []
        
        # 假设outputs是单个张量 [batch, num_dets, 6]
        if isinstance(outputs, torch.Tensor):
            pred = outputs[0].cpu().numpy()  # 取第一个batch
            
            # 过滤低置信度检测
            mask = pred[:, 4] > self.conf_thres
            pred = pred[mask]
            
            if len(pred) == 0:
                return detections
            
            # NMS
            boxes = pred[:, :4]
            scores = pred[:, 4]
            classes = pred[:, 5].astype(int)
            
            # 转换为xyxy格式并还原到原始图像尺寸
            for box, score, cls_id in zip(boxes, scores, classes):
                # 去除填充
                x1, y1, x2, y2 = box
                
                # 还原坐标
                x1 = (x1 - self.padding[0]) / self.ratio[0]
                y1 = (y1 - self.padding[1]) / self.ratio[1]
                x2 = (x2 - self.padding[0]) / self.ratio[0]
                y2 = (y2 - self.padding[1]) / self.ratio[1]
                
                # 边界检查
                x1 = max(0, min(int(x1), self.orig_img_w))
                y1 = max(0, min(int(y1), self.orig_img_h))
                x2 = max(0, min(int(x2), self.orig_img_w))
                y2 = max(0, min(int(y2), self.orig_img_h))
                
                detections.append((cls_id, float(score), x1, y1, x2, y2))
        
        return detections


coco_names = ["person", "ok", "stop"]  # 您的三个类别

rdk_colors = [
    (56, 56, 255), (151, 157, 255), (31, 112, 255), (29, 178, 255),(49, 210, 207), (10, 249, 72), (23, 204, 146), (134, 219, 61),
    (52, 147, 26), (187, 212, 0), (168, 153, 44), (255, 194, 0),(147, 69, 52), (255, 115, 100), (236, 24, 0), (255, 56, 132),
    (133, 0, 82), (255, 56, 203), (200, 149, 255), (199, 55, 255)]

def draw_detection(img, bbox, score, class_id) -> None:
    """
    Draws a detection bounding box and label on the image.

    Parameters:
        img (np.array): The input image.
        bbox (tuple[int, int, int, int]): A tuple containing the bounding box coordinates (x1, y1, x2, y2).
        score (float): The detection score of the object.
        class_id (int): The class ID of the detected object.
    """
    x1, y1, x2, y2 = bbox
    color = rdk_colors[class_id % 20]
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
    label = f"{coco_names[class_id]}: {score:.2f}"
    (label_width, label_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    label_x, label_y = x1, y1 - 10 if y1 - 10 > label_height else y1 + 10
    cv2.rectangle(
        img, (label_x, label_y - label_height), (label_x + label_width, label_y + label_height), color, cv2.FILLED
    )
    cv2.putText(img, label, (label_x, label_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)

if __name__ == "__main__":
    main()
    
    
# 单张图片检测
# python3 YOLOv8_Hand_Detect.py --model-path yolov8n_hand.pt --test-img ./test.jpg

# 视频文件检测
# python3 YOLOv8_Hand_Detect.py --model-path yolov8n_hand.pt --video-path /path/to/video.mp4 --video-save-path ./output.mp4 --show-display

# 摄像头实时检测
# python3 YOLOv8_Hand_Detect.py --model-path yolov8n_hand.pt --camera-id 0 --video-save-path ./camera_output.mp4 --show-display