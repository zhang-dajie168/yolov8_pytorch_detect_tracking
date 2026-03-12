# botsort_rdk.py
import numpy as np
import cv2
from collections import deque, OrderedDict
from scipy import linalg
from scipy.optimize import linear_sum_assignment
import os
import time
import torch
import torch.nn.functional as F
import torchvision.transforms as transforms

# 导入OSNet模型
try:
    from .OSNet import osnet_x0_25, osnet_x1_0, osnet_x0_5, osnet_x0_75
except ImportError:
    # 如果相对导入失败，尝试绝对导入
    import sys
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    from OSNet import osnet_x0_25, osnet_x1_0, osnet_x0_5, osnet_x0_75

# -------------------- 基础跟踪类 --------------------
class TrackState:
    """跟踪状态枚举"""
    New = 0
    Tracked = 1
    Lost = 2
    Removed = 3

class BaseTrack:
    """基础跟踪类"""
    _count = 0

    def __init__(self):
        self.track_id = 0
        self.is_activated = False
        self.state = TrackState.New
        self.history = OrderedDict()
        self.features = []
        self.curr_feature = None
        self.score = 0
        self.start_frame = 0
        self.frame_id = 0
        self.time_since_update = 0
        self.location = (np.inf, np.inf)

    @property
    def end_frame(self):
        return self.frame_id

    @staticmethod
    def next_id():
        BaseTrack._count += 1
        return BaseTrack._count

    def mark_lost(self):
        self.state = TrackState.Lost

    def mark_removed(self):
        self.state = TrackState.Removed

    @staticmethod
    def reset_id():
        BaseTrack._count = 0

# -------------------- 卡尔曼滤波器 --------------------
class KalmanFilterXYWH:
    """XYWH格式的卡尔曼滤波器"""
    
    def __init__(self):
        ndim, dt = 4, 1.0
        self._motion_mat = np.eye(2 * ndim, 2 * ndim)
        for i in range(ndim):
            self._motion_mat[i, ndim + i] = dt
        self._update_mat = np.eye(ndim, 2 * ndim)
        self._std_weight_position = 1.0 / 20
        self._std_weight_velocity = 1.0 / 160

    def initiate(self, measurement):
        """初始化跟踪"""
        mean_pos = measurement
        mean_vel = np.zeros_like(mean_pos)
        mean = np.r_[mean_pos, mean_vel]

        std = [
            2 * self._std_weight_position * measurement[2],
            2 * self._std_weight_position * measurement[3],
            2 * self._std_weight_position * measurement[2],
            2 * self._std_weight_velocity * measurement[3],
            10 * self._std_weight_velocity * measurement[2],
            10 * self._std_weight_velocity * measurement[3],
            10 * self._std_weight_velocity * measurement[2],
            10 * self._std_weight_velocity * measurement[3],
        ]
        covariance = np.diag(np.square(std))
        return mean, covariance

    def predict(self, mean, covariance):
        """预测步骤"""
        if self.mean is None:
            return
            
        mean_state = self.mean.copy()
        if self.state != TrackState.Tracked:
            mean_state[4] = 0  # vx
            mean_state[5] = 0  # vy
            mean_state[6] = 0  # vw
            mean_state[7] = 0  # vh

        self.mean, self.covariance = self.kalman_filter.predict(mean_state, self.covariance)

    def update(self, mean, covariance, measurement):
        """更新步骤"""
        projected_mean, projected_cov = self.project(mean, covariance)
        chol_factor, lower = linalg.cho_factor(projected_cov, lower=True, check_finite=False)
        kalman_gain = linalg.cho_solve(
            (chol_factor, lower), np.dot(covariance, self._update_mat.T).T, check_finite=False
        ).T
        innovation = measurement - projected_mean

        new_mean = mean + np.dot(innovation, kalman_gain.T)
        new_covariance = covariance - np.linalg.multi_dot((kalman_gain, projected_cov, kalman_gain.T))
        return new_mean, new_covariance

    def project(self, mean, covariance):
        """投影到测量空间"""
        std = [
            self._std_weight_position * mean[2],
            self._std_weight_position * mean[3],
            self._std_weight_position * mean[2],
            self._std_weight_position * mean[3],
        ]
        innovation_cov = np.diag(np.square(std))

        mean = np.dot(self._update_mat, mean)
        covariance = np.linalg.multi_dot((self._update_mat, covariance, self._update_mat.T))
        return mean, covariance + innovation_cov

    def multi_predict(self, mean, covariance):
        """批量预测"""
        if len(mean) == 0:
            return mean, covariance
            
        std_pos = [
            self._std_weight_position * mean[:, 2],
            self._std_weight_position * mean[:, 3],
            self._std_weight_position * mean[:, 2],
            self._std_weight_position * mean[:, 3],
        ]
        std_vel = [
            self._std_weight_velocity * mean[:, 2],
            self._std_weight_velocity * mean[:, 3],
            self._std_weight_velocity * mean[:, 2],
            self._std_weight_velocity * mean[:, 3],
        ]
        sqr = np.square(np.r_[std_pos, std_vel]).T

        motion_cov = [np.diag(sqr[i]) for i in range(len(mean))]
        motion_cov = np.asarray(motion_cov)

        mean = np.dot(mean, self._motion_mat.T)
        left = np.dot(self._motion_mat, covariance).transpose((1, 0, 2))
        covariance = np.dot(left, self._motion_mat.T) + motion_cov
        return mean, covariance

# -------------------- OSNet ReID模型 (PyTorch版本) --------------------
class OSNetReID:
    """OSNet ReID模型（PyTorch版）"""
    
    def __init__(self, model_path, model_name='osnet_x0_25', input_size=(256, 128), device=None):
        """
        初始化OSNet ReID模型
        
        Args:
            model_path: .pth模型文件路径
            model_name: 模型名称，可选 'osnet_x0_25', 'osnet_x0_5', 'osnet_x0_75', 'osnet_x1_0'
            input_size: 输入图像尺寸 (height, width)，OSNet通常使用(256, 128)
            device: 运行设备
        """
        self.input_size = input_size
        self.height, self.width = input_size
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"模型文件不存在: {model_path}")
        
        # 设置设备
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        print(f"使用设备: {self.device}")
        
        # 加载OSNet模型
        try:
            # 根据模型名称选择对应的OSNet变体
            if model_name == 'osnet_x0_25':
                # 创建模型时使用num_classes=1000作为占位符，稍后会加载实际权重
                self.model = osnet_x0_25(num_classes=1000, pretrained=False)
                self.feature_dim = 512  # OSNet x0.25 输出特征维度
            elif model_name == 'osnet_x0_5':
                self.model = osnet_x0_5(num_classes=1000, pretrained=False)
                self.feature_dim = 512
            elif model_name == 'osnet_x0_75':
                self.model = osnet_x0_75(num_classes=1000, pretrained=False)
                self.feature_dim = 512
            elif model_name == 'osnet_x1_0':
                self.model = osnet_x1_0(num_classes=1000, pretrained=False)
                self.feature_dim = 512
            else:
                raise ValueError(f"不支持的模型名称: {model_name}，可选: osnet_x0_25, osnet_x0_5, osnet_x0_75, osnet_x1_0")
            
            # 加载权重
            checkpoint = torch.load(model_path, map_location=self.device)
            
            # 处理不同的checkpoint格式
            if isinstance(checkpoint, dict):
                if 'state_dict' in checkpoint:
                    state_dict = checkpoint['state_dict']
                else:
                    state_dict = checkpoint
            else:
                state_dict = checkpoint
            
            # 移除可能的前缀（如 'module.'）
            new_state_dict = {}
            for k, v in state_dict.items():
                if k.startswith('module.'):
                    k = k[7:]
                
                # 重要：跳过分类层（classifier）的权重，因为我们只需要特征提取部分
                # 这样可以避免num_classes不匹配的问题
                if k.startswith('classifier'):
                    continue
                    
                new_state_dict[k] = v
            
            # 加载权重，严格模式设置为False，允许部分不匹配
            missing_keys, unexpected_keys = self.model.load_state_dict(new_state_dict, strict=False)
            print(f"模型加载完成，缺失的键: {len(missing_keys)}，意外的键: {len(unexpected_keys)}")
            print(f"注意：跳过了分类层权重，只加载特征提取部分")
            
            self.model.to(self.device)
            self.model.eval()
            
            # 图像预处理 - OSNet特定的预处理
            self.transform = transforms.Compose([
                transforms.ToPILImage(),
                transforms.Resize(self.input_size, interpolation=transforms.InterpolationMode.BILINEAR),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
            
            print(f"OSNet模型加载成功: {model_path} (设备: {self.device})")
            print(f"模型输入尺寸: {self.input_size}, 特征维度: {self.feature_dim}")
            
        except Exception as e:
            raise RuntimeError(f"模型加载失败: {e}")

    def extract_feature(self, image):
        """提取特征"""
        try:
            # 检查图像有效性
            if image is None or image.size == 0:
                return np.zeros(self.feature_dim, dtype=np.float32)
            
            # 预处理图像
            input_tensor = self.transform(image).unsqueeze(0).to(self.device)
            
            # 推理
            with torch.no_grad():
                # 获取特征（不经过分类层）
                features = self.model(input_tensor)
                
                # 如果是tuple，取第一个（有些模型返回多个输出）
                if isinstance(features, tuple):
                    features = features[0]
                
                features = features.cpu().numpy().flatten()
            
            # 归一化
            norm = np.linalg.norm(features)
            if norm > 0:
                features = features / norm
                
            return features
            
        except Exception as e:
            print(f"特征提取失败: {e}")
            return np.zeros(self.feature_dim, dtype=np.float32)

    def extract_features_batch(self, bboxes, orig_img):
        """批量提取特征"""
        if len(bboxes) == 0:
            return []
            
        crops = []
        valid_indices = []
        img_h, img_w = orig_img.shape[:2]
        
        for i, box in enumerate(bboxes):
            x1, y1, w, h = box
            x2, y2 = x1 + w, y1 + h
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(img_w, x2), min(img_h, y2)
            
            if x2 > x1 and y2 > y1:
                crop = orig_img[y1:y2, x1:x2]
                if crop.size > 0:
                    crops.append(crop)
                    valid_indices.append(i)
        
        if not crops:
            return [np.zeros(self.feature_dim, dtype=np.float32) for _ in range(len(bboxes))]
        
        # 批量处理以提高效率
        features = []
        for crop in crops:
            feat = self.extract_feature(crop)
            features.append(feat)
        
        # 按照原始顺序组织特征
        result_features = [np.zeros(self.feature_dim, dtype=np.float32) for _ in range(len(bboxes))]
        for idx, feat in zip(valid_indices, features):
            result_features[idx] = feat
        
        return result_features

# -------------------- 跟踪轨迹类 --------------------
class BOTrack(BaseTrack):
    """BoT-SORT轨迹类（支持关键点）"""
    
    shared_kalman = KalmanFilterXYWH()

    def __init__(self, xywh, score, cls, feat=None,feat_history=50):
        super().__init__()
        self._tlwh = np.asarray(xywh[:4], dtype=np.float32)
        self.kalman_filter = KalmanFilterXYWH()
        self.mean, self.covariance = None, None
        self.is_activated = False
        self.score = score
        self.tracklet_len = 0
        self.cls = cls
        self.idx = xywh[4] if len(xywh) > 4 else -1

        self.smooth_feat = None
        self.curr_feat = None
        if feat is not None:
            self.update_features(feat)
        self.features = deque([], maxlen=feat_history)
        self.alpha = 0.9

    def update_features(self, feat):
        """更新特征"""
        feat /= np.linalg.norm(feat)
        self.curr_feat = feat
        if self.smooth_feat is None:
            self.smooth_feat = feat
        else:
            self.smooth_feat = self.alpha * self.smooth_feat + (1 - self.alpha) * feat
        self.features.append(feat)
        self.smooth_feat /= np.linalg.norm(self.smooth_feat)

    def predict(self):
        """预测"""
        if self.mean is None:
            return
            
        mean_state = self.mean.copy()
        if self.state != TrackState.Tracked:
            mean_state[4] = 0  # vx
            mean_state[5] = 0  # vy
            mean_state[6] = 0  # vw
            mean_state[7] = 0  # vh

        self.mean, self.covariance = self.kalman_filter.predict(mean_state, self.covariance)

    def activate(self, kalman_filter, frame_id):
        """激活轨迹"""
        self.kalman_filter = kalman_filter
        self.track_id = self.next_id()
        self.mean, self.covariance = self.kalman_filter.initiate(self.tlwh_to_xywh(self._tlwh))

        self.tracklet_len = 0
        self.state = TrackState.Tracked
        self.is_activated = True
        self.frame_id = frame_id
        self.start_frame = frame_id

    def update(self, new_track, frame_id):
        """更新轨迹"""
        if new_track.curr_feat is not None:
            self.update_features(new_track.curr_feat)
            
        self.frame_id = frame_id
        self.tracklet_len += 1

        new_tlwh = new_track.tlwh
        self.mean, self.covariance = self.kalman_filter.update(
            self.mean, self.covariance, self.tlwh_to_xywh(new_tlwh)
        )
        self.state = TrackState.Tracked
        self.is_activated = True
        self.score = new_track.score
        self.cls = new_track.cls

    def re_activate(self, new_track, frame_id, new_id=False):
        """重新激活轨迹"""
        if new_track.curr_feat is not None:
            self.update_features(new_track.curr_feat)
            
        self.mean, self.covariance = self.kalman_filter.update(
            self.mean, self.covariance, self.tlwh_to_xywh(new_track.tlwh)
        )
        self.tracklet_len = 0
        self.state = TrackState.Tracked
        self.is_activated = True
        self.frame_id = frame_id
        if new_id:
            self.track_id = self.next_id()
        self.score = new_track.score
        self.cls = new_track.cls

    @property
    def tlwh(self):
        """获取tlwh格式的边界框"""
        if self.mean is None:
            return self._tlwh.copy()
        ret = self.mean[:4].copy()
        ret[:2] -= ret[2:] / 2  # xywh -> tlwh
        return ret

    @property
    def xyxy(self):
        """获取xyxy格式的边界框"""
        ret = self.tlwh.copy()
        ret[2:] += ret[:2]
        return ret

    @staticmethod
    def tlwh_to_xywh(tlwh):
        """tlwh转xywh"""
        ret = np.asarray(tlwh).copy()
        ret[:2] += ret[2:] / 2
        return ret

    @staticmethod
    def multi_predict(stracks):
        """批量预测"""
        if len(stracks) <= 0:
            return
            
        multi_mean = np.asarray([st.mean.copy() for st in stracks])
        multi_covariance = np.asarray([st.covariance for st in stracks])
        
        for i, st in enumerate(stracks):
            if st.state != TrackState.Tracked:
                multi_mean[i][4] = 0  # vx
                multi_mean[i][5] = 0  # vy
                multi_mean[i][6] = 0  # vw
                multi_mean[i][7] = 0  # vh

        multi_mean, multi_covariance = BOTrack.shared_kalman.multi_predict(multi_mean, multi_covariance)
        
        for i, (mean, cov) in enumerate(zip(multi_mean, multi_covariance)):
            stracks[i].mean = mean
            stracks[i].covariance = cov

# -------------------- 匹配工具 --------------------
def linear_assignment(cost_matrix, thresh):
    """线性分配"""
    if cost_matrix.size == 0:
        return np.empty((0, 2), dtype=int), list(range(cost_matrix.shape[0])), list(range(cost_matrix.shape[1]))

    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    matches = [[row_ind[i], col_ind[i]] for i in range(len(row_ind)) if cost_matrix[row_ind[i], col_ind[i]] <= thresh]
    
    unmatched_a = list(set(range(cost_matrix.shape[0])) - set([m[0] for m in matches]))
    unmatched_b = list(set(range(cost_matrix.shape[1])) - set([m[1] for m in matches]))
    
    return matches, unmatched_a, unmatched_b

def iou_distance(atracks, btracks):
    """IoU距离计算"""
    if len(atracks) == 0 or len(btracks) == 0:
        return np.zeros((len(atracks), len(btracks)), dtype=np.float32)

    atlbrs = [track.tlwh for track in atracks]
    btlbrs = [track.tlwh for track in btracks]
    
    # 简化的IoU计算
    ious = np.zeros((len(atlbrs), len(btlbrs)), dtype=np.float32)
    
    for i, a in enumerate(atlbrs):
        for j, b in enumerate(btlbrs):
            # 计算交集
            inter_x1 = max(a[0], b[0])
            inter_y1 = max(a[1], b[1])
            inter_x2 = min(a[0] + a[2], b[0] + b[2])
            inter_y2 = min(a[1] + a[3], b[1] + b[3])
            
            inter_area = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)
            
            # 计算并集
            a_area = a[2] * a[3]
            b_area = b[2] * b[3]
            union_area = a_area + b_area - inter_area
            
            if union_area > 0:
                ious[i, j] = inter_area / union_area
    
    return 1 - ious  # 返回成本矩阵

def embedding_distance(tracks, detections, metric='cosine'):
    """特征距离计算"""
    if len(tracks) == 0 or len(detections) == 0:
        return np.zeros((len(tracks), len(detections)), dtype=np.float32)

    track_features = np.array([track.smooth_feat for track in tracks if track.smooth_feat is not None])
    det_features = np.array([det.curr_feat for det in detections if det.curr_feat is not None])
    
    if len(track_features) == 0 or len(det_features) == 0:
        return np.ones((len(tracks), len(detections)), dtype=np.float32)
    
    # 余弦距离
    if metric == 'cosine':
        similarity = np.dot(track_features, det_features.T)
        return 1 - similarity  # 转换为距离
    else:
        # 欧氏距离
        dists = np.zeros((len(track_features), len(det_features)))
        for i, t_feat in enumerate(track_features):
            for j, d_feat in enumerate(det_features):
                dists[i, j] = np.linalg.norm(t_feat - d_feat)
        return dists

def fuse_score(cost_matrix, detections):
    """融合分数"""
    if cost_matrix.size == 0:
        return cost_matrix
        
    iou_sim = 1 - cost_matrix
    det_scores = np.array([det.score for det in detections])
    det_scores = np.expand_dims(det_scores, axis=0).repeat(cost_matrix.shape[0], axis=0)
    fuse_sim = iou_sim * det_scores
    return 1 - fuse_sim

# -------------------- 主跟踪器 --------------------
class BOTSORT:
    """BoT-SORT跟踪器（PyTorch版，支持关键点）"""
    
    def __init__(self, args=None, frame_rate=30):
        # 默认参数
        self.args = {
            'track_high_thresh': 0.25,
            'track_low_thresh': 0.1,
            'new_track_thresh': 0.25,
            'track_buffer': 30,
            'match_thresh': 0.8,
            'fuse_score': True,
            'gmc_method': 'sparseOptFlow',
            'proximity_thresh': 0.5,
            'appearance_thresh': 0.8,
            'with_reid': False,
            'reid_model_path': '/home/peng/Ebike_Human_Follower/src/yolov8_pytorch_detect_tracking/models/osnet_x0_25.pth',
            'reid_model_name': 'osnet_x0_25'  # 添加模型名称参数
        }
        
        # 更新用户参数
        if args is not None:
            if isinstance(args, dict):
                self.args.update(args)
            else:
                # 假设args是有属性的对象
                for key in self.args.keys():
                    if hasattr(args, key):
                        self.args[key] = getattr(args, key)
        
        self.frame_id = 0
        self.max_time_lost = int(frame_rate / 30.0 * self.args['track_buffer'])
        self.kalman_filter = KalmanFilterXYWH()
        
        # 初始化ReID模型
        self.encoder = None
        if self.args['with_reid']:
            try:
                # OSNet输入尺寸通常为 (256, 128)
                self.encoder = OSNetReID(
                    model_path=self.args['reid_model_path'],
                    model_name=self.args.get('reid_model_name', 'osnet_x0_25'),
                    input_size=(256, 128)
                )
                print("ReID模型初始化成功")
            except Exception as e:
                print(f"ReID模型初始化失败: {e}")
                self.args['with_reid'] = False
        
        self.reset()

    def reset(self):
        """重置跟踪器"""
        self.tracked_stracks = []
        self.lost_stracks = []
        self.removed_stracks = []
        self.frame_id = 0
        BaseTrack.reset_id()

    def init_track(self, detections, img=None):
        """初始化跟踪（支持关键点）"""
        if len(detections) == 0:
            return []
        
        bboxes = []
        scores = []
        classes = []
        
        # 解析检测结果
        for det in detections:
            if len(det) >= 5:  # xywh + score
                bboxes.append(det[:4])
                scores.append(det[4])
                classes.append(det[5] if len(det) > 5 else 0)
        
        if len(bboxes) == 0:
            return []
        
        # 提取ReID特征
        features = []
        if self.args['with_reid'] and self.encoder is not None and img is not None:
            features = self.encoder.extract_features_batch(bboxes, img)
        
        # 创建跟踪对象
        tracks = []
        for i, (bbox, score, cls) in enumerate(zip(bboxes, scores, classes)):
            feat = features[i] if i < len(features) else None
            tracks.append(BOTrack(bbox, score, cls, feat))
        
        return tracks

    def get_dists(self, tracks, detections):
        """获取距离矩阵"""
        dists = iou_distance(tracks, detections)
        dists_mask = dists > (1 - self.args['proximity_thresh'])

        if self.args['fuse_score']:
            dists = fuse_score(dists, detections)

        if self.args['with_reid'] and self.encoder is not None:
            emb_dists = embedding_distance(tracks, detections)
            emb_dists[emb_dists > (1 - self.args['appearance_thresh'])] = 1.0
            emb_dists[dists_mask] = 1.0
            dists = np.minimum(dists, emb_dists)
            
        return dists

    def update(self, detections, img=None):
        """更新跟踪（支持关键点）"""
        self.frame_id += 1
        activated_stracks = []
        refind_stracks = []
        lost_stracks = []
        removed_stracks = []
        
        # 初始化检测
        detections = self.init_track(detections, img)
        
        # 分离高置信度和低置信度检测
        scores = [det.score for det in detections]
        remain_inds = [i for i, s in enumerate(scores) if s >= self.args['track_high_thresh']]
        inds_low = [i for i, s in enumerate(scores) if s > self.args['track_low_thresh']]
        inds_high = [i for i, s in enumerate(scores) if s < self.args['track_high_thresh']]
        
        inds_second = [i for i in inds_low if i in inds_high]
        detections_second = [detections[i] for i in inds_second]
        detections = [detections[i] for i in remain_inds]

        # 第一步关联：高置信度检测
        strack_pool = self.joint_stracks(self.tracked_stracks, self.lost_stracks)
        BOTrack.multi_predict(strack_pool)
        
        dists = self.get_dists(strack_pool, detections)
        matches, u_track, u_detection = linear_assignment(dists, self.args['match_thresh'])

        for itracked, idet in matches:
            track = strack_pool[itracked]
            det = detections[idet]
            if track.state == TrackState.Tracked:
                track.update(det, self.frame_id)
                activated_stracks.append(track)
            else:
                track.re_activate(det, self.frame_id, new_id=False)
                refind_stracks.append(track)

        # 第二步关联：低置信度检测
        r_tracked_stracks = [strack_pool[i] for i in u_track if strack_pool[i].state == TrackState.Tracked]
        dists = iou_distance(r_tracked_stracks, detections_second)
        matches, u_track, u_detection_second = linear_assignment(dists, 0.5)

        for itracked, idet in matches:
            track = r_tracked_stracks[itracked]
            det = detections_second[idet]
            if track.state == TrackState.Tracked:
                track.update(det, self.frame_id)
                activated_stracks.append(track)
            else:
                track.re_activate(det, self.frame_id, new_id=False)
                refind_stracks.append(track)

        # 处理未匹配的轨迹
        for it in u_track:
            track = r_tracked_stracks[it]
            if track.state != TrackState.Lost:
                track.mark_lost()
                lost_stracks.append(track)

        # 初始化新轨迹
        for inew in u_detection:
            track = detections[inew]
            if track.score < self.args['new_track_thresh']:
                continue
            track.activate(self.kalman_filter, self.frame_id)
            activated_stracks.append(track)

        # 更新状态
        for track in self.lost_stracks:
            if self.frame_id - track.end_frame > self.max_time_lost:
                track.mark_removed()
                removed_stracks.append(track)

        self.tracked_stracks = [t for t in self.tracked_stracks if t.state == TrackState.Tracked]
        self.tracked_stracks = self.joint_stracks(self.tracked_stracks, activated_stracks)
        self.tracked_stracks = self.joint_stracks(self.tracked_stracks, refind_stracks)
        self.lost_stracks = self.sub_stracks(self.lost_stracks, self.tracked_stracks)
        self.lost_stracks.extend(lost_stracks)
        self.lost_stracks = self.sub_stracks(self.lost_stracks, self.removed_stracks)
        self.removed_stracks.extend(removed_stracks)

        # 返回跟踪结果
        output_stracks = [track for track in self.tracked_stracks if track.is_activated]
        results = []
        for track in output_stracks:
            x1, y1, w, h = track.tlwh
            results.append([x1, y1, w, h, track.track_id, track.score, track.cls, 
                           None, None])
        
        return results

    @staticmethod
    def joint_stracks(tlista, tlistb):
        """合并轨迹列表"""
        exists = {}
        res = []
        for t in tlista:
            exists[t.track_id] = 1
            res.append(t)
        for t in tlistb:
            tid = t.track_id
            if not exists.get(tid, 0):
                exists[tid] = 1
                res.append(t)
        return res

    @staticmethod
    def sub_stracks(tlista, tlistb):
        """轨迹列表差集"""
        track_ids_b = {t.track_id for t in tlistb}
        return [t for t in tlista if t.track_id not in track_ids_b]