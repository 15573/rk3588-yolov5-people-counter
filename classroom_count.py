#!/usr/bin/env python3
# 智慧教室 - 边缘端实时课堂人数统计
# RK3588 NPU (3-core) + YOLOv5s, USB camera. Headless: writes annotated video + snapshots.
import cv2
import numpy as np
import time
import sys
import os
from rknnlite.api import RKNNLite

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, 'yolov5s-640-640.rknn')
LABEL_FILE = os.path.join(HERE, 'coco_80_labels_list.txt')
OUT_DIR = '/dev/shm/cdemo/out'  # 输出写内存，避免持续写卡
IMGSZ = 640
OBJ_THRESH = 0.5
NMS_THRESH = 0.45
ANCHORS = [[[10, 13], [16, 30], [33, 23]],
           [[30, 61], [62, 45], [59, 119]],
           [[116, 90], [156, 198], [373, 326]]]
STRIDES = [8, 16, 32]
PERSON_ID = 0


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def load_labels(path):
    with open(path) as f:
        return [ln.strip() for ln in f if ln.strip()]


def letterbox(img, new=IMGSZ, color=(114, 114, 114)):
    h, w = img.shape[:2]
    r = min(new / h, new / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    dh, dw = new - nh, new - nw
    top, bottom = dh // 2, dh - dh // 2
    left, right = dw // 2, dw - dw // 2
    out = cv2.copyMakeBorder(resized, top, bottom, left, right,
                             cv2.BORDER_CONSTANT, value=color)
    return out, r, left, top


def decode(output, anchors, stride):
    na = 3
    no = output.shape[0] // na
    H, W = output.shape[1], output.shape[2]
    out = output.reshape(na, no, H, W).transpose(0, 2, 3, 1)
    # 该 rknn 模型导出时已内置 sigmoid，输出即概率，不可再次 sigmoid
    col = np.arange(W).reshape(1, 1, W, 1).astype(np.float32)
    rowg = np.arange(H).reshape(1, H, 1, 1).astype(np.float32)
    gx = np.broadcast_to(col, (na, H, W, 1))
    gy = np.broadcast_to(rowg, (na, H, W, 1))
    anc = np.array(anchors, dtype=np.float32).reshape(na, 1, 1, 2)
    bx = (out[..., 0:1] * 2 - 0.5 + gx) * stride
    by = (out[..., 1:2] * 2 - 0.5 + gy) * stride
    bw = (out[..., 2:3] * 2) ** 2 * anc[..., 0:1]
    bh = (out[..., 3:4] * 2) ** 2 * anc[..., 1:2]
    obj = out[..., 4:5]
    cls = out[..., 5:]
    x1 = bx - bw / 2
    y1 = by - bh / 2
    x2 = bx + bw / 2
    y2 = by + bh / 2
    boxes = np.concatenate([x1, y1, x2, y2], axis=-1).reshape(-1, 4)
    return boxes, obj.reshape(-1), cls.reshape(-1, cls.shape[-1])


def nms(boxes, scores, thresh):
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        order = order[np.where(iou <= thresh)[0] + 1]
    return keep


def post_process(outputs):
    bs, ss, cs = [], [], []
    for i, out in enumerate(outputs):
        boxes, obj, cls = decode(out[0], ANCHORS[i], STRIDES[i])
        cid = cls.argmax(axis=-1)
        score = obj * cls.max(axis=-1)
        m = score >= OBJ_THRESH
        bs.append(boxes[m])
        ss.append(score[m])
        cs.append(cid[m])
    boxes = np.concatenate(bs)
    scores = np.concatenate(ss)
    classes = np.concatenate(cs)
    if len(boxes) == 0:
        return boxes, scores, classes
    keep = []
    for c in np.unique(classes):
        idx = np.where(classes == c)[0]
        k = nms(boxes[idx], scores[idx], NMS_THRESH)
        keep.extend(idx[k].tolist())
    return boxes[keep], scores[keep], classes[keep]


def main():
    cam = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    max_frames = int(sys.argv[2]) if len(sys.argv) > 2 else 150
    os.makedirs(OUT_DIR, exist_ok=True)
    labels = load_labels(LABEL_FILE)

    rknn = RKNNLite()
    rknn.load_rknn(MODEL)
    rknn.init_runtime(core_mask=RKNNLite.NPU_CORE_0_1_2)

    cap = cv2.VideoCapture(cam)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    ok, frame = cap.read()
    if not ok:
        print('CAMERA_FAIL')
        return
    fh, fw = frame.shape[:2]
    writer = cv2.VideoWriter(OUT_DIR + '/demo.avi',
                             cv2.VideoWriter_fourcc(*'MJPG'), 15, (fw, fh))

    infer_times = []
    n = 0
    t_all = time.time()
    while n < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        lb, r, left, top = letterbox(frame)
        rgb = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB)
        t0 = time.time()
        outs = rknn.inference(inputs=[rgb[None]])
        infer_times.append(time.time() - t0)
        boxes, scores, classes = post_process(outs)

        persons = 0
        for b, s, c in zip(boxes, scores, classes):
            x1 = int((b[0] - left) / r)
            y1 = int((b[1] - top) / r)
            x2 = int((b[2] - left) / r)
            y2 = int((b[3] - top) / r)
            is_person = (int(c) == PERSON_ID)
            if is_person:
                persons += 1
            color = (0, 255, 0) if is_person else (160, 160, 160)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2 if is_person else 1)
            cv2.putText(frame, '%s %.2f' % (labels[int(c)], s), (x1, max(0, y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        fps = 1.0 / (sum(infer_times[-30:]) / len(infer_times[-30:]))
        cv2.putText(frame, 'Persons: %d' % persons, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
        cv2.putText(frame, 'NPU %.1f FPS' % fps, (10, 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        writer.write(frame)
        if n % 30 == 0:
            cv2.imwrite(OUT_DIR + '/snap_%03d.jpg' % n, frame)
            print('frame %d persons=%d npu_fps=%.1f' % (n, persons, fps))
        n += 1

    writer.release()
    cap.release()
    rknn.release()
    avg = sum(infer_times) / len(infer_times)
    print('=== DONE frames=%d avg_infer=%.2fms NPU_FPS=%.1f wall_fps=%.1f ==='
          % (n, avg * 1000, 1.0 / avg, n / (time.time() - t_all)))


if __name__ == '__main__':
    main()
