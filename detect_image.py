#!/usr/bin/env python3
# 静态图片人数统计 - 复用 classroom_count 的检测/后处理函数
import cv2
import os
import sys
import time
from rknnlite.api import RKNNLite
from classroom_count import (MODEL, LABEL_FILE, load_labels, letterbox,
                             post_process, PERSON_ID)


def main():
    img_path = sys.argv[1]
    out_path = sys.argv[2] if len(sys.argv) > 2 else '/dev/shm/cdemo/out/image_result.jpg'
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    labels = load_labels(LABEL_FILE)
    rknn = RKNNLite()
    rknn.load_rknn(MODEL)
    rknn.init_runtime(core_mask=RKNNLite.NPU_CORE_0_1_2)

    frame = cv2.imread(img_path)
    lb, r, left, top = letterbox(frame)
    rgb = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB)
    t0 = time.time()
    outs = rknn.inference(inputs=[rgb[None]])
    dt = time.time() - t0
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
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    cv2.putText(frame, 'Persons: %d' % persons, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
    cv2.putText(frame, 'NPU %.1fms' % (dt * 1000), (10, 65),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    cv2.imwrite(out_path, frame)
    print('image persons=%d infer=%.1fms total_det=%d' % (persons, dt * 1000, len(boxes)))


if __name__ == '__main__':
    main()
