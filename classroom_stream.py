#!/usr/bin/env python3
# 智慧教室 - 边缘端实时人数统计 · 浏览器直播版
# RK3588 NPU 三核 + USB 摄像头 + YOLOv5s，MJPEG 推流到浏览器。
# 复用 classroom_count 的检测/后处理；纯标准库 http.server，无需 Flask。
import cv2
import time
import threading
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from rknnlite.api import RKNNLite
from classroom_count import (MODEL, LABEL_FILE, load_labels, letterbox,
                             post_process, PERSON_ID)

HOST, PORT = '0.0.0.0', 8080
labels = load_labels(LABEL_FILE)

# 最新一帧 JPEG，由推理线程更新，HTTP 线程读取
_cond = threading.Condition()
_jpeg = None


def worker(cam_index):
    """后台线程：取帧 -> NPU 推理 -> 画框计数 -> 编码 JPEG。"""
    global _jpeg
    rknn = RKNNLite()
    rknn.load_rknn(MODEL)
    rknn.init_runtime(core_mask=RKNNLite.NPU_CORE_0_1_2)

    cap = cv2.VideoCapture(cam_index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    times = []
    while True:
        ok, frame = cap.read()
        if not ok:
            time.sleep(0.05)
            continue
        lb, r, left, top = letterbox(frame)
        rgb = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB)
        t0 = time.time()
        outs = rknn.inference(inputs=[rgb[None]])
        times.append(time.time() - t0)
        times = times[-30:]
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

        fps = 1.0 / (sum(times) / len(times))
        cv2.putText(frame, 'Persons: %d' % persons, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
        cv2.putText(frame, 'NPU %.1f FPS' % fps, (10, 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        ok, buf = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            with _cond:
                _jpeg = buf.tobytes()
                _cond.notify_all()


PAGE = """<!doctype html><html lang="zh"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>智慧教室 · 边缘端实时人数统计</title>
<style>
 html,body{margin:0;height:100%;background:#0b0f17;color:#e6edf3;
   font-family:'Microsoft YaHei',Segoe UI,sans-serif;}
 .wrap{display:flex;flex-direction:column;align-items:center;
   justify-content:center;height:100%;}
 h1{font-size:28px;margin:14px 0 4px;font-weight:600;letter-spacing:3px;}
 .sub{color:#8b98a9;font-size:15px;margin-bottom:16px;}
 .videobox{border:2px solid #1f6feb;border-radius:12px;overflow:hidden;
   box-shadow:0 0 36px rgba(31,111,235,.35);}
 img{display:block;width:min(92vw,1024px);height:auto;}
 .foot{margin-top:14px;color:#6e7d90;font-size:14px;}
 .tag{color:#2ea043;font-weight:700;}
</style></head>
<body><div class="wrap">
 <h1>智慧教室 · 边缘端实时人数统计</h1>
 <div class="sub">Orange Pi 5 · RK3588 NPU 三核 · YOLOv5s · 本地推理不上云</div>
 <div class="videobox"><img id="cam" src="/stream.mjpg" alt="connecting..."></div>
 <div class="foot"><span class="tag">● LIVE</span> 实时检测 person 类并计数 · 边缘端独立运行</div>
</div>
<script>
(function(){
  var img = document.getElementById('cam');
  var pending = false;
  function connect(){ pending = false; img.src = '/stream.mjpg?t=' + Date.now(); }
  // 仅在流"真正断开"时才重连（睡眠唤醒 / 网线瞬断），加锁防止反复重连风暴
  img.addEventListener('error', function(){
    if (pending) return; pending = true; setTimeout(connect, 1500);
  });
  // 从后台/睡眠切回前台时，主动重连一次
  document.addEventListener('visibilitychange', function(){
    if (document.visibilityState === 'visible') connect();
  });
  // 注意：初始连接用 HTML 里的 src，不在此再次触发，避免中断正常流
})();
</script>
</body></html>"""


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path in ('/', '/index.html'):
            body = PAGE.encode('utf-8')
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == '/stream.mjpg':
            self.send_response(200)
            self.send_header('Age', '0')
            self.send_header('Cache-Control', 'no-cache, private')
            self.send_header('Pragma', 'no-cache')
            self.send_header('Content-Type',
                             'multipart/x-mixed-replace; boundary=FRAME')
            self.end_headers()
            try:
                while True:
                    with _cond:
                        _cond.wait()
                        frame = _jpeg
                    self.wfile.write(b'--FRAME\r\n')
                    self.wfile.write(b'Content-Type: image/jpeg\r\n')
                    self.wfile.write(('Content-Length: %d\r\n\r\n'
                                      % len(frame)).encode())
                    self.wfile.write(frame)
                    self.wfile.write(b'\r\n')
            except (BrokenPipeError, ConnectionResetError):
                pass
        else:
            self.send_error(404)

    def log_message(self, *args):
        pass


def main():
    cam = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    t = threading.Thread(target=worker, args=(cam,), daemon=True)
    t.start()
    # 等首帧就绪再开服务，避免客户端连上时无图
    with _cond:
        _cond.wait(timeout=15)
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    print('STREAM_READY http://<board-ip>:%d/  (Ctrl-C to stop)' % PORT)
    server.serve_forever()


if __name__ == '__main__':
    main()
