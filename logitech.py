#!/usr/bin/env python3
"""
Logitech Webcam + MJPEG HTTP Stream Server

Usage:
	# 자동 감지(권장): Logitech 카메라를 찾고 MJPEG 서버 실행
	python3 logitech_cam.py

	# 특정 장치 지정
	python3 logitech_cam.py --source /dev/video2

	# 포트/해상도/품질 변경
	python3 logitech_cam.py --port 8091 --width 640 --height 360 --quality 80

	# 연결 확인만 수행
	python3 logitech_cam.py --check-only
"""

import argparse
import glob
import os
import re
import signal
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import ThreadingMixIn

import cv2


DEFAULT_PORT = 8091
LOGITECH_VENDOR_ID = "046d"
PREFERRED_LOGITECH_PRODUCTS = {"085c", "0892", "082d"}  # C922, C920, BRIO


def _to_video_node(dev_path: str) -> str:
	resolved = os.path.realpath(dev_path)
	return os.path.basename(resolved)


def _read_sysfs_attr(dev_path: str, attr: str) -> str:
	video_node = _to_video_node(dev_path)
	attr_path = f"/sys/class/video4linux/{video_node}/{attr}"
	try:
		with open(attr_path, "r", encoding="utf-8") as f:
			return f.read().strip()
	except OSError:
		return ""


def _device_name(dev_path: str) -> str:
	return _read_sysfs_attr(dev_path, "name")


def _device_index(dev_path: str):
	index_raw = _read_sysfs_attr(dev_path, "index")
	try:
		return int(index_raw)
	except ValueError:
		return None


def _get_usb_vid_pid(dev_path: str):
	"""Return (vendor_id, product_id) for a video device, or ('', '')."""
	try:
		video_node = _to_video_node(dev_path)
		devpath = os.path.realpath(f"/sys/class/video4linux/{video_node}")
		for _ in range(10):
			vendor_path = os.path.join(devpath, "idVendor")
			product_path = os.path.join(devpath, "idProduct")
			if os.path.exists(vendor_path) and os.path.exists(product_path):
				vendor = _read_file_text(vendor_path)
				product = _read_file_text(product_path)
				return vendor.lower(), product.lower()
			parent = os.path.dirname(devpath)
			if parent == devpath:
				break
			devpath = parent
	except OSError:
		pass
	return "", ""


def _read_file_text(path: str) -> str:
	try:
		with open(path, "r", encoding="utf-8") as f:
			return f.read().strip()
	except OSError:
		return ""


def _resolve_video_path(dev_path: str) -> str:
	resolved = os.path.realpath(dev_path)
	if resolved.startswith("/dev/video") and os.path.exists(resolved):
		return resolved
	return ""


def _find_logitech_from_by_id() -> str:
	"""Prefer stable /dev/v4l/by-id links for Logitech capture node(index0)."""
	by_id_nodes = sorted(glob.glob("/dev/v4l/by-id/*video-index0"))
	for by_id in by_id_nodes:
		label = os.path.basename(by_id).lower()
		if not re.search(r"(logitech|046d|c922|c920|brio)", label):
			continue
		resolved = _resolve_video_path(by_id)
		if resolved:
			return resolved
	return ""


def find_logitech_device() -> str:
	"""Find Logitech webcam node, preferring capture node(index=0)."""
	by_id_dev = _find_logitech_from_by_id()
	if by_id_dev:
		return by_id_dev

	devices = sorted(glob.glob("/dev/video*"))
	candidates = []

	for dev in devices:
		vendor, product = _get_usb_vid_pid(dev)
		name = _device_name(dev).lower()
		is_logitech_usb = vendor == LOGITECH_VENDOR_ID
		name_match = any(token in name for token in ("logitech", "c922", "c920", "brio"))
		if not is_logitech_usb and not name_match:
			continue

		resolved = _resolve_video_path(dev)
		if not resolved:
			continue

		candidates.append(
			(
				resolved,
				product in PREFERRED_LOGITECH_PRODUCTS,
				is_logitech_usb,
				_device_index(resolved),
				name,
			)
		)

	if not candidates:
		return ""

	candidates.sort(
		key=lambda x: (
			not x[1],
			not x[2],
			x[3] is None,
			x[3] if x[3] is not None else 99,
			x[0],
		)
	)
	return candidates[0][0]


def detect_default_source() -> str:
	"""Choose a default video source, preferring Logitech webcams."""
	logitech_dev = find_logitech_device()
	if logitech_dev:
		return logitech_dev

	# Fallback: avoid virtual/loopback nodes and prefer USB capture node(index=0).
	devices = sorted(glob.glob("/dev/video*"))
	fallback = []
	for dev in devices:
		name = _device_name(dev).lower()
		if "gopro" in name:
			continue
		resolved = _resolve_video_path(dev)
		if not resolved:
			continue
		vendor, _ = _get_usb_vid_pid(resolved)
		fallback.append((resolved, vendor != "", _device_index(resolved), name))

	if not fallback:
		return ""

	fallback.sort(
		key=lambda x: (
			not x[1],
			x[2] is None,
			x[2] if x[2] is not None else 99,
			x[0],
		)
	)
	return fallback[0][0]


def check_camera_ready(source: str, timeout_sec: float = 3.0):
	"""Open camera and verify at least one frame can be read."""
	cap = cv2.VideoCapture(source, cv2.CAP_V4L2)
	if not cap.isOpened():
		return False, "open failed"

	start = time.time()
	ok = False
	while time.time() - start < timeout_sec:
		ret, frame = cap.read()
		if ret and frame is not None:
			ok = True
			break
		time.sleep(0.05)

	cap.release()
	if not ok:
		return False, "no frame"
	return True, "ready"


class FrameGrabber:
	"""Capture thread: always holds the latest frame only."""

	def __init__(self, source, width, height, quality):
		self.source = source
		self.width = width
		self.height = height
		self.quality = quality

		self._frame_jpeg = None
		self._lock = threading.Lock()
		self._condition = threading.Condition(self._lock)
		self._running = False
		self._thread = None

	def start(self):
		self._running = True
		self._thread = threading.Thread(target=self._capture_loop, daemon=True)
		self._thread.start()

	def stop(self):
		self._running = False
		if self._thread:
			self._thread.join(timeout=3)

	def get_frame(self, timeout=2.0):
		with self._condition:
			if self._frame_jpeg is None:
				self._condition.wait(timeout=timeout)
			return self._frame_jpeg

	def _capture_loop(self):
		cap = None
		encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), self.quality]
		frame_count = 0

		while self._running:
			if cap is None or not cap.isOpened():
				if cap:
					cap.release()
				cap = cv2.VideoCapture(self.source, cv2.CAP_V4L2)
				if not cap.isOpened():
					print(f"[!] Failed to open {self.source}, retry in 2s")
					time.sleep(2)
					continue
				print(f"[OK] Opened {self.source}")

			ret, frame = cap.read()
			if not ret or frame is None:
				time.sleep(0.01)
				continue

			if self.width and self.height:
				h, w = frame.shape[:2]
				if w != self.width or h != self.height:
					frame = cv2.resize(
						frame, (self.width, self.height), interpolation=cv2.INTER_AREA
					)

			success, jpeg = cv2.imencode(".jpg", frame, encode_params)
			if not success:
				continue

			with self._condition:
				self._frame_jpeg = jpeg.tobytes()
				self._condition.notify_all()

			frame_count += 1
			if frame_count == 1:
				print("[OK] First frame captured")
			elif frame_count % 300 == 0:
				print(f"[*] {frame_count} frames captured")

		if cap:
			cap.release()


class MJPEGHandler(BaseHTTPRequestHandler):
	grabber = None

	def do_GET(self):
		if self.path.startswith("/stream"):
			self._handle_stream()
		elif self.path.startswith("/snapshot"):
			self._handle_snapshot()
		else:
			self.send_response(200)
			self.send_header("Content-Type", "text/html")
			self.end_headers()
			self.wfile.write(
				b"<html><body>"
				b"<h2>Logitech MJPEG Server</h2>"
				b"<p><a href='/stream'>/stream</a> - MJPEG live stream</p>"
				b"<p><a href='/snapshot'>/snapshot</a> - Single JPEG frame</p>"
				b"<img src='/stream' style='max-width:100%'>"
				b"</body></html>"
			)

	def _handle_stream(self):
		self.send_response(200)
		self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
		self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
		self.send_header("Access-Control-Allow-Origin", "*")
		self.end_headers()

		prev_frame = None
		try:
			while True:
				jpeg = self.grabber.get_frame(timeout=5.0)
				if jpeg is None:
					continue
				if jpeg is prev_frame:
					time.sleep(0.005)
					continue
				prev_frame = jpeg

				self.wfile.write(b"--frame\r\n")
				self.wfile.write(b"Content-Type: image/jpeg\r\n")
				self.wfile.write(f"Content-Length: {len(jpeg)}\r\n".encode())
				self.wfile.write(b"\r\n")
				self.wfile.write(jpeg)
				self.wfile.write(b"\r\n")
				self.wfile.flush()
		except (BrokenPipeError, ConnectionResetError):
			pass

	def _handle_snapshot(self):
		jpeg = self.grabber.get_frame(timeout=5.0)
		if jpeg is None:
			self.send_response(503)
			self.end_headers()
			self.wfile.write(b"No frame available")
			return

		self.send_response(200)
		self.send_header("Content-Type", "image/jpeg")
		self.send_header("Content-Length", str(len(jpeg)))
		self.send_header("Cache-Control", "no-cache")
		self.send_header("Access-Control-Allow-Origin", "*")
		self.end_headers()
		self.wfile.write(jpeg)

	def log_message(self, format, *args):
		pass


class ThreadedHTTPServer(ThreadingMixIn, HTTPServer):
	daemon_threads = True
	allow_reuse_address = True


def main():
	parser = argparse.ArgumentParser(description="Logitech Webcam + MJPEG HTTP Stream Server")
	parser.add_argument("--source", default="", help="Video source (ex: /dev/video2). Empty=auto")
	parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="HTTP server port")
	parser.add_argument("--quality", type=int, default=80, help="JPEG quality 1-100")
	parser.add_argument("--width", type=int, default=0, help="Resize width (0 = no resize)")
	parser.add_argument("--height", type=int, default=0, help="Resize height (0 = no resize)")
	parser.add_argument("--check-only", action="store_true", help="Exit after camera connection check")
	args = parser.parse_args()

	source = args.source.strip() or detect_default_source()
	if not source:
		print("[!] 카메라 장치를 찾지 못했습니다. --source /dev/videoX 로 지정하세요.")
		raise SystemExit(1)

	print(f"[*] 선택된 카메라: {source} ({_device_name(source)})")
	ok, reason = check_camera_ready(source)
	if not ok:
		print(f"[!] 카메라 확인 실패: {reason}")
		print("    팁: 권한(video 그룹), 장치 점유 여부, 케이블 연결 상태를 확인하세요.")
		raise SystemExit(1)

	print("[OK] 카메라 연결/프레임 확인 완료")
	if args.check_only:
		raise SystemExit(0)

	width = args.width if args.width > 0 else None
	height = args.height if args.height > 0 else None

	grabber = FrameGrabber(source=source, width=width, height=height, quality=args.quality)
	MJPEGHandler.grabber = grabber
	server = ThreadedHTTPServer(("0.0.0.0", args.port), MJPEGHandler)

	cleanup_done = False

	def cleanup():
		nonlocal cleanup_done
		if cleanup_done:
			return
		cleanup_done = True
		print("\n[!] 종료 중...")
		grabber.stop()
		try:
			server.server_close()
		except Exception:
			pass
		print("[OK] 정리 완료.")

	def _raise_keyboard_interrupt(sig, frame):
		raise KeyboardInterrupt

	signal.signal(signal.SIGINT, _raise_keyboard_interrupt)
	signal.signal(signal.SIGTERM, _raise_keyboard_interrupt)

	try:
		grabber.start()

		print("")
		print("========================================")
		print("  Logitech MJPEG Stream Ready!")
		print(f"  Stream:   http://0.0.0.0:{args.port}/stream")
		print(f"  Snapshot: http://0.0.0.0:{args.port}/snapshot")
		print(f"  Source:   {source}")
		print(f"  Quality:  {args.quality}")
		if width and height:
			print(f"  Resize:   {width}x{height}")
		print("  Ctrl+C 로 종료")
		print("========================================")
		print("")

		server.serve_forever(poll_interval=0.5)
	except KeyboardInterrupt:
		print("\n[!] Ctrl+C 감지, 종료합니다...")
	finally:
		cleanup()


if __name__ == "__main__":
	main()
