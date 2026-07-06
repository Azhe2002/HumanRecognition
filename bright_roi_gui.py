#!/usr/bin/env python3
"""
Bright-Clothing ROI Detector GUI
通过 HSV 高饱和度区域检测鲜艳衣服，定位人物 ROI。
输入：320×240 图片
输出：ROI 框 + 原图上标记最可能出现人物的区域

v3 更新（根据实测图像重新定位问题）：
- 根因不是"地面反光和衣服之间有条细桥"，而是笼子的金属网眼在强光下
  产生了大量细小反光噪声，HSV 阈值把这些噪声也当成了"亮色/白色"，
  MORPH_CLOSE 又把它们和地面反光、人物衣服粘成一大片。
- 用较大核的开运算（先腐蚀再膨胀）直接抹掉网眼噪声，同时切断地面
  反光与衣服之间本就很薄的连接——这一步做完之后两者已经是独立的
  连通域，不再需要额外的分割算法。
- 打分函数把宽高比从"软惩罚"改成"硬性淘汰"：地面反光粘连后通常是
  长条状，人物包围盒接近方形，直接过滤掉超过阈值的候选比软惩罚更
  可靠（软惩罚容易被面积/边缘密度更高的反光噪声反超）。
- 新增调试开关，可直接查看净化后的 Mask 分块效果，方便调参。
"""

import cv2
import numpy as np
import gi
gi.require_version("Gtk", "3.0")
from gi.repository import Gtk, GLib, GdkPixbuf

# ─── 配置 ────────────────────────────────────────────────
HSV_BRIGHT_LOWER = np.array([0, 120, 100])
HSV_BRIGHT_UPPER = np.array([180, 255, 255])
HSV_WHITE_LOWER  = np.array([0, 0, 200])
HSV_WHITE_UPPER  = np.array([180, 30, 255])
MORPH_KERNEL = (5, 5)
MIN_AREA = 200
ROI_PAD = 10
CANNY_LOW  = 30
CANNY_HIGH = 90

# --- 形态学开运算核大小（关键调参项） ---
# 根本问题：笼子的金属网在强光下会产生大量细小、分散的高亮反光点，
# HSV 阈值把这些网眼反光也当成了"亮色/白色"，MORPH_CLOSE 又把它们和
# 地面反光、人物衣服全部粘连成一大片。开运算（先腐蚀再膨胀）用一个
# 足够大的核，可以把这些"细线/小点状"的网眼噪声直接抹掉，同时把地面
# 反光与人物衣服之间本来就很薄的连接处一并切断——这比事后再用
# Watershed 去拆更直接有效。
# 调参提示：核太小 → 网眼噪声/粘连去不干净；核太大 → 人物衣服本身
# 也可能被抹掉或严重缩小。用调试开关观察"净化后的 Mask"效果来调整。
MORPH_OPEN_KERNEL_SIZE = 7

# --- 硬性宽高比上限（关键调参项） ---
# 地面反光/网眼粘连后的连通域通常是长条状（很宽很矮），人物衣服的
# 包围盒则接近方形。与其对宽高比只做"软惩罚"（容易被面积和边缘密度
# 反超），这里直接一票否决：宽高比超过此值的候选区域直接淘汰，不参与
# 打分。如果人物经常弯腰/横躺导致包围盒变宽，适当调大这个值。
MAX_ASPECT_RATIO = 1.8

# --- 打分函数中的边界加成 ---
# 人物常出现在画面边缘/角落，反光地面通常在画面中部大范围铺开。
# 0 = 不加成；数值越大，越偏向选择靠近边界的候选区域。
BORDER_BONUS_WEIGHT = 0.4


# ─── 核心算法 ────────────────────────────────────────────
def _border_proximity_bonus(rect, img_shape):
    """越靠近图像边界/角落，加成越高（0=图像中心，1=贴边界）"""
    h, w = img_shape
    x, y, cw, ch = rect
    cx, cy = x + cw / 2.0, y + ch / 2.0
    dx = min(cx, w - cx) / (w / 2.0)
    dy = min(cy, h - cy) / (h / 2.0)
    edge_closeness = 1.0 - min(dx, dy)
    return 1.0 + BORDER_BONUS_WEIGHT * edge_closeness


def _clothing_score(edges, contour, img_shape=None):
    """计算轮廓的「衣服可能性」得分。
    得分 = 面积 × 边缘密度 × 边界靠近加成，宽高比超过硬性上限直接淘汰（返回0）。

    之所以把宽高比从"软惩罚"改成"硬性淘汰"：反光/网眼噪声粘连后的
    区域面积和边缘密度往往比人物衣服还高（网眼反光本身就很"碎"，
    边缘密度会虚高），软惩罚很容易被这些数值反超，导致误选。人的
    包围盒宽高比通常不会太极端，直接用一个上限过滤更可靠。
    """
    area = cv2.contourArea(contour)
    x, y, cw, ch = cv2.boundingRect(contour)

    aspect = max(cw, ch) / max(min(cw, ch), 1)
    if aspect > MAX_ASPECT_RATIO:
        return 0.0

    mask_cnt = np.zeros(edges.shape, dtype=np.uint8)
    cv2.drawContours(mask_cnt, [contour], -1, 255, -1)
    edge_inside = cv2.bitwise_and(edges, edges, mask=mask_cnt)
    edge_pixels = cv2.countNonZero(edge_inside)
    edge_density = edge_pixels / max(area, 1)

    score = area * edge_density

    if img_shape is not None:
        score *= _border_proximity_bonus((x, y, cw, ch), img_shape)

    return score


def _build_mask(hsv):
    """构建鲜艳色 + 白色合并 mask，并用开运算清除金属网眼产生的
    细小/分散反光噪声（这才是导致地面与衣服"粘连"的真正原因之一：
    整张图的网眼反光把大片区域连成了一片，MORPH_CLOSE 只是把这些
    噪声再粘得更牢）。"""
    mask_bright = cv2.inRange(hsv, HSV_BRIGHT_LOWER, HSV_BRIGHT_UPPER)
    mask_white = cv2.inRange(hsv, HSV_WHITE_LOWER, HSV_WHITE_UPPER)
    mask = cv2.bitwise_or(mask_bright, mask_white)

    # 开运算：先腐蚀掉细线/小点状的网眼反光噪声，再膨胀恢复真正大块
    # 区域（地面反光、衣服）的大小。核越大，去噪越彻底，但也越容易
    # 侵蚀掉本来就不大的衣服区域，需要按实际画面调参。
    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                             (MORPH_OPEN_KERNEL_SIZE, MORPH_OPEN_KERNEL_SIZE))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, open_kernel)

    # 闭运算：把开运算后残留的、真正属于同一物体的小碎块重新连起来
    close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, MORPH_KERNEL)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_kernel)
    return mask


def colorize_labels(labels):
    """调试用：把标签图转成彩色图，方便肉眼检查净化后的 Mask 分离效果。
    0 = 背景，1、2、3... = 各个独立连通域。"""
    h, w = labels.shape
    out = np.zeros((h, w, 3), dtype=np.uint8)
    rng = np.random.RandomState(42)
    out[labels == 0] = (60, 60, 60)          # 背景：深灰
    for lbl in range(1, int(labels.max()) + 1):
        color = tuple(int(c) for c in rng.randint(80, 255, size=3))
        out[labels == lbl] = color
    return out


def detect_bright_roi(image_bgr, debug=False):
    """检测鲜艳/白色衣服区域，返回 (roi, rect) 或 (None, None)；
    debug=True 时额外返回 (mask, labels) 用于可视化排查。"""
    h, w = image_bgr.shape[:2]
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    edges = cv2.Canny(gray, CANNY_LOW, CANNY_HIGH)
    mask = _build_mask(hsv)

    n_labels, labels = cv2.connectedComponents(mask)

    candidates = []  # (contour, score)
    for label_id in range(1, n_labels):
        region_mask = np.uint8(labels == label_id) * 255
        if cv2.countNonZero(region_mask) < MIN_AREA:
            continue
        contours, _ = cv2.findContours(region_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            if cv2.contourArea(cnt) < MIN_AREA:
                continue
            candidates.append((cnt, _clothing_score(edges, cnt, (h, w))))

    if not candidates:
        return (None, None, mask, labels) if debug else (None, None)

    max_cnt, best_score = max(candidates, key=lambda item: item[1])

    if best_score <= 0.0:
        # 所有候选都被硬性宽高比条件淘汰
        return (None, None, mask, labels) if debug else (None, None)

    x, y, cw, ch = cv2.boundingRect(max_cnt)
    x1 = max(0, x - ROI_PAD)
    y1 = max(0, y - ROI_PAD)
    x2 = min(w, x + cw + ROI_PAD)
    y2 = min(h, y + ch + ROI_PAD)
    roi = image_bgr[y1:y2, x1:x2]
    rect = (x1, y1, x2 - x1, y2 - y1)

    if debug:
        return roi, rect, mask, labels
    return roi, rect


def draw_roi_box(image_bgr, rect):
    """在原图上绘制 ROI 矩形框"""
    if rect is None:
        return image_bgr.copy()
    x, y, w, h = rect
    result = image_bgr.copy()
    cv2.rectangle(result, (x, y), (x + w, y + h), (0, 255, 0), 2)
    cv2.putText(result, "ROI", (x, y - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    return result


# ─── 图像转换 ────────────────────────────────────────────
def bgr_to_pixbuf(image_bgr):
    """OpenCV BGR → GdkPixbuf"""
    image_bgr = np.ascontiguousarray(image_bgr)
    h, w = image_bgr.shape[:2]
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    return GdkPixbuf.Pixbuf.new_from_data(
        rgb.tobytes(), GdkPixbuf.Colorspace.RGB, False, 8, w, h, w * 3
    )


# ─── 主窗口 ──────────────────────────────────────────────
class RoIDetectorWindow(Gtk.ApplicationWindow):
    def __init__(self, app):
        super().__init__(title="Bright-Clothing ROI Detector", application=app)
        self.set_default_size(760, 500)
        self.set_border_width(12)

        self.image_path: str | None = None
        self.image_bgr: np.ndarray | None = None

        self._build_ui()

    def _build_ui(self):
        main_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10)

        # ── 控制栏 ──
        ctrl_row = Gtk.Box(spacing=8)

        self.btn_pick = Gtk.Button(label="选择图像 (320×240)")
        self.btn_pick.connect("clicked", self._on_pick_image)
        ctrl_row.pack_start(self.btn_pick, False, False, 0)

        self.btn_detect = Gtk.Button(label="▶ 检测 ROI")
        self.btn_detect.connect("clicked", self._on_detect)
        self.btn_detect.set_sensitive(False)
        ctrl_row.pack_start(self.btn_detect, False, False, 0)

        self.chk_debug = Gtk.CheckButton(label="调试: 显示分割标签")
        self.chk_debug.connect("toggled", self._on_debug_toggled)
        ctrl_row.pack_start(self.chk_debug, False, False, 0)

        self.lbl_status = Gtk.Label(label="请选择一张 320×240 图像")
        self.lbl_status.set_xalign(0)
        ctrl_row.pack_start(self.lbl_status, True, True, 0)

        main_box.pack_start(ctrl_row, False, False, 0)

        # ── 双栏显示：原图 + ROI ──
        paned = Gtk.Paned(orientation=Gtk.Orientation.HORIZONTAL)
        paned.set_wide_handle(True)

        left_frame = Gtk.Frame(label="📷 原图 + ROI 框")
        left_frame.set_label_align(0.02, 0.5)
        self.img_original = Gtk.Image()
        left_frame.add(self.img_original)
        paned.pack1(left_frame, True, False)

        self.right_frame = Gtk.Frame(label="✂ ROI 裁剪")
        self.right_frame.set_label_align(0.02, 0.5)
        self.img_roi = Gtk.Image()
        self.right_frame.add(self.img_roi)
        paned.pack2(self.right_frame, True, False)

        paned.set_position(380)
        main_box.pack_start(paned, True, True, 0)

        self.add(main_box)

    # ── 事件处理 ─────────────────────────────────────────

    def _on_pick_image(self, _widget):
        dialog = Gtk.FileChooserDialog(
            title="选择图像",
            parent=self,
            action=Gtk.FileChooserAction.OPEN,
        )
        dialog.add_buttons(
            Gtk.STOCK_CANCEL, Gtk.ResponseType.CANCEL,
            Gtk.STOCK_OPEN, Gtk.ResponseType.OK,
        )

        filter_img = Gtk.FileFilter()
        filter_img.set_name("图像文件")
        for ext in ["*.jpg", "*.jpeg", "*.png", "*.bmp"]:
            filter_img.add_pattern(ext)
        dialog.add_filter(filter_img)

        dialog.set_current_folder("/home/azhe/workspace/BinDetection")

        if dialog.run() == Gtk.ResponseType.OK:
            self.image_path = dialog.get_filename()
            self._load_image()
        dialog.destroy()

    def _load_image(self):
        self.image_bgr = cv2.imread(self.image_path)
        if self.image_bgr is None:
            self.lbl_status.set_text("❌ 无法读取图像")
            return

        h, w = self.image_bgr.shape[:2]
        if w != 320 or h != 240:
            self.lbl_status.set_text(f"⚠ 图像尺寸 {w}×{h}，需要 320×240，已自动缩放")
            self.image_bgr = cv2.resize(self.image_bgr, (320, 240))

        pixbuf = bgr_to_pixbuf(self.image_bgr)
        self.img_original.set_from_pixbuf(pixbuf)
        self.img_roi.clear()

        self.btn_detect.set_sensitive(True)
        self.lbl_status.set_text(f"✅ 已加载: {w}×{h} — 点击「检测 ROI」")

    def _on_debug_toggled(self, widget):
        label = "🔍 分割标签图" if widget.get_active() else "✂ ROI 裁剪"
        self.right_frame.set_label(label)
        # 切换开关后立即用当前图像刷新一次显示
        if self.image_bgr is not None:
            self._on_detect(None)

    def _on_detect(self, _widget):
        if self.image_bgr is None:
            return

        debug = self.chk_debug.get_active()
        result = detect_bright_roi(self.image_bgr, debug=debug)
        if debug:
            roi, rect, mask, labels = result
        else:
            roi, rect = result

        marked = draw_roi_box(self.image_bgr, rect)
        self.img_original.set_from_pixbuf(bgr_to_pixbuf(marked))

        if debug:
            self.img_roi.set_from_pixbuf(bgr_to_pixbuf(colorize_labels(labels)))
        elif roi is not None:
            self.img_roi.set_from_pixbuf(bgr_to_pixbuf(roi))
        else:
            self.img_roi.clear()

        if rect is not None:
            x, y, w, h = rect
            self.lbl_status.set_text(f"✅ ROI 检测成功 — 位置 ({x},{y}) 尺寸 {w}×{h}")
        else:
            self.lbl_status.set_text("❌ 未检测到鲜艳衣服区域")


# ─── 应用入口 ────────────────────────────────────────────

class RoIDetectorApp(Gtk.Application):
    def __init__(self):
        super().__init__(application_id="workspace.azhe.bright-roi-detector")

    def do_activate(self):
        window = RoIDetectorWindow(self)
        window.show_all()


def main():
    app = RoIDetectorApp()
    app.run()


if __name__ == "__main__":
    main()