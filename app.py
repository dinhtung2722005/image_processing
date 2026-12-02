"""Standalone classroom demo. Run with: python app.py."""

import os
import sys
from pathlib import Path
from time import perf_counter

import cv2
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QFontDatabase, QImage, QKeySequence, QPainter, QPen, QShortcut
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFrame,
    QFormLayout, QHBoxLayout, QLabel, QMainWindow, QMessageBox, QPushButton,
    QScrollArea, QSizePolicy, QSpinBox, QSplitter, QVBoxLayout, QWidget,
)

from processing import (
    Parameters, apply_operation, comparison_image, read_image, sample_image,
    write_image,
)


OPERATIONS = {
    'crop': ('Cắt vùng ảnh (ROI)', (),
             'Kéo chuột trên ảnh gốc để chọn một hình chữ nhật. Kết quả chỉ giữ các pixel bên trong vùng chọn.',
             'I_out = I[y1:y2, x1:x2]', 'Tách vùng ảnh như bước crop trong luồng xử lý của repo.'),
    'resize': ('Đổi kích thước + thêm nền', ('size',),
               'Thu/phóng ảnh giữ nguyên tỉ lệ; đặt ảnh ở góc trên trái của khung vuông. Phần còn lại được đệm màu đen.',
               's = S / max(W, H);  W\' = sW;  H\' = sH', 'Tách và đơn giản hóa từ utils/face_align.py: square_crop().'),
    'affine': ('Xoay và phóng/thu ảnh', ('angle', 'scale'),
               'Biến đổi affine quanh tâm ảnh. Góc dương xoay ngược chiều kim đồng hồ. Giữ nguyên khung ảnh nên phần vượt khung bị cắt.',
               '[x\', y\'] = M · [x, y, 1]', 'Đơn giản hóa phép biến đổi trong utils/face_align.py: transform().'),
    'gaussian': ('Làm mờ Gaussian', ('kernel', 'sigma'),
                 'Tính trung bình có trọng số Gaussian để làm mượt ảnh. Vùng gần tâm kernel có trọng số lớn hơn. Chọn ROI để chỉ làm mờ một vùng.',
                 'I_out = G(k, sigma) * I', 'Tách từ app/privateframe/artifact_render.py: _gaussian_blur().'),
    'mosaic': ('Che ảnh dạng ô vuông (mosaic)', ('block',),
               'Thu nhỏ vùng ảnh bằng nội suy diện tích, rồi phóng lại bằng láng giềng gần nhất. Kích thước ô càng lớn, chi tiết bị che càng nhiều.',
               'ROI → resize nhỏ (AREA) → resize gốc (NEAREST)', 'Tách từ app/privateframe/artifact_render.py: _blur().'),
    'feather': ('Làm mờ có mask chuyển mềm', ('kernel', 'sigma'),
                'Tạo mask vùng chọn, làm mượt biên mask rồi trộn ảnh mờ với ảnh gốc. Chọn ROI để quan sát vùng chuyển tiếp.',
                'I_out = alpha · I_blur + (1 − alpha) · I', 'Chuyển ý tưởng mask Gaussian + alpha blending từ model_zoo/inswapper.py.'),
    'gray': ('Chuyển ảnh xám', (),
             'Gộp ba kênh màu thành một kênh cường độ sáng. Đây là đầu vào cho phân ngưỡng, hình thái học và phát hiện biên.',
             'Y ≈ 0.299R + 0.587G + 0.114B', 'Bổ sung để giải thích các bước tiền xử lý.'),
    'threshold': ('Phân ngưỡng nhị phân', ('threshold', 'invert'),
                  'So sánh mức xám với ngưỡng T để tạo ảnh chỉ có hai mức 0 và 255. Bật đảo màu nếu vật thể tối trên nền sáng.',
                  'B(x,y) = 255 nếu Y(x,y) > T; ngược lại 0', 'Bổ sung cho bài học; repo dùng phép ngưỡng để tạo mask trong inswapper.py.'),
    'erode': ('Co vùng trắng (erosion)', ('threshold', 'invert', 'kernel'),
              'Tạo ảnh nhị phân rồi lấy giá trị nhỏ nhất trong lân cận kernel. Vùng trắng co lại; các đốm trắng nhỏ có thể biến mất.',
              'B_out(x,y) = min B(x+i, y+j)', 'Tách phép cv2.erode() từ model_zoo/inswapper.py; áp dụng lên mask nhị phân để trình diễn.'),
    'dilate': ('Giãn vùng trắng (dilation)', ('threshold', 'invert', 'kernel'),
               'Tạo ảnh nhị phân rồi lấy giá trị lớn nhất trong lân cận kernel. Vùng trắng nở ra; các khoảng hở nhỏ có thể được nối lại.',
               'B_out(x,y) = max B(x+i, y+j)', 'Tách phép cv2.dilate() từ model_zoo/inswapper.py; áp dụng lên mask nhị phân để trình diễn.'),
    'opening': ('Phép mở (opening)', ('threshold', 'invert', 'kernel'),
                'Co rồi giãn bằng cùng kernel. Dùng để loại các đốm trắng nhỏ trên nền đen. Thử kernel 5 hoặc 7 trên ảnh mẫu.',
                'Opening(B) = Dilate(Erode(B))', 'Bổ sung bằng cách kết hợp hai phép hình thái học đã có trong repo.'),
    'closing': ('Phép đóng (closing)', ('threshold', 'invert', 'kernel'),
                'Giãn rồi co bằng cùng kernel. Dùng để lấp lỗ đen nhỏ bên trong vùng trắng. Thử kernel 5 hoặc 7 trên ảnh mẫu.',
                'Closing(B) = Erode(Dilate(B))', 'Bổ sung bằng cách kết hợp hai phép hình thái học đã có trong repo.'),
    'canny': ('Phát hiện biên Canny', ('kernel', 'sigma', 'low', 'high'),
              'Chuyển xám, lọc Gaussian, tính gradient, làm mảnh biên và nối biên theo hai ngưỡng. Thử kernel 3 để giữ nhiều chi tiết.',
              'Xám → Gaussian → Gradient → Làm mảnh → Hai ngưỡng', 'Bổ sung cho môn xử lý ảnh; không phải thuật toán tách nguyên bản từ repo.'),
}


class ImageCanvas(QWidget):
    region_changed = Signal(object)

    def __init__(self, selectable=False):
        super().__init__()
        self.selectable = selectable
        self.image = None
        self.roi = None
        self.start = None
        self.end = None
        self.setMinimumSize(180, 200)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        if selectable:
            self.setCursor(Qt.CursorShape.CrossCursor)

    def set_image(self, image):
        self.image = image
        if image.ndim == 2:
            self.qimage = QImage(image.data, image.shape[1], image.shape[0], image.strides[0],
                                 QImage.Format.Format_Grayscale8).copy()
        else:
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            self.qimage = QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0],
                                 QImage.Format.Format_RGB888).copy()
        self.update()

    def clear_image(self):
        self.image = None
        self.update()

    def image_rect(self):
        if self.image is None:
            return QRectF()
        height, width = self.image.shape[:2]
        ratio = min(max(1, self.width() - 24) / width, max(1, self.height() - 24) / height)
        return QRectF((self.width() - width * ratio) / 2,
                      (self.height() - height * ratio) / 2, width * ratio, height * ratio)

    def image_point(self, position):
        rect = self.image_rect()
        height, width = self.image.shape[:2]
        x = min(width, max(0, (position.x() - rect.x()) * width / rect.width()))
        y = min(height, max(0, (position.y() - rect.y()) * height / rect.height()))
        return x, y

    def clear_region(self):
        self.roi = self.start = self.end = None
        self.update()
        self.region_changed.emit(None)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor('#101a29'))
        if self.image is None:
            return
        rect = self.image_rect()
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.drawImage(rect, self.qimage)
        coordinates = self.roi
        if self.start is not None and self.end is not None:
            coordinates = (*self.start, *self.end)
        if coordinates:
            height, width = self.image.shape[:2]
            x1, y1, x2, y2 = coordinates
            selection = QRectF(QPointF(rect.x() + x1 / width * rect.width(),
                                       rect.y() + y1 / height * rect.height()),
                               QPointF(rect.x() + x2 / width * rect.width(),
                                       rect.y() + y2 / height * rect.height())).normalized()
            painter.fillRect(selection, QColor(45, 212, 191, 32))
            painter.setPen(QPen(QColor('#5eead4'), 2, Qt.PenStyle.DashLine))
            painter.drawRect(selection)

    def mousePressEvent(self, event):
        if (self.selectable and self.image is not None and
                event.button() == Qt.MouseButton.LeftButton and
                self.image_rect().contains(event.position())):
            self.start = self.end = self.image_point(event.position())
            self.update()

    def mouseMoveEvent(self, event):
        if self.start is not None:
            self.end = self.image_point(event.position())
            self.update()

    def mouseReleaseEvent(self, event):
        if self.start is None or event.button() != Qt.MouseButton.LeftButton:
            return
        import math
        self.end = self.image_point(event.position())
        x1, x2 = sorted((self.start[0], self.end[0]))
        y1, y2 = sorted((self.start[1], self.end[1]))
        self.start = self.end = None
        if x2 - x1 >= 1 and y2 - y1 >= 1:
            self.roi = (math.floor(x1), math.floor(y1), math.ceil(x2), math.ceil(y2))
            self.region_changed.emit(self.roi)
        self.update()


class DemoWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        # Qt's offscreen platform may not discover Windows system fonts.
        # Load the installed font directly; do not distribute font binaries.
        if sys.platform == 'win32' and not QFontDatabase.families():
            font_folder = Path(os.environ.get('WINDIR', 'C:/Windows')) / 'Fonts'
            for filename in ('segoeui.ttf', 'segoeuib.ttf'):
                font_path = font_folder / filename
                if font_path.is_file():
                    QFontDatabase.addApplicationFont(str(font_path))
            QApplication.instance().setFont(QFont('Segoe UI', 10))
        self.setWindowTitle('Demo môn Xử lý ảnh | Image Processing Lab')
        self.resize(1380, 850)
        self.original = None
        self.result = None
        self.roi = None
        self.last_operation = None
        self.current_file = 'Ảnh mẫu hình học'
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.setInterval(100)
        self.timer.timeout.connect(self.process_image)
        self.controls = {}
        self.control_labels = {}
        root = QWidget()
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        layout.setContentsMargins(22, 18, 22, 12)
        header = QHBoxLayout()
        heading = QVBoxLayout()
        title = QLabel('IMAGE PROCESSING LAB')
        title.setObjectName('title')
        heading.addWidget(title)
        subtitle = QLabel('Demo môn Xử lý ảnh · Chọn phép xử lý → thay đổi tham số → so sánh')
        subtitle.setObjectName('muted')
        heading.addWidget(subtitle)
        header.addLayout(heading)
        header.addStretch()
        for label, callback in [('Mở ảnh…', self.open_image), ('Ảnh mẫu', self.load_sample),
                                ('Lưu kết quả…', self.save_result), ('Lưu đối chiếu…', self.save_comparison)]:
            button = QPushButton(label)
            button.clicked.connect(callback)
            header.addWidget(button)
            if label == 'Mở ảnh…':
                button.setObjectName('primary')
        layout.addLayout(header)
        layout.addSpacing(12)
        body = QSplitter(Qt.Orientation.Horizontal)
        layout.addWidget(body, 1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(285)
        scroll.setMaximumWidth(370)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        settings = QWidget()
        settings_layout = QVBoxLayout(settings)
        settings_layout.setContentsMargins(4, 4, 16, 4)
        section = QLabel('PHÉP XỬ LÝ')
        section.setObjectName('section')
        settings_layout.addWidget(section)
        self.operation = QComboBox()
        for key, (name, *_) in OPERATIONS.items():
            self.operation.addItem(name, key)
        self.operation.setCurrentIndex(self.operation.findData('gaussian'))
        settings_layout.addWidget(self.operation)
        self.region_label = self.text_label('Vùng chọn: toàn ảnh')
        settings_layout.addWidget(self.region_label)
        clear_button = QPushButton('Bỏ vùng chọn')
        clear_button.clicked.connect(lambda: self.input_canvas.clear_region())
        settings_layout.addWidget(clear_button)
        self.region_hint = self.text_label('Kéo chuột trên ảnh gốc để chọn vùng xử lý.')
        self.region_hint.setObjectName('muted')
        settings_layout.addWidget(self.region_hint)
        settings_layout.addSpacing(8)
        self.form = QFormLayout()
        self.form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        fields = [('size', 'Cạnh vuông S', 32, 2048, 640, 32),
                  ('angle', 'Góc xoay (°)', -180, 180, 20, 1),
                  ('scale', 'Tỉ lệ phóng/thu', .1, 3.0, 1.0, .1),
                  ('kernel', 'Kernel k × k', 1, 51, 15, 2),
                  ('sigma', 'Sigma (0: tự động)', 0.0, 30.0, 0.0, .5),
                  ('block', 'Cỡ ô mosaic (px)', 2, 100, 16, 1),
                  ('threshold', 'Ngưỡng T', 0, 255, 127, 1),
                  ('low', 'Ngưỡng Canny thấp', 0, 255, 60, 1),
                  ('high', 'Ngưỡng Canny cao', 0, 255, 140, 1)]
        for key, name, minimum, maximum, default, step in fields:
            spin = QDoubleSpinBox() if key in ('scale', 'sigma') else QSpinBox()
            if isinstance(spin, QDoubleSpinBox):
                spin.setDecimals(1)
            spin.setRange(minimum, maximum)
            spin.setSingleStep(step)
            spin.setValue(default)
            spin.setKeyboardTracking(False)
            self.controls[key] = spin
            label = QLabel(name)
            self.control_labels[key] = label
            self.form.addRow(label, spin)
            spin.valueChanged.connect(self.schedule_processing)
        self.controls['invert'] = QCheckBox('Đảo trắng / đen')
        self.controls['invert'].toggled.connect(self.schedule_processing)
        self.control_labels['invert'] = QLabel('Nhị phân')
        self.form.addRow(self.control_labels['invert'], self.controls['invert'])
        settings_layout.addLayout(self.form)
        settings_layout.addSpacing(12)
        settings_layout.addWidget(self.text_label('NGUYÊN LÝ', 'section'))
        self.explanation = self.text_label('')
        settings_layout.addWidget(self.explanation)
        self.formula = self.text_label('', 'formula')
        settings_layout.addWidget(self.formula)
        self.source = self.text_label('', 'muted')
        settings_layout.addWidget(self.source)
        settings_layout.addStretch()
        footnote = self.text_label('Mỗi phép được áp dụng trên ảnh gốc.\nKernel chẵn được làm tròn lên số lẻ.\nCtrl+O: mở ảnh · Ctrl+S: lưu kết quả', 'muted')
        settings_layout.addWidget(footnote)
        scroll.setWidget(settings)
        body.addWidget(scroll)
        previews = QSplitter(Qt.Orientation.Horizontal)
        self.input_canvas = ImageCanvas(selectable=True)
        self.output_canvas = ImageCanvas()
        self.input_info = QLabel()
        self.output_info = QLabel()
        for title, caption, canvas, info in (
            ('ẢNH GỐC', 'Kéo chuột để chọn vùng (ROI)', self.input_canvas, self.input_info),
            ('KẾT QUẢ', 'Cập nhật khi thay đổi tham số', self.output_canvas, self.output_info),
        ):
            panel = QFrame()
            panel.setObjectName('preview')
            column = QVBoxLayout(panel)
            column.setContentsMargins(12, 14, 12, 12)
            column.addWidget(self.text_label(title, 'section'))
            column.addWidget(self.text_label(caption, 'muted'))
            column.addWidget(canvas, 1)
            column.addWidget(info)
            previews.addWidget(panel)
        previews.setSizes([500, 500])
        body.addWidget(previews)
        body.setSizes([320, 1030])
        self.statusBar().showMessage('Sẵn sàng')
        self.input_canvas.region_changed.connect(self.set_region)
        self.operation.currentIndexChanged.connect(self.change_operation)
        QShortcut(QKeySequence.StandardKey.Open, self, activated=self.open_image)
        QShortcut(QKeySequence.StandardKey.Save, self, activated=self.save_result)
        self.load_sample()

    @staticmethod
    def text_label(text, object_name=None):
        label = QLabel(text)
        label.setWordWrap(True)
        label.setTextFormat(Qt.TextFormat.PlainText)
        if object_name:
            label.setObjectName(object_name)
        return label

    def load_sample(self):
        self.load_array(sample_image(), 'Ảnh mẫu hình học')

    def load_array(self, image, name):
        self.original = image.copy()
        self.current_file = name
        self.input_canvas.set_image(self.original)
        self.input_canvas.clear_region()
        h, w = image.shape[:2]
        self.input_info.setText(f'{w} × {h} px · BGR 8-bit')
        self.change_operation()

    def open_image(self):
        path, _ = QFileDialog.getOpenFileName(self, 'Chọn ảnh', '',
            'Ảnh (*.png *.jpg *.jpeg *.bmp *.webp);;Tất cả (*)')
        if path:
            try:
                self.load_array(read_image(path), Path(path).name)
            except (OSError, ValueError, cv2.error) as error:
                QMessageBox.warning(self, 'Không mở được ảnh', str(error))

    def set_region(self, roi):
        self.roi = roi
        if roi:
            x1, y1, x2, y2 = roi
            self.region_label.setText(f'ROI: ({x1}, {y1}) → ({x2}, {y2})\n{x2 - x1} × {y2 - y1} px')
        else:
            self.region_label.setText('Vùng chọn: toàn ảnh')
        self.schedule_processing()

    def parameters(self):
        values = {key: widget.isChecked() if isinstance(widget, QCheckBox) else widget.value()
                  for key, widget in self.controls.items()}
        return Parameters(**values)

    def change_operation(self):
        key = self.operation.currentData()
        _, fields, explanation, formula, source = OPERATIONS[key]
        for name, widget in self.controls.items():
            widget.setVisible(name in fields)
            self.control_labels[name].setVisible(name in fields)
        if key != self.last_operation:
            self.controls['kernel'].setValue(3 if key == 'canny' else 5 if key in
                ('erode', 'dilate', 'opening', 'closing') else 15)
            self.last_operation = key
        self.explanation.setText(explanation)
        self.formula.setText(formula)
        self.source.setText(source)
        if key in ('crop', 'gaussian', 'mosaic', 'feather'):
            self.region_hint.setText('Kéo chuột trên ảnh gốc để chọn vùng. Chưa chọn: xử lý toàn ảnh.')
        else:
            self.region_hint.setText('Phép này áp dụng trên toàn ảnh gốc; vùng chọn không được dùng.')
        self.process_image()

    def schedule_processing(self, *_):
        self.timer.start()

    def process_image(self):
        self.timer.stop()
        if self.original is None:
            return
        key = self.operation.currentData()
        try:
            start = perf_counter()
            result = apply_operation(self.original, key, self.parameters(), self.roi)
            elapsed = (perf_counter() - start) * 1000
        except (ValueError, cv2.error) as error:
            self.result = None
            self.output_canvas.clear_image()
            self.output_info.setText('Tham số chưa hợp lệ — chưa có kết quả để lưu.')
            self.statusBar().showMessage(str(error))
            return
        self.result = result
        self.output_canvas.set_image(result)
        h, w = result.shape[:2]
        channels = '1 kênh' if result.ndim == 2 else '3 kênh'
        self.output_info.setText(f'{w} × {h} px · {channels} · {elapsed:.1f} ms')
        self.statusBar().showMessage(f'{self.current_file}   |   {OPERATIONS[key][0]}   |   {elapsed:.1f} ms (thời gian xử lý ảnh)')

    def save(self, comparison=False):
        self.process_image()
        if self.result is None:
            QMessageBox.information(self, 'Chưa có kết quả', 'Hãy kiểm tra lại tham số xử lý.')
            return
        folder = Path(__file__).resolve().parent / 'outputs'
        folder.mkdir(exist_ok=True)
        name = 'doi_chieu' if comparison else 'ket_qua'
        default = folder / f'{name}_{self.operation.currentData()}.png'
        path, _ = QFileDialog.getSaveFileName(self, 'Lưu ảnh', str(default),
                                             'PNG (*.png);;JPEG (*.jpg);;BMP (*.bmp)')
        if path:
            if not Path(path).suffix:
                path += '.png'
            try:
                image = comparison_image(self.original, self.result) if comparison else self.result
                write_image(path, image)
                self.statusBar().showMessage(f'Đã lưu: {path}')
            except (OSError, ValueError, cv2.error) as error:
                QMessageBox.warning(self, 'Không lưu được ảnh', str(error))

    def save_result(self):
        self.save()

    def save_comparison(self):
        self.save(comparison=True)


STYLE = '''
QWidget { background: #142033; color: #e5edf7; font-family: "Segoe UI"; font-size: 13px; }
QLabel#title { font-size: 24px; font-weight: 700; color: #f1f5f9; }
QLabel#section { color: #5eead4; font-size: 12px; font-weight: 700; }
QLabel#muted { color: #a8b8ce; font-size: 12px; }
QLabel#formula { background: #1e3149; color: #a7f3d0; padding: 12px; border-radius: 6px; }
QFrame#preview { background: #18273c; border: 1px solid #2b405a; border-radius: 10px; }
QPushButton { background: #263b55; border: 1px solid #3b526d; border-radius: 6px; padding: 9px 12px; }
QPushButton:hover { background: #35516e; }
QPushButton#primary { background: #0f766e; border-color: #14b8a6; }
QPushButton#primary:hover { background: #0d9488; }
QComboBox, QSpinBox, QDoubleSpinBox { background: #0e1929; border: 1px solid #3b526d; border-radius: 5px; padding: 7px; }
QComboBox QAbstractItemView { background: #1e3149; selection-background-color: #0f766e; }
QCheckBox { padding: 5px; }
QSplitter::handle { background: #142033; width: 10px; }
QStatusBar { color: #a8b8ce; }
QScrollBar:vertical { background: #142033; width: 8px; }
QScrollBar::handle:vertical { background: #3b526d; border-radius: 4px; min-height: 20px; }
'''


def main():
    application = QApplication(sys.argv)
    application.setStyle('Fusion')
    application.setStyleSheet(STYLE)
    window = DemoWindow()
    window.show()
    return application.exec()


if __name__ == '__main__':
    raise SystemExit(main())
