"""
Potential To-Do:

- Add popup when materials aren't specified?
- Add loading bar when running the diffusion?
    - Automatically open image when done?
"""

import math
import sys
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QPushButton, QLineEdit,
    QVBoxLayout, QHBoxLayout, QGridLayout, QGroupBox, QFrame, QSpinBox,
    QSizePolicy, QStyle, QSlider, QScrollArea, QButtonGroup, QCheckBox,
    QRadioButton
)
from PyQt5.QtCore import Qt, QRect, QPointF
from PyQt5.QtGui import QPainter, QColor, QPen, QBrush, QPainterPath, QPolygonF, QDoubleValidator
from diffusion import solve_diffusion, import_problem_txt, export_problem_txt, solve_diffusion_from_deck
import numpy as np

class SnapSlider(QSlider):
    """
    Slider that snaps to nearest int when you click on it.
    """
    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            val = QStyle.sliderValueFromPosition(
                self.minimum(), self.maximum(),
                event.pos().x(), self.width()
            )
            self.setValue(val)
        super().mousePressEvent(event)

class PatternBox(QPushButton):
    """
    Material pattern buttons
    """

    def __init__(self, pattern_type):
        super().__init__()
        self.pattern_type = pattern_type
        self.setFixedSize(22, 22)
        self.update_style(False)

    def update_style(self, selected):
        border = "3px solid black" if selected else "2px solid lightgray"
        self.setStyleSheet(f"background-color: white; border: {border}; border-radius: 4px;")

    def paintEvent(self, event):
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        pen = QPen(QColor("black"))
        pen.setWidth(1)
        painter.setPen(pen)

        # draw patterns
        if self.pattern_type == "none":
            pass
        elif self.pattern_type == "crosshatch":
            for i in range(5, 21, 6):
                painter.drawLine(2, i, 20, i)
                painter.drawLine(i, 2, i, 20)
        elif self.pattern_type == "diagonal_right":
            for offset in range(-20, 20, 6):
                painter.drawLine(
                    max(0, offset),
                    max(0, -offset),
                    min(22, 22 + offset),
                    min(22, 22 - offset)
                )
        elif self.pattern_type == "brick":
            # horizontal splits at 1/3rds
            y1 = 7
            y2 = 14

            painter.drawLine(0, y1, 22, y1)
            painter.drawLine(0, y2, 22, y2)

            # top/bottom row vertical
            painter.drawLine(11, 0, 11, y1)
            painter.drawLine(11, y2, 11, 22)

            # middle row vertical
            painter.drawLine(6, y1, 6, y2)
            painter.drawLine(17, y1, 17, y2)


class ShapeBox(QPushButton):

    """
    Source shape buttons
    """

    def __init__(self, shape_type):
        super().__init__()
        self.shape_type = shape_type
        self.setFixedSize(22, 22)
        self.update_style(False)

    def update_style(self, selected):
        border = "3px solid black" if selected else "2px solid lightgray"
        self.setStyleSheet(f"background-color: white; border: {border}; border-radius: 4px;")

    def paintEvent(self, event):
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        pen = QPen(QColor("black"))
        pen.setWidth(1)
        painter.setPen(pen)
        painter.setBrush(QColor("#d3d3d3"))

        # draw shapes
        if self.shape_type == "circle":
            painter.drawEllipse(5, 5, 12, 12)
        elif self.shape_type == "square":
            painter.drawRect(5, 5, 12, 12)
        elif self.shape_type == "triangle":
            points = [
                QPointF(11, 5),
                QPointF(17, 17),
                QPointF(5, 17)
            ]
            painter.drawPolygon(QPolygonF(points))
        elif self.shape_type == "star": # plz never manually draw a star again
            points = [
                QPointF(11, 5),
                QPointF(13.5, 10),
                QPointF(18, 10),
                QPointF(14, 13),
                QPointF(15.5, 18),
                QPointF(11, 15),
                QPointF(6.5, 18),
                QPointF(8, 13),
                QPointF(4, 10),
                QPointF(8.5, 10),
            ]
            painter.drawPolygon(QPolygonF(points))


class CollapsibleEntry(QWidget):
    """
    An entry with an editable name and expandable section (material/source sections)
    """

    def __init__(self, name="Item", content_widget=None, delete_callback=None, edit_callback=None):
        super().__init__()
        self.delete_callback = delete_callback
        self.edit_callback = edit_callback

        # header (anchored elements)
        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(6)

        self.name_edit = QLineEdit(name)

        # droptown toggle (anchored beside text)
        self.toggle_button = QPushButton("▼")
        self.toggle_button.setFixedWidth(30)
        self.toggle_button.setCheckable(True)

        # edit button
        self.edit_button = QPushButton("🖊")
        self.edit_button.setFixedWidth(30)
        self.edit_button.setCheckable(True)

        # delete button
        self.delete_button = QPushButton("X")
        self.delete_button.setFixedWidth(30)
        self.delete_button.setStyleSheet("color: red;")
        self.delete_button.clicked.connect(self.on_delete)

        header.addWidget(self.name_edit)
        header.addWidget(self.toggle_button)
        header.addWidget(self.edit_button)
        header.addWidget(self.delete_button)
        header.addStretch(1)

        # collapsable area
        self.content_frame = QFrame()
        self.content_frame.setStyleSheet("""
            QFrame {
                background-color: #f5f5f5;
                border: none;
            }
        """)
        if content_widget:
            inner_layout = QVBoxLayout(self.content_frame)
            inner_layout.setContentsMargins(10, 5, 10, 5)
            inner_layout.addWidget(content_widget)
        self.content_frame.setVisible(False)

        # overall layout
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(header)
        layout.addWidget(self.content_frame)

        self.toggle_button.clicked.connect(self.toggle_content)
        self.edit_button.clicked.connect(self.on_edit)

    def toggle_content(self):
        expanded = self.toggle_button.isChecked()
        if expanded:
            self.toggle_button.setText("▲")
        else:
            self.toggle_button.setText("▼")
        self.content_frame.setVisible(expanded)

    def on_edit(self):
        if self.edit_callback:
            self.edit_callback(self)

    def on_delete(self):
        if self.delete_callback:
            self.delete_callback(self)

    def set_edit_active(self, active):
        self.edit_button.setChecked(active)
        if active:
            self.edit_button.setStyleSheet("background-color: lightblue;")
        else:
            self.edit_button.setStyleSheet("")


class ColorBox(QPushButton):

    """
    Material/source color buttons
    """

    def __init__(self, color):
        super().__init__()
        self.color = color
        self.setFixedSize(22, 22)
        self.setStyleSheet(f"background-color: {color}; border: 2px solid lightgray; border-radius: 4px;")

    def set_selected(self, selected):
        border = "3px solid black" if selected else "2px solid lightgray"
        self.setStyleSheet(f"background-color: {self.color}; border: {border}; border-radius: 4px;")


class MaterialPanel(QWidget):
    def __init__(self, initial_color_idx=0, initial_pattern_idx=0, color_change_callback=None):
        super().__init__()
        self.color_change_callback = color_change_callback
        layout = QVBoxLayout(self)
        layout.setContentsMargins(5, 5, 5, 5)

        # number validation: only allow > 0
        validator = QDoubleValidator(0.00001, 1e9, 6)
        validator.setNotation(QDoubleValidator.StandardNotation)

        box_width = 80

        # cross section inputs
        row1 = QHBoxLayout()
        row1.addWidget(QLabel("Σa:"))

        self.sigma_a_input = QLineEdit()
        self.sigma_a_input.setValidator(validator)
        self.sigma_a_input.setFixedWidth(box_width)
        self.sigma_a_input.setText("0.1")
        row1.addWidget(self.sigma_a_input)

        row1.addWidget(QLabel("Σs:"))

        self.sigma_s_input = QLineEdit()
        self.sigma_s_input.setValidator(validator)
        self.sigma_s_input.setFixedWidth(box_width)
        self.sigma_s_input.setText("0.9")
        row1.addWidget(self.sigma_s_input)

        layout.addLayout(row1)

        # color
        row2 = QHBoxLayout()
        row2.addWidget(QLabel("Color:"))
        self.color_buttons = []
        self.colors = [
            "#2E8B57",  # Forest Green
            "#4682B4",  # Steel Blue
            "#708090",  # Slate Gray
            "#5D3FD3",  # Deep Plum
            "#B7410E",  # Rust Red
            "#FF9FB2"   # Cotton Candy
        ]
        for i, color in enumerate(self.colors):
            btn = ColorBox(color)
            btn.clicked.connect(lambda _, b=btn: self.select_color(b))
            self.color_buttons.append(btn)
            row2.addWidget(btn)
        layout.addLayout(row2)

        # pattern
        row3 = QHBoxLayout()
        row3.addWidget(QLabel("Pattern:"))
        self.pattern_buttons = []
        self.patterns = ["none", "diagonal_right", "crosshatch", "brick"]
        for i, pattern in enumerate(self.patterns):
            btn = PatternBox(pattern)
            btn.clicked.connect(lambda _, b=btn: self.select_pattern(b))
            self.pattern_buttons.append(btn)
            row3.addWidget(btn)
        layout.addLayout(row3)

        # initial values
        if 0 <= initial_color_idx < len(self.color_buttons):
            self.select_color(self.color_buttons[initial_color_idx])
        if 0 <= initial_pattern_idx < len(self.pattern_buttons):
            self.select_pattern(self.pattern_buttons[initial_pattern_idx])

    def select_color(self, selected_button):
        for btn in self.color_buttons:
            btn.set_selected(btn == selected_button)
        # Notify that color changed
        if self.color_change_callback:
            self.color_change_callback()

    def select_pattern(self, selected_button):
        for btn in self.pattern_buttons:
            btn.update_style(btn == selected_button)
        if self.color_change_callback:
            self.color_change_callback()

    def get_selected_color_index(self):
        for i, btn in enumerate(self.color_buttons):
            if btn.styleSheet().find("3px solid black") != -1:
                return i
        return 0

    def get_selected_color(self):
        idx = self.get_selected_color_index()
        return self.colors[idx]

    def get_selected_pattern_index(self):
        for i, btn in enumerate(self.pattern_buttons):
            if btn.styleSheet().find("3px solid black") != -1:
                return i
        return 0

    def get_selected_pattern(self):
        idx = self.get_selected_pattern_index()
        return self.patterns[idx]


class SourcePanel(QWidget):
    def __init__(self, initial_color_idx=0, initial_shape_idx=0, color_change_callback=None):
        super().__init__()
        self.color_change_callback = color_change_callback
        layout = QVBoxLayout(self)
        layout.setContentsMargins(5, 5, 5, 5)

        validator = QDoubleValidator(0.00001, 1e9, 6)
        validator.setNotation(QDoubleValidator.StandardNotation)

        box_width = 60

        # source strength
        row1 = QHBoxLayout()
        row1.addWidget(QLabel("Strength:"))

        self.str_input = QLineEdit()
        self.str_input.setValidator(validator)
        self.str_input.setFixedWidth(box_width)
        self.str_input.setText("1.0")
        row1.addWidget(self.str_input)

        layout.addLayout(row1)

        # color
        row2 = QHBoxLayout()
        row2.addWidget(QLabel("Color:"))
        self.color_buttons = []
        self.colors = [
            "#FF4500",  # Red
            "#FFA500",  # Orange
            "#FFE700",  # Yellow
            "#7CFC00",  # Bright Green
            "#00BFFF",  # Light Blue
            "#FF00FF"   # Magenta
        ]
        for i, color in enumerate(self.colors):
            btn = ColorBox(color)
            btn.clicked.connect(lambda _, b=btn: self.select_color(b))
            self.color_buttons.append(btn)
            row2.addWidget(btn)
        layout.addLayout(row2)

        # shape
        row3 = QHBoxLayout()
        row3.addWidget(QLabel("Shape:"))
        self.shape_buttons = []
        self.shapes = ["circle", "square", "triangle", "star"]
        for i, shape in enumerate(self.shapes):
            btn = ShapeBox(shape)
            btn.clicked.connect(lambda _, b=btn: self.select_shape(b))
            self.shape_buttons.append(btn)
            row3.addWidget(btn)
        layout.addLayout(row3)

        if 0 <= initial_color_idx < len(self.color_buttons):
            self.select_color(self.color_buttons[initial_color_idx])
        if 0 <= initial_shape_idx < len(self.shape_buttons):
            self.select_shape(self.shape_buttons[initial_shape_idx])

    def select_color(self, selected_button):
        for btn in self.color_buttons:
            btn.set_selected(btn == selected_button)
        if self.color_change_callback:
            self.color_change_callback()

    def select_shape(self, selected_button):
        for btn in self.shape_buttons:
            btn.update_style(btn == selected_button)
        if self.color_change_callback:
            self.color_change_callback()

    def get_selected_color_index(self):
        for i, btn in enumerate(self.color_buttons):
            if btn.styleSheet().find("3px solid black") != -1:
                return i
        return 0

    def get_selected_color(self):
        idx = self.get_selected_color_index()
        return self.colors[idx]

    def get_selected_shape_index(self):
        for i, btn in enumerate(self.shape_buttons):
            if btn.styleSheet().find("3px solid black") != -1:
                return i
        return 0

    def get_selected_shape(self):
        idx = self.get_selected_shape_index()
        return self.shapes[idx]


class ScrollableList(QWidget):
    def __init__(self, title, entry_type, grid_canvas=None, other_list=None):
        super().__init__()
        self.entry_type = entry_type
        self.entries = []
        self.grid_canvas = grid_canvas
        self.active_paint_entry = None
        self.other_list = other_list  # Reference to the other ScrollableList (for button de-selection)

        main_layout = QVBoxLayout(self)
        header = QHBoxLayout()
        header.addWidget(QLabel(f"<b>{title}</b>"))
        add_btn = QPushButton(f"Add {entry_type}")
        header.addWidget(add_btn)
        main_layout.addLayout(header)

        # scroll area (no horizontal)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)

        self.content = QWidget()
        self.vbox = QVBoxLayout(self.content)
        self.vbox.setContentsMargins(8, 8, 8, 8)
        self.vbox.setSpacing(4)
        self.vbox.addStretch()

        self.scroll.setWidget(self.content)
        main_layout.addWidget(self.scroll)

        add_btn.clicked.connect(self.add_entry)

    def get_used_combinations(self):
        """
        Get all color/pattern or color/shape combinations currently in use
        """
        used = set()
        for entry in self.entries:
            panel = entry.content_frame.layout().itemAt(0).widget()
            if self.entry_type == "Material" and isinstance(panel, MaterialPanel):
                color_idx = panel.get_selected_color_index()
                pattern_idx = panel.get_selected_pattern_index()
                used.add((color_idx, pattern_idx))
            elif self.entry_type == "Source" and isinstance(panel, SourcePanel):
                color_idx = panel.get_selected_color_index()
                shape_idx = panel.get_selected_shape_index()
                used.add((color_idx, shape_idx))
        return used

    def find_unused_combination(self):
        """
        Find an unused color/pattern or color/shape combination
        when a new material/source is generated
        """
        used = self.get_used_combinations()
        max_secondary = 4
        for color_idx in range(6):
            for secondary_idx in range(max_secondary):
                if (color_idx, secondary_idx) not in used:
                    return color_idx, secondary_idx
        # All combinations used, return first as backup
        return 0, 0

    def add_entry(self):
        if self.entry_type == "Material":
            color_idx, pattern_idx = self.find_unused_combination()
            content = MaterialPanel(
                color_idx,
                pattern_idx,
                color_change_callback=lambda: self.on_content_changed()
            )
        else:  # source
            color_idx, shape_idx = self.find_unused_combination()
            content = SourcePanel(
                color_idx,
                shape_idx,
                color_change_callback=lambda: self.on_content_changed()
            )

        entry = CollapsibleEntry(
            f"{self.entry_type} {len(self.entries) + 1}",
            content,
            delete_callback=self.delete_entry,
            edit_callback=self.on_edit_clicked
        )
        entry.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.vbox.insertWidget(self.vbox.count() - 1, entry)
        self.entries.append(entry)

    def delete_entry(self, entry):

        if entry in self.entries:
            # If this was the active paint entry, deactivate it
            if entry == self.active_paint_entry:
                self.active_paint_entry = None
                if self.grid_canvas:
                    self.grid_canvas.set_paint_item(None, self.entry_type)

            # Clear all cells painted with this item
            if self.grid_canvas:
                panel = entry.content_frame.layout().itemAt(0).widget()
                if isinstance(panel, (MaterialPanel, SourcePanel)):
                    self.grid_canvas.clear_item(panel, self.entry_type)

            self.entries.remove(entry)
            self.vbox.removeWidget(entry)
            entry.deleteLater()

    def set_other_list(self, other_list):
        self.other_list = other_list

    def on_edit_clicked(self, entry):

        """
        Toggle edit buttons so only one is on at a time
        """
        if self.active_paint_entry == entry:
            # deactivate current entry
            self.active_paint_entry = None
            entry.set_edit_active(False)
            if self.grid_canvas:
                self.grid_canvas.set_paint_item(None, self.entry_type)
        else:
            # deactivate previous entry in THIS list
            if self.active_paint_entry:
                self.active_paint_entry.set_edit_active(False)

            # deactivate any active entry in the OTHER list
            if self.other_list and self.other_list.active_paint_entry:
                self.other_list.active_paint_entry.set_edit_active(False)
                self.other_list.active_paint_entry = None

            # activate new entry
            self.active_paint_entry = entry
            entry.set_edit_active(True)

            # get the panel to pass to grid
            if self.grid_canvas:
                panel = entry.content_frame.layout().itemAt(0).widget()
                if isinstance(panel, (MaterialPanel, SourcePanel)):
                    self.grid_canvas.set_paint_item(panel, self.entry_type)

    def on_content_changed(self):

        """
        Redraw grid when something changes
        """
        if self.grid_canvas:
            self.grid_canvas.update()


class GridCanvas(QWidget):

    def __init__(self):
        super().__init__()
        self.macro_x = 5
        self.macro_y = 5
        self.setMinimumSize(400, 400)
        self.setMouseTracking(True)

        # assign materials/sources to cells
        self.cell_materials = {}
        self.cell_sources = {}

        # paint mode
        self.paint_item = None
        self.paint_type = None  # material or source
        self.is_painting = False
        self.is_erasing = False

        # bc buttons (vacuum/reflective)
        self.bc_left = "vacuum"
        self.bc_right = "vacuum"
        self.bc_top = "vacuum"
        self.bc_bottom = "vacuum"

    def set_grid_params(self, macro_x, macro_y):

        self.macro_x = macro_x
        self.macro_y = macro_y

        # clear items outside new bounds if needed
        keys_to_remove = [k for k in self.cell_materials.keys()
                         if k[0] >= macro_x or k[1] >= macro_y]
        for k in keys_to_remove:
            del self.cell_materials[k]
        keys_to_remove = [k for k in self.cell_sources.keys()
                         if k[0] >= macro_x or k[1] >= macro_y]
        for k in keys_to_remove:
            del self.cell_sources[k]
        self.update()

    def set_paint_item(self, item_panel, item_type):
        self.paint_item = item_panel
        self.paint_type = item_type

    def clear_item(self, item_panel, item_type):
        if item_type == "Material":
            cells_to_remove = [cell for cell, mat in self.cell_materials.items()
                              if mat == item_panel]
            for cell in cells_to_remove:
                del self.cell_materials[cell]
        else:  # Source
            cells_to_remove = [cell for cell, src in self.cell_sources.items()
                              if src == item_panel]
            for cell in cells_to_remove:
                del self.cell_sources[cell]
        self.update()

    def get_cell_from_pos(self, pos):
        margin = 60
        available_width = self.width() - 2 * margin
        available_height = self.height() - 2 * margin

        max_cell_size = min(available_width / self.macro_x, available_height / self.macro_y)

        grid_width = max_cell_size * self.macro_x
        grid_height = max_cell_size * self.macro_y

        start_x = margin + (available_width - grid_width) / 2
        start_y = margin + (available_height - grid_height) / 2

        # Check if inside grid
        rel_x = pos.x() - start_x
        rel_y = pos.y() - start_y

        if rel_x < 0 or rel_x >= grid_width or rel_y < 0 or rel_y >= grid_height:
            return None

        # Calculate cell indices
        i = int(rel_x / max_cell_size)
        j = int(rel_y / max_cell_size)

        if 0 <= i < self.macro_x and 0 <= j < self.macro_y:
            return (i, j)
        return None

    def get_bc_button_from_pos(self, pos):
        margin = 60
        available_width = self.width() - 2 * margin
        available_height = self.height() - 2 * margin

        max_cell_size = min(available_width / self.macro_x, available_height / self.macro_y)
        grid_width = max_cell_size * self.macro_x
        grid_height = max_cell_size * self.macro_y

        start_x = margin + (available_width - grid_width) / 2
        start_y = margin + (available_height - grid_height) / 2

        button_margin = 0
        button_size = 40

        left_x = start_x - button_margin - button_size
        left_y = start_y
        if (left_x <= pos.x() <= left_x + button_size and
            left_y <= pos.y() <= left_y + grid_height):
            return "left"

        right_x = start_x + grid_width + button_margin
        right_y = start_y
        if (right_x <= pos.x() <= right_x + button_size and
            right_y <= pos.y() <= right_y + grid_height):
            return "right"

        top_x = start_x
        top_y = start_y - button_margin - button_size
        if (top_x <= pos.x() <= top_x + grid_width and
            top_y <= pos.y() <= top_y + button_size):
            return "top"

        bottom_x = start_x
        bottom_y = start_y + grid_height + button_margin
        if (bottom_x <= pos.x() <= bottom_x + grid_width and
            bottom_y <= pos.y() <= bottom_y + button_size):
            return "bottom"

        return None

    def mousePressEvent(self, event):

        bc_button = self.get_bc_button_from_pos(event.pos())
        if bc_button:
            # toggle bc on click
            if bc_button == "left":
                self.bc_left = "reflective" if self.bc_left == "vacuum" else "vacuum"
            elif bc_button == "right":
                self.bc_right = "reflective" if self.bc_right == "vacuum" else "vacuum"
            elif bc_button == "top":
                self.bc_top = "reflective" if self.bc_top == "vacuum" else "vacuum"
            elif bc_button == "bottom":
                self.bc_bottom = "reflective" if self.bc_bottom == "vacuum" else "vacuum"
            self.update()
            return

        cell = self.get_cell_from_pos(event.pos())
        if not cell:
            return

        # paint/erase
        if event.button() == Qt.LeftButton and self.paint_item:
            self.is_painting = True
            if self.paint_type == "Material":
                self.cell_materials[cell] = self.paint_item
            else:  # source
                self.cell_sources[cell] = self.paint_item
            self.update()
        elif event.button() == Qt.RightButton:
            self.is_erasing = True
            if cell in self.cell_materials:
                del self.cell_materials[cell]
            if cell in self.cell_sources:
                del self.cell_sources[cell]
            self.update()

    def mouseMoveEvent(self, event):

        """
        Keep painting/erasing when mouse is dragged
        """
        cell = self.get_cell_from_pos(event.pos())
        if not cell:
            return

        if self.is_painting and self.paint_item:
            if self.paint_type == "Material":
                self.cell_materials[cell] = self.paint_item
            else:  # source
                self.cell_sources[cell] = self.paint_item
            self.update()
        elif self.is_erasing:
            if cell in self.cell_materials:
                del self.cell_materials[cell]
            if cell in self.cell_sources:
                del self.cell_sources[cell]
            self.update()

    def mouseReleaseEvent(self, event):

        """
        Stop painting/erasing when mouse is released
        """
        if event.button() == Qt.LeftButton:
            self.is_painting = False
        elif event.button() == Qt.RightButton:
            self.is_erasing = False

    def draw_pattern(self, painter, pattern_type, x, y, size):

        pen = QPen(QColor("black"))
        pen.setWidth(2)
        painter.setPen(pen)

        if pattern_type == "none":
            pass
        elif pattern_type == "crosshatch":
            spacing = size / 3
            for i in range(1, 3):
                pos = i * spacing
                painter.drawLine(int(x), int(y + pos), int(x + size), int(y + pos))
                painter.drawLine(int(x + pos), int(y), int(x + pos), int(y + size))
        elif pattern_type == "diagonal_right":
            spacing = size / 3
            for i in range(-3, 4):
                offset = i * spacing
                x1 = max(x, x + offset)
                y1 = max(y, y - offset)
                x2 = min(x + size, x + size + offset)
                y2 = min(y + size, y + size - offset)
                if x1 < x2 and y1 < y2:
                    painter.drawLine(int(x1), int(y1), int(x2), int(y2))
        elif pattern_type == "brick":
            W = size
            H = size

            y1 = y + H * 0.25
            y2 = y + H * 0.50
            y3 = y + H * 0.75

            painter.drawLine(int(x), int(y1), int(x + W), int(y1))
            painter.drawLine(int(x), int(y2), int(x + W), int(y2))
            painter.drawLine(int(x), int(y3), int(x + W), int(y3))

            mid_x = x + W * 0.50
            x25 = x + W * 0.25
            x75 = x + W * 0.75

            painter.drawLine(int(mid_x), int(y), int(mid_x), int(y1))

            painter.drawLine(int(x25), int(y1), int(x25), int(y2))
            painter.drawLine(int(x75), int(y1), int(x75), int(y2))

            painter.drawLine(int(mid_x), int(y2), int(mid_x), int(y3))

            painter.drawLine(int(x25), int(y3), int(x25), int(y + H))
            painter.drawLine(int(x75), int(y3), int(x75), int(y + H))

    def draw_source_shape(self, painter, shape_type, x, y, size, color):

        shape_size = size * 0.6
        margin = (size - shape_size) / 2

        painter.setBrush(QBrush(QColor(color)))
        pen = QPen(QColor("black"))
        pen.setWidth(3)
        painter.setPen(pen)

        if shape_type == "circle":
            painter.drawEllipse(int(x + margin), int(y + margin),
                              int(shape_size), int(shape_size))
        elif shape_type == "square":
            painter.drawRect(int(x + margin), int(y + margin),
                           int(shape_size), int(shape_size))
        elif shape_type == "triangle":
            center_x = x + size / 2
            top_y = y + margin
            bottom_y = y + size - margin
            left_x = x + margin
            right_x = x + size - margin

            points = [
                QPointF(center_x, top_y),
                QPointF(right_x, bottom_y),
                QPointF(left_x, bottom_y)
            ]
            painter.drawPolygon(QPolygonF(points))
        elif shape_type == "star":

            cx = x + size / 2
            cy = y + size / 2
            outer_r = (size / 1.8) - margin  # outer radius (points)
            inner_r = outer_r * 0.45  # inner radius (inner corners)

            points = []
            for i in range(10):
                angle_deg = -90 + i * 36  # start at top, 36 degrees between points
                angle = math.radians(angle_deg)

                # alternate between outer and inner radius
                r = outer_r if i % 2 == 0 else inner_r

                px = cx + r * math.cos(angle)
                py = cy + r * math.sin(angle)
                points.append(QPointF(px, py))

            painter.drawPolygon(QPolygonF(points))

    def draw_bc_button(self, painter, x, y, w, h, bc_type):

        # set color based on BC type
        if bc_type == "vacuum":
            bg_color = QColor("#d3d3d3")  # Light gray
            text = "V"
        else:  # reflective
            bg_color = QColor("#87CEEB")  # Sky blue
            text = "R"

        # background
        painter.setBrush(QBrush(bg_color))
        pen = QPen(QColor("black"))
        pen.setWidth(3)
        painter.setPen(pen)
        painter.drawRect(int(x), int(y), int(w), int(h))

        # text
        painter.setPen(QPen(QColor("black")))
        painter.setFont(painter.font())
        font = painter.font()
        font.setPointSize(14)
        font.setBold(True)
        painter.setFont(font)
        painter.drawText(int(x), int(y), int(w), int(h),
                        Qt.AlignCenter, text)

    def paintEvent(self, event):

        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        # grid dimensions w/ margins
        margin = 60
        available_width = self.width() - 2 * margin
        available_height = self.height() - 2 * margin

        # cells must be square and fit margins
        max_cell_size = min(available_width / self.macro_x, available_height / self.macro_y)

        grid_width = max_cell_size * self.macro_x
        grid_height = max_cell_size * self.macro_y

        # center grid
        start_x = margin + (available_width - grid_width) / 2
        start_y = margin + (available_height - grid_height) / 2

        # draw material cells (color then pattern)
        for (i, j), material in self.cell_materials.items():
            if i < self.macro_x and j < self.macro_y:
                cell_x = start_x + i * max_cell_size
                cell_y = start_y + j * max_cell_size

                color = QColor(material.get_selected_color())
                painter.fillRect(
                    int(cell_x), int(cell_y),
                    int(max_cell_size), int(max_cell_size),
                    color
                )

                pattern = material.get_selected_pattern()
                self.draw_pattern(painter, pattern, cell_x, cell_y, max_cell_size)

        # draw sources on top of material cells
        for (i, j), source in self.cell_sources.items():
            if i < self.macro_x and j < self.macro_y:
                cell_x = start_x + i * max_cell_size
                cell_y = start_y + j * max_cell_size

                shape = source.get_selected_shape()
                color = source.get_selected_color()
                self.draw_source_shape(painter, shape, cell_x, cell_y, max_cell_size, color)

        # draw BC buttons
        button_margin = 0
        button_size = 40

        left_x = start_x - button_margin - button_size
        left_y = start_y
        left_w = button_size
        left_h = grid_height
        self.draw_bc_button(painter, left_x, left_y, left_w, left_h, self.bc_left)

        right_x = start_x + grid_width + button_margin
        right_y = start_y
        right_w = button_size
        right_h = grid_height
        self.draw_bc_button(painter, right_x, right_y, right_w, right_h, self.bc_right)

        top_x = start_x
        top_y = start_y - button_margin - button_size
        top_w = grid_width
        top_h = button_size
        self.draw_bc_button(painter, top_x, top_y, top_w, top_h, self.bc_top)

        bottom_x = start_x
        bottom_y = start_y + grid_height + button_margin
        bottom_w = grid_width
        bottom_h = button_size
        self.draw_bc_button(painter, bottom_x, bottom_y, bottom_w, bottom_h, self.bc_bottom)

        # draw macro grid (thick lines)
        pen = QPen(QColor("black"))
        pen.setWidth(3)
        painter.setPen(pen)

        # vertical lines
        for i in range(self.macro_x + 1):
            x = start_x + i * max_cell_size
            painter.drawLine(int(x), int(start_y), int(x), int(start_y + grid_height))

        # horizontal lines
        for i in range(self.macro_y + 1):
            y = start_y + i * max_cell_size
            painter.drawLine(int(start_x), int(y), int(start_x + grid_width), int(y))


class DiffusionApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("2D Diffusion Application")
        self.resize(1200, 800)

        container = QWidget()
        self.setCentralWidget(container)
        main_layout = QGridLayout(container)

        # main canvas
        self.grid_canvas = GridCanvas()

        # panels
        main_layout.addWidget(self.create_file_options_panel(), 0, 0)
        main_layout.addWidget(self.create_grid_options_panel(), 0, 1)
        main_layout.addWidget(self.create_materials_sources_panel(), 1, 0)
        main_layout.addWidget(self.grid_canvas, 1, 1)

        # stretch ratios
        main_layout.setRowStretch(0, 1)
        main_layout.setRowStretch(1, 4)
        main_layout.setColumnStretch(0, 1)
        main_layout.setColumnStretch(1, 3)

    def create_materials_sources_panel(self):
        group = QGroupBox("Materials and Sources")
        layout = QVBoxLayout()

        self.materials_list = ScrollableList("Materials", "Material", self.grid_canvas)
        self.sources_list = ScrollableList("Sources", "Source", self.grid_canvas)

        # link lists
        self.materials_list.set_other_list(self.sources_list)
        self.sources_list.set_other_list(self.materials_list)

        layout.addWidget(self.materials_list)
        layout.addWidget(self.sources_list)
        group.setLayout(layout)
        return group

    def build_grid_arrays(self):

        ny = self.macro_y_spin.value()
        nx = self.macro_x_spin.value()

        material_grid = np.zeros((ny, nx), dtype=int)
        source_grid = np.zeros((ny, nx), dtype=int)

        # get material indices
        for (i, j), mat_panel in self.grid_canvas.cell_materials.items():
            mat_idx = self.find_material_index(mat_panel)
            material_grid[j, i] = mat_idx

        # get source indices
        for (i, j), src_panel in self.grid_canvas.cell_sources.items():
            src_idx = self.find_source_index(src_panel)
            source_grid[j, i] = src_idx

        return material_grid, source_grid

    def find_material_index(self, panel):
        for idx, entry in enumerate(self.materials_list.entries, start=1):
            entry_panel = entry.content_frame.layout().itemAt(0).widget()
            if entry_panel == panel:
                return idx
        return 0

    def find_source_index(self, panel):
        for idx, entry in enumerate(self.sources_list.entries, start=1):
            entry_panel = entry.content_frame.layout().itemAt(0).widget()
            if entry_panel == panel:
                return idx
        return 0

    def get_materials_list(self):
        materials = []

        for idx, entry in enumerate(self.materials_list.entries, start=1):
            panel = entry.content_frame.layout().itemAt(0).widget()
            if isinstance(panel, MaterialPanel):
                materials.append({
                    'name': entry.name_edit.text(),
                    'index': idx,
                    'sigma_a': float(panel.sigma_a_input.text()),
                    'sigma_s': float(panel.sigma_s_input.text()),
                    'color': panel.get_selected_color_index(),
                    'pattern': panel.get_selected_pattern_index()
                })
        return materials

    def get_sources_list(self):
        sources = []

        for idx, entry in enumerate(self.sources_list.entries, start=1):
            panel = entry.content_frame.layout().itemAt(0).widget()
            if isinstance(panel, SourcePanel):
                sources.append({
                    'name': entry.name_edit.text(),
                    'index': idx,
                    'strength': float(panel.str_input.text()),
                    'color': panel.get_selected_color_index(),
                    'shape': panel.get_selected_shape_index()
                })
        return sources

    def export_setup(self):
        from PyQt5.QtWidgets import QFileDialog

        # open file dialog
        filename, _ = QFileDialog.getSaveFileName(
            self,
            "Export Setup",
            "",
            "Text Files (*.txt);;All Files (*)"
        )

        if not filename:
            return  # user cancelled

        # gather parameters
        materials = self.get_materials_list()
        sources = self.get_sources_list()
        material_grid, source_grid = self.build_grid_arrays()

        grid_width = float(self.gw.text())
        grid_height = float(self.gh.text())
        microcells = self.micro_spin.value()

        bc_map = {'vacuum': 1, 'reflective': 2}
        bc_left = bc_map[self.grid_canvas.bc_left]
        bc_right = bc_map[self.grid_canvas.bc_right]
        bc_bottom = bc_map[self.grid_canvas.bc_bottom]
        bc_top = bc_map[self.grid_canvas.bc_top]

        # export using diffusion.py function
        export_problem_txt(
            filename,
            materials, material_grid,
            sources, source_grid,
            grid_width, grid_height, microcells,
            bc_left, bc_right, bc_bottom, bc_top
        )

        print(f"Setup exported to {filename}")

    def import_setup(self):
        from PyQt5.QtWidgets import QFileDialog

        # open file dialog
        filename, _ = QFileDialog.getOpenFileName(
            self,
            "Import Setup",
            "",
            "Text Files (*.txt);;All Files (*)"
        )

        if not filename:
            return  # user cancelled

        try:
            # load data from file
            (materials, material_grid, sources, source_grid,
             grid_width, grid_height, microcells,
             bc_left, bc_right, bc_top, bc_bottom) = import_problem_txt(filename)

            # clear existing materials and sources
            self.clear_all_entries()

            # set new parameters
            ny, nx = material_grid.shape
            self.macro_x_spin.setValue(nx)
            self.macro_y_spin.setValue(ny)
            self.gw.setText(str(grid_width))
            self.gh.setText(str(grid_height))
            self.micro_spin.setValue(microcells)

            bc_map = {1: 'vacuum', 2: 'reflective'}
            self.grid_canvas.bc_left = bc_map.get(bc_left, 'vacuum')
            self.grid_canvas.bc_right = bc_map.get(bc_right, 'vacuum')
            self.grid_canvas.bc_bottom = bc_map.get(bc_bottom, 'vacuum')
            self.grid_canvas.bc_top = bc_map.get(bc_top, 'vacuum')

            for mat in materials:
                self.create_material_entry(mat)

            for src in sources:
                self.create_source_entry(src)

            self.apply_material_grid(material_grid)

            self.apply_source_grid(source_grid)

            print(f"Setup imported from {filename}")

        except Exception as e:
            print(f"Error importing setup: {e}")
            from PyQt5.QtWidgets import QMessageBox
            QMessageBox.critical(self, "Import Error", f"Failed to import setup:\n{e}")

    def clear_all_entries(self):
        for entry in list(self.materials_list.entries):
            self.materials_list.delete_entry(entry)
        for entry in list(self.sources_list.entries):
            self.sources_list.delete_entry(entry)

    def create_material_entry(self, mat_data):

        # add new entry
        self.materials_list.add_entry()
        entry = self.materials_list.entries[-1]

        # set name
        entry.name_edit.setText(mat_data['name'])

        # get panel and set values
        panel = entry.content_frame.layout().itemAt(0).widget()
        panel.sigma_a_input.setText(str(mat_data['sigma_a']))
        panel.sigma_s_input.setText(str(mat_data['sigma_s']))

        # set color and pattern
        color_idx = mat_data['color']
        pattern_idx = mat_data['pattern']

        if 0 <= color_idx < len(panel.color_buttons):
            panel.select_color(panel.color_buttons[color_idx])
        if 0 <= pattern_idx < len(panel.pattern_buttons):
            panel.select_pattern(panel.pattern_buttons[pattern_idx])

    def create_source_entry(self, src_data):

        self.sources_list.add_entry()
        entry = self.sources_list.entries[-1]

        entry.name_edit.setText(src_data['name'])

        panel = entry.content_frame.layout().itemAt(0).widget()
        panel.str_input.setText(str(src_data['strength']))

        color_idx = src_data['color']
        shape_idx = src_data['shape']

        if 0 <= color_idx < len(panel.color_buttons):
            panel.select_color(panel.color_buttons[color_idx])
        if 0 <= shape_idx < len(panel.shape_buttons):
            panel.select_shape(panel.shape_buttons[shape_idx])

    def apply_material_grid(self, material_grid):

        ny, nx = material_grid.shape

        for j in range(ny):
            for i in range(nx):
                mat_idx = material_grid[j, i]
                if mat_idx > 0 and mat_idx <= len(self.materials_list.entries):
                    # Get the material panel
                    entry = self.materials_list.entries[mat_idx - 1]
                    panel = entry.content_frame.layout().itemAt(0).widget()
                    # Assign to grid
                    self.grid_canvas.cell_materials[(i, j)] = panel

        self.grid_canvas.update()

    def apply_source_grid(self, source_grid):

        ny, nx = source_grid.shape

        for j in range(ny):
            for i in range(nx):
                src_idx = source_grid[j, i]
                if src_idx > 0 and src_idx <= len(self.sources_list.entries):
                    # Get the source panel
                    entry = self.sources_list.entries[src_idx - 1]
                    panel = entry.content_frame.layout().itemAt(0).widget()
                    # Assign to grid
                    self.grid_canvas.cell_sources[(i, j)] = panel

        self.grid_canvas.update()

    def create_file_options_panel(self):
        group = QGroupBox("File Options")
        main_layout = QVBoxLayout()

        button_row = QHBoxLayout()

        import_btn = QPushButton("Import Setup")
        export_btn = QPushButton("Export Setup")

        import_btn.clicked.connect(self.import_setup)
        export_btn.clicked.connect(self.export_setup)

        button_row.addWidget(import_btn)
        button_row.addWidget(export_btn)
        main_layout.addLayout(button_row)

        # spacer between top buttons and lower options grid
        main_layout.addSpacing(6)

        grid = QGridLayout()
        grid.setColumnStretch(1, 1)
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(6)

        name_label = QLabel("Output File Name:")
        self.output_name_edit = QLineEdit()
        grid.addWidget(name_label, 0, 0)
        grid.addWidget(self.output_name_edit, 0, 1)

        self.format_group = QButtonGroup(self)
        self.format_group.setExclusive(True)

        self.format_png = QRadioButton("png")
        self.format_jpg = QRadioButton("jpg")
        self.format_pdf = QRadioButton("pdf")

        self.format_group.addButton(self.format_png)
        self.format_group.addButton(self.format_jpg)
        self.format_group.addButton(self.format_pdf)
        self.format_png.setChecked(True)

        fmt_row = QHBoxLayout()
        fmt_row.addWidget(self.format_png)
        fmt_row.addWidget(self.format_jpg)
        fmt_row.addWidget(self.format_pdf)
        fmt_row.addStretch(1)

        grid.addWidget(QLabel("File Format:"), 1, 0)
        grid.addLayout(fmt_row, 1, 1)

        self.output_format_group = QButtonGroup(self)
        self.output_format_group.setExclusive(True)

        self.format_2d = QRadioButton("2D")
        self.format_3d = QRadioButton("3D")

        self.output_format_group.addButton(self.format_2d)
        self.output_format_group.addButton(self.format_3d)
        self.format_2d.setChecked(True)

        out_row = QHBoxLayout()
        out_row.addWidget(self.format_2d)
        out_row.addWidget(self.format_3d)
        out_row.addStretch(1)

        grid.addWidget(QLabel("Output Format:"), 2, 0)
        grid.addLayout(out_row, 2, 1)

        self.save_txt_toggle = QCheckBox("Save run as csv?")

        grid.addWidget(QLabel(""), 3, 0)
        grid.addWidget(self.save_txt_toggle, 3, 1)

        main_layout.addLayout(grid)
        main_layout.addStretch(1)
        group.setLayout(main_layout)

        return group

    def create_grid_options_panel(self):
        group = QGroupBox("Grid Selection Options")
        outer = QHBoxLayout()
        left = QVBoxLayout()
        right = QVBoxLayout()

        self.macro_x_spin = self.add_slider_row(left, "Macro X", 1, 20, 5)
        self.macro_y_spin = self.add_slider_row(left, "Macro Y", 1, 20, 5)

        self.macro_x_spin.valueChanged.connect(self.update_grid)
        self.macro_y_spin.valueChanged.connect(self.update_grid)

        boxes_width = 60

        validator = QDoubleValidator(0.00001, 1e9, 4)
        validator.setNotation(QDoubleValidator.StandardNotation)

        row1 = QHBoxLayout()
        row1.addWidget(QLabel("Grid Width (cm):"))
        self.gw = QLineEdit()
        self.gw.setFixedWidth(boxes_width)
        self.gw.setValidator(validator)
        self.gw.setText("50")
        row1.addWidget(self.gw)
        right.addLayout(row1)

        row2 = QHBoxLayout()
        row2.addWidget(QLabel("Grid Height (cm):"))
        self.gh = QLineEdit()
        self.gh.setFixedWidth(boxes_width)
        self.gh.setValidator(validator)
        self.gh.setText("50")
        row2.addWidget(self.gh)
        right.addLayout(row2)

        row3 = QHBoxLayout()
        row3.addWidget(QLabel("Micro Grid Spacing:"))
        self.micro_spin = QSpinBox()
        self.micro_spin.setRange(1, 50)
        self.micro_spin.setValue(1)
        self.micro_spin.setFixedWidth(boxes_width)
        row3.addWidget(self.micro_spin)
        right.addLayout(row3)

        run_button = QPushButton("Run")
        run_button.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        run_button.clicked.connect(self.run_simulation)
        right.addWidget(run_button)
        right.addStretch()

        outer.addLayout(left, 4)
        outer.addLayout(right, 1)
        group.setLayout(outer)
        return group

    def run_simulation(self):

        # validate
        valid, msg = self.validate_setup()
        if not valid:
            print(f"Validation failed: {msg}")
            # maybe add a popup here?
            return

        # collect parameters
        materials = self.get_materials_list()
        sources = self.get_sources_list()
        material_grid, source_grid = self.build_grid_arrays()

        ny = self.macro_y_spin.value()
        nx = self.macro_x_spin.value()
        microcells = self.micro_spin.value()

        bc_map = {'vacuum': 1, 'reflective': 2}
        bc_left = bc_map[self.grid_canvas.bc_left]
        bc_right = bc_map[self.grid_canvas.bc_right]
        bc_bottom = bc_map[self.grid_canvas.bc_top]
        bc_top = bc_map[self.grid_canvas.bc_bottom]

        filename = self.output_name_edit.text() or "output"

        if self.format_png.isChecked():
            file_format = 'png'
        elif self.format_jpg.isChecked():
            file_format = 'jpg'
        else:
            file_format = 'pdf'

        plot_type = '2d' if self.format_2d.isChecked() else '3d'
        export_data = self.save_txt_toggle.isChecked()

        grid_width = float(self.gw.text())
        grid_height = float(self.gh.text())

        # export
        problem_file = f"{filename}.txt"
        export_problem_txt(
            problem_file,
            materials, material_grid,
            sources, source_grid,
            grid_width, grid_height, microcells,
            bc_left, bc_right, bc_bottom, bc_top
        )

        # run solver
        try:
            phi = solve_diffusion_from_deck(
                problem_file,
                plot_type=plot_type,
                file_format=file_format,
                export_data=export_data
            )
            print(f"Simulation complete! Output saved as {filename}")
        except Exception as e:
            print(f"Simulation failed: {e}")

    def add_slider_row(self, layout, label, min, max, default_val):
        row = QHBoxLayout()
        row.addWidget(QLabel(label))
        slider = SnapSlider(Qt.Horizontal)
        slider.setRange(min, max)
        slider.setTickPosition(QSlider.TicksBelow)
        slider.setTickInterval(1)
        slider.setMinimumWidth(200)
        spin = QSpinBox()
        spin.setRange(min, max)
        spin.setValue(default_val)
        spin.setMinimumWidth(35)
        spin.setMinimumHeight(25)
        slider.valueChanged.connect(spin.setValue)
        spin.valueChanged.connect(slider.setValue)
        slider.setValue(spin.value())
        row.addWidget(slider)
        row.addWidget(spin)
        layout.addLayout(row)
        return spin

    def update_grid(self):

        self.grid_canvas.set_grid_params(
            self.macro_x_spin.value(),
            self.macro_y_spin.value()
        )

    def create_materials_sources_panel(self):
        group = QGroupBox("Materials and Sources")
        layout = QVBoxLayout()

        # Store references as instance variables
        self.materials_list = ScrollableList("Materials", "Material", self.grid_canvas)
        self.sources_list = ScrollableList("Sources", "Source", self.grid_canvas)

        self.materials_list.set_other_list(self.sources_list)
        self.sources_list.set_other_list(self.materials_list)

        layout.addWidget(self.materials_list)
        layout.addWidget(self.sources_list)
        group.setLayout(layout)
        return group

    def validate_setup(self):

        # check if all cells have materials
        ny = self.macro_y_spin.value()
        nx = self.macro_x_spin.value()

        for j in range(ny):
            for i in range(nx):
                if (i, j) not in self.grid_canvas.cell_materials:
                    return False, f"Cell ({i},{j}) has no material assigned"

        # check if at least one source exists
        if len(self.grid_canvas.cell_sources) == 0:
            return False, "No sources placed on grid"

        return True, ""


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = DiffusionApp()
    window.show()
    sys.exit(app.exec_())