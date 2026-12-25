"""Wing Design workspace: parametric geometry, 3D preview, planform and export."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QComboBox, QFileDialog, QFormLayout, QHBoxLayout, QLabel,
                               QLineEdit, QMessageBox, QPushButton, QVBoxLayout, QWidget)

from airfoils import database as afdb
from core.models import ValidationError, WingDesign
from geometry.mesh3d import build_wing_mesh, export_obj, export_stl
from geometry.wing import WingGeometry
from ui.pages.base import BasePage, dspin, form_layout, scroll_area
from ui.widgets.common import Card, PlotPanel, banner, set_banner
from ui.widgets.interactive3d import Interactive3DView
from visualization import plots as P

WINGLET_OPTIONS = [("none", "None (clean wing)"), ("blended", "Blended winglet"), ("canted", "Canted winglet"),
                   ("raked", "Raked wingtip"), ("fence", "Wingtip fence")]


class WingDesignPage(BasePage):
    def __init__(self, state: Any) -> None:
        super().__init__(state, "Wing Design",
                         "Parametric wing planform, airfoil, twist and winglet definition with live 3D preview. "
                         "Geometry is deterministic input data; exported STL/OBJ files can be used in CAD or CFD tools.")
        self._updating = False
        self._build()
        self.state.design_changed.connect(self.refresh)
        self.refresh()

    # ------------------------------------------------------------------
    def _build(self) -> None:
        cols = QHBoxLayout()
        cols.setSpacing(12)

        # ---------------- Left form ----------------
        left = QWidget()
        left_lay = QVBoxLayout(left)
        left_lay.setContentsMargins(0, 0, 6, 0)
        left_lay.setSpacing(10)

        preset_card = Card("Preset")
        pform = form_layout()
        self.preset_combo = QComboBox()
        for cls, label in (("UAV", "UAV / Light Unmanned Aircraft"), ("Commercial", "Commercial Transport (conceptual)"),
                           ("Military", "Military / High-Speed (conceptual)")):
            self.preset_combo.addItem(label, cls)
        pform.addRow("Aircraft class", self.preset_combo)
        preset_card.add(pform)
        rowp = QHBoxLayout()
        self.btn_preset = QPushButton("Load preset (design + flight)")
        self.btn_preset.setObjectName("Primary")
        self.btn_preset.clicked.connect(self._load_preset)
        rowp.addWidget(self.btn_preset)
        preset_card.add(rowp)
        left_lay.addWidget(preset_card)

        geo_card = Card("Geometry parameters")
        form = form_layout()
        self.name_edit = QLineEdit()
        form.addRow("Design name", self.name_edit)

        self.airfoil_combo = QComboBox()
        self.airfoil_combo.setMinimumWidth(170)
        form.addRow("Airfoil section", self.airfoil_combo)
        self.btn_import_af = QPushButton("Import airfoil file ...")
        self.btn_import_af.setObjectName("Ghost")
        self.btn_import_af.clicked.connect(self._import_airfoil)
        form.addRow("", self.btn_import_af)

        self.span_spin = dspin(0.2, 120.0, 2.0, 3, 0.1, " m")
        self.root_spin = dspin(0.02, 20.0, 0.35, 3, 0.01, " m")
        self.tip_spin = dspin(0.01, 20.0, 0.21, 3, 0.01, " m")
        self.sweep_spin = dspin(-30.0, 70.0, 0.0, 2, 0.5, " deg")
        self.dihedral_spin = dspin(-15.0, 25.0, 3.0, 2, 0.5, " deg")
        self.twist_spin = dspin(-12.0, 8.0, -1.5, 2, 0.25, " deg")
        self.mass_spin = dspin(0.05, 500000.0, 3.5, 2, 0.1, " kg")
        form.addRow("Wingspan", self.span_spin)
        form.addRow("Root chord", self.root_spin)
        form.addRow("Tip chord", self.tip_spin)
        form.addRow("Quarter-chord sweep", self.sweep_spin)
        form.addRow("Dihedral", self.dihedral_spin)
        form.addRow("Twist (tip vs root)", self.twist_spin)
        form.addRow("Mass (reference)", self.mass_spin)

        self.winglet_combo = QComboBox()
        for val, lab in WINGLET_OPTIONS:
            self.winglet_combo.addItem(lab, val)
        form.addRow("Winglet type", self.winglet_combo)
        self.wl_height = dspin(0.0, 8.0, 0.12, 3, 0.01, " m")
        self.wl_cant = dspin(0.0, 90.0, 60.0, 1, 1.0, " deg")
        self.wl_toe = dspin(-15.0, 15.0, 0.0, 2, 0.25, " deg")
        self.wl_sweep = dspin(0.0, 75.0, 35.0, 1, 1.0, " deg")
        self.wl_taper = dspin(0.1, 1.0, 0.4, 2, 0.05)
        form.addRow("Winglet height", self.wl_height)
        form.addRow("Winglet cant", self.wl_cant)
        form.addRow("Winglet toe", self.wl_toe)
        form.addRow("Winglet sweep", self.wl_sweep)
        form.addRow("Winglet taper", self.wl_taper)
        geo_card.add(form)

        self.taper_label = QLabel("")
        self.taper_label.setObjectName("Muted")
        geo_card.add(self.taper_label)
        self.form_banner = banner("", "info")
        self.form_banner.setVisible(False)
        geo_card.add(self.form_banner)

        btns = QHBoxLayout()
        btns.setSpacing(8)
        self.btn_apply = QPushButton("Apply to design")
        self.btn_apply.setObjectName("Primary")
        self.btn_apply.clicked.connect(self._apply)
        self.btn_revert = QPushButton("Revert")
        self.btn_revert.setObjectName("Ghost")
        self.btn_revert.clicked.connect(self.refresh)
        btns.addWidget(self.btn_apply)
        btns.addWidget(self.btn_revert)
        geo_card.add(btns)
        left_lay.addWidget(geo_card)

        save_card = Card("Save && export")
        sb = QHBoxLayout()
        sb.setSpacing(8)
        self.btn_save_design = QPushButton("Save design to project")
        self.btn_save_design.clicked.connect(self._save_design)
        self.btn_stl = QPushButton("Export STL ...")
        self.btn_stl.setObjectName("Ghost")
        self.btn_stl.clicked.connect(lambda: self._export("stl"))
        self.btn_obj = QPushButton("Export OBJ ...")
        self.btn_obj.setObjectName("Ghost")
        self.btn_obj.clicked.connect(lambda: self._export("obj"))
        sb.addWidget(self.btn_save_design)
        sb.addWidget(self.btn_stl)
        sb.addWidget(self.btn_obj)
        save_card.add(sb)
        left_lay.addWidget(save_card)
        left_lay.addStretch(1)

        left.setFixedWidth(440)
        cols.addWidget(left, 0)

        # ---------------- Right side: 3D + planform + specs ----------------
        right = QVBoxLayout()
        right.setSpacing(10)
        view_card = Card("3D mesh preview (watertight triangulated wing)")
        tb = QHBoxLayout()
        tb.setSpacing(6)
        for label, preset in (("Iso", "iso"), ("Iso rear", "iso_back"), ("Top", "top"), ("Front", "front"), ("Side", "side")):
            b = QPushButton(label)
            b.setObjectName("Ghost")
            b.clicked.connect(lambda _=False, pr=preset: self.view3d.set_preset(pr))
            tb.addWidget(b)
        tb.addStretch(1)
        self.wire_check = QCheckBox("Wireframe")
        self.wire_check.toggled.connect(lambda on: self.view3d.set_wireframe(on))
        self.axes_check = QCheckBox("Axes")
        self.axes_check.setChecked(True)
        self.axes_check.toggled.connect(lambda on: self.view3d.set_show_axes(on))
        tb.addWidget(self.wire_check)
        tb.addWidget(self.axes_check)
        view_card.add(_wrap(tb))
        self.view3d = Interactive3DView()
        self.view3d.setMinimumHeight(300)
        view_card.add(self.view3d, 1)
        right.addWidget(view_card, 3)

        mid = QHBoxLayout()
        mid.setSpacing(10)
        plan_card = Card("Planform (top view)")
        self.plan_panel = PlotPanel(min_height=200)
        plan_card.add(self.plan_panel, 1)
        mid.addWidget(plan_card, 3)

        spec_card = Card("Geometry data")
        self.spec_label = QLabel("")
        self.spec_label.setObjectName("Mono")
        self.spec_label.setTextFormat(Qt.RichText)
        self.spec_label.setWordWrap(True)
        self.spec_label.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self.spec_label.setMinimumWidth(230)
        spec_card.add(self.spec_label, 1)
        mid.addWidget(spec_card, 2)
        right.addLayout(mid, 2)

        cols.addLayout(right, 1)
        self.body.addLayout(cols, 1)

    # ------------------------------------------------------------------
    def _populate_airfoils(self, selected: str) -> None:
        names = afdb.available_airfoil_names()
        self.airfoil_combo.blockSignals(True)
        self.airfoil_combo.clear()
        for n in names:
            self.airfoil_combo.addItem(n, n)
        if selected and self.airfoil_combo.findData(selected) < 0:
            self.airfoil_combo.addItem(selected, selected)
        idx = self.airfoil_combo.findData(selected)
        if idx >= 0:
            self.airfoil_combo.setCurrentIndex(idx)
        self.airfoil_combo.blockSignals(False)

    def refresh(self) -> None:
        self._updating = True
        d = self.state.design
        self._populate_airfoils(d.airfoil)
        self.name_edit.setText(d.name)
        self.span_spin.setValue(float(d.span_m))
        self.root_spin.setValue(float(d.root_chord_m))
        self.tip_spin.setValue(float(d.tip_chord_m))
        self.sweep_spin.setValue(float(d.sweep_deg))
        self.dihedral_spin.setValue(float(d.dihedral_deg))
        self.twist_spin.setValue(float(d.twist_deg))
        self.mass_spin.setValue(float(d.mass_kg))
        idx = self.winglet_combo.findData(d.winglet_type)
        self.winglet_combo.setCurrentIndex(max(0, idx))
        self.wl_height.setValue(float(d.winglet_height_m))
        self.wl_cant.setValue(float(d.winglet_cant_deg))
        self.wl_toe.setValue(float(d.winglet_toe_deg))
        self.wl_sweep.setValue(float(d.winglet_sweep_deg))
        self.wl_taper.setValue(float(d.winglet_taper))
        self._update_winglet_enabled()
        self._updating = False
        self._rebuild_preview()

    def _update_winglet_enabled(self) -> None:
        on = self.winglet_combo.currentData() != "none"
        for w in (self.wl_height, self.wl_cant, self.wl_toe, self.wl_sweep, self.wl_taper):
            w.setEnabled(on)

    def _opt(self, c: QComboBox) -> Any:
        return c.currentData()

    def _load_preset(self) -> None:
        cls = self.preset_combo.currentData()
        self.state.apply_preset(str(cls))
        set_banner(self.form_banner, f"Preset '{cls}' loaded (design and flight condition updated).", "green")
        self.form_banner.setVisible(True)

    def _import_airfoil(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Import airfoil coordinates", str(Path.home()),
                                              "Airfoil files (*.dat *.csv *.txt);;All files (*.*)")
        if not path:
            return
        try:
            props = afdb.register_custom_from_file(path)
        except Exception as exc:  # noqa: BLE001
            set_banner(self.form_banner, f"Airfoil import failed: {exc}", "red")
            self.form_banner.setVisible(True)
            return
        self._populate_airfoils(props.name)
        set_banner(self.form_banner, f"Imported '{props.name}' (thickness {props.thickness_ratio * 100:.1f}%, "
                                     f"camber {props.camber_ratio * 100:.1f}%). Press 'Apply to design' to use it.", "green")
        self.form_banner.setVisible(True)

    def _collect(self) -> WingDesign:
        wtype = str(self._opt(self.winglet_combo))
        wl_h = float(self.wl_height.value()) if wtype != "none" else 0.0
        if wtype != "none" and wl_h <= 0:
            wl_h = 0.05 if wtype == "fence" else 0.12
        return WingDesign(
            name=self.name_edit.text().strip() or "Wing",
            aircraft_class=self.state.design.aircraft_class if self.state.design.aircraft_class in ("UAV", "Commercial", "Military") else "Custom",
            airfoil=str(self._opt(self.airfoil_combo)),
            span_m=float(self.span_spin.value()), root_chord_m=float(self.root_spin.value()),
            tip_chord_m=float(self.tip_spin.value()), sweep_deg=float(self.sweep_spin.value()),
            dihedral_deg=float(self.dihedral_spin.value()), twist_deg=float(self.twist_spin.value()),
            winglet_type=wtype, winglet_height_m=wl_h, winglet_cant_deg=float(self.wl_cant.value()),
            winglet_toe_deg=float(self.wl_toe.value()), winglet_sweep_deg=float(self.wl_sweep.value()),
            winglet_taper=float(self.wl_taper.value()), mass_kg=float(self.mass_spin.value()),
        )

    def _apply(self) -> None:
        try:
            design = self._collect()
            errs = design.validation_errors()
            if errs:
                raise ValidationError("; ".join(errs))
            design.validate()
        except Exception as exc:  # noqa: BLE001
            set_banner(self.form_banner, f"Invalid design: {exc}", "red")
            self.form_banner.setVisible(True)
            return
        self.state.set_design(design)
        self.state.invalidate_aero()
        # keep flight unchanged; only design updated
        self.state.set_status(f"Design '{design.name}' updated. Re-run aerodynamic analysis to refresh results.")
        set_banner(self.form_banner, "Design updated. Aerodynamic results were cleared; run 'Aerodynamic Analysis' again.", "green")
        self.form_banner.setVisible(True)

    def _save_design(self) -> None:
        st = self.state
        try:
            did = st.store.save_design(st.project_id, st.design.to_dict(), name=st.design.name)
        except Exception as exc:  # noqa: BLE001
            set_banner(self.form_banner, f"Saving design failed: {exc}", "red")
            self.form_banner.setVisible(True)
            return
        if st.project_id is not None:
            st.save_project(quiet=True)
        set_banner(self.form_banner, f"Design snapshot saved (record #{did}).", "green")
        self.form_banner.setVisible(True)
        st.set_status("Wing design saved.")

    def _export(self, kind: str) -> None:
        try:
            mesh = build_wing_mesh(self.state.design, n_span=41, n_chord=80, include_winglet=True)
        except Exception as exc:  # noqa: BLE001
            set_banner(self.form_banner, f"Mesh generation failed: {exc}", "red")
            self.form_banner.setVisible(True)
            return
        ext = "stl" if kind == "stl" else "obj"
        default = str(Path.home() / f"{self.state.design.name.replace(' ', '_')}.{ext}")
        filt = "STL mesh (*.stl);;Binary STL (*.stl)" if kind == "stl" else "Wavefront OBJ (*.obj)"
        path, _ = QFileDialog.getSaveFileName(self, f"Export {kind.upper()}", default, filt)
        if not path:
            return
        try:
            out = export_stl(mesh, path, binary=True) if kind == "stl" else export_obj(mesh, path)
        except Exception as exc:  # noqa: BLE001
            set_banner(self.form_banner, f"Export failed: {exc}", "red")
            self.form_banner.setVisible(True)
            return
        set_banner(self.form_banner, f"Exported {mesh.n_triangles} triangles to {out}", "green")
        self.form_banner.setVisible(True)
        self.state.set_status(f"Mesh exported: {out}")

    # ------------------------------------------------------------------
    def _rebuild_preview(self) -> None:
        d = self.state.design
        try:
            geo = WingGeometry(d)
            specs = geo.specs_dict()
        except Exception as exc:  # noqa: BLE001
            self.view3d.clear_mesh(f"Geometry error: {exc}")
            self.plan_panel.clear("Geometry error.")
            self.spec_label.setText(f"<span style='color:#ef476f'>{exc}</span>")
            return
        try:
            mesh = build_wing_mesh(d, n_span=min(int(d.n_sections), 41), n_chord=60, include_winglet=True)
            bmin, bmax = mesh.bounds()
            vol = float(mesh.signed_volume())
            info = (f"{d.name}\n"
                    f"Triangles {mesh.n_triangles:,}  |  Vertices {mesh.n_vertices:,}\n"
                    f"Bounds x[{bmin[0]:.3f},{bmax[0]:.3f}] y[{bmin[1]:.3f},{bmax[1]:.3f}] z[{bmin[2]:.3f},{bmax[2]:.3f}] m\n"
                    f"Enclosed volume {vol:.4f} m3")
            self.view3d.set_mesh(mesh, info=info)
        except Exception as exc:  # noqa: BLE001
            self.view3d.clear_mesh(f"Mesh error: {exc}")
        try:
            self.plan_panel.set_figure(P.plot_wing_planform(geo))
        except Exception as exc:  # noqa: BLE001
            self.plan_panel.clear(f"Planform plot error: {exc}")

        wl = specs.get("winglet", {})
        rows = [
            ("Design name", d.name),
            ("Class", f"{d.aircraft_class}"),
            ("Airfoil", str(specs.get("airfoil", ""))),
            ("Wingspan", f"{specs['wingspan_m']:.3f} m"),
            ("Reference area S", f"{specs['reference_area_m2']:.4f} m2"),
            ("Aspect ratio AR", f"{specs['aspect_ratio']:.3f}"),
            ("Taper ratio", f"{specs['taper_ratio']:.3f}"),
            ("MAC", f"{specs['mac_m']:.4f} m  @ y={specs['y_mac_m']:.3f} m"),
            ("Mean chord", f"{specs['mean_chord_m']:.4f} m"),
            ("Sweep (quarter-chord)", f"{specs['sweep_quarter_chord_deg']:.2f} deg"),
            ("Sweep (leading edge)", f"{specs['sweep_le_deg']:.2f} deg"),
            ("Dihedral tip rise", f"{specs['dihedral_tip_height_m']:.4f} m"),
            ("Twist (tip vs root)", f"{specs['twist_tip_deg']:.2f} deg"),
            ("Wetted area (est.)", f"{specs['total_wetted_area_m2']:.4f} m2"),
            ("Wing-box volume (est.)", f"{specs['internal_volume_estimate_m3']:.4f} m3"),
            ("Mass (reference)", f"{specs['mass_kg']:.2f} kg"),
            ("Wing loading m*g/S", f"{specs['wing_loading_n_m2']:.1f} N/m2"),
        ]
        if wl.get("type", "none") != "none":
            rows += [
                ("Winglet", str(wl.get("label", wl.get("type")))),
                ("Winglet height / root c", f"{wl.get('height_m', 0):.3f} m / {wl.get('root_chord_m', 0):.3f} m"),
                ("Winglet tip c", f"{wl.get('tip_chord_m', 0):.3f} m"),
                ("Span extension", f"{wl.get('span_extension_m', 0):.4f} m"),
                ("Winglet wetted area", f"{wl.get('wetted_area_m2', 0):.4f} m2"),
            ]
        html = "<table cellspacing='0' cellpadding='3'>" + "".join(
            f"<tr><td style='color:#8ea0bd'>{k}</td><td style='color:#dbe4f3; padding-left:10px'><b>{v}</b></td></tr>"
            for k, v in rows) + "</table>"
        self.spec_label.setText(html)
        self.taper_label.setText(f"Taper ratio = tip/root = {specs['taper_ratio']:.3f}   |   "
                                 f"AR = b^2/S = {specs['aspect_ratio']:.3f}. Apply changes to recompute.")
        self.plan_panel.set_figure(P.plot_wing_planform(geo))


def _wrap(layout: QHBoxLayout) -> QWidget:
    w = QWidget()
    w.setLayout(layout)
    layout.setContentsMargins(0, 0, 0, 0)
    w.setStyleSheet("background: transparent;")
    return w
