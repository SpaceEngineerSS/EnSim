"""Dialog that defines a fuel or oxidizer of the user's own."""

from __future__ import annotations

from PyQt6.QtWidgets import QDialog, QDialogButtonBox, QLabel, QLineEdit, QVBoxLayout

from ensim.core.propellants import Propellant, custom_propellant, register_propellant

from ..i18n import tr
from .controls import Form, NumberField, hint


class PropellantDialog(QDialog):
    """Key, formula, enthalpy and storage temperature of one propellant.

    Accepting registers the propellant, so a key that is taken is reported
    here; ``propellant`` then holds it.
    """

    def __init__(self, role: str, existing: Propellant | None = None, parent=None):
        super().__init__(parent)
        self.role = role
        self.propellant: Propellant | None = None
        self.setWindowTitle(tr("Define a fuel") if role == "fuel" else tr("Define an oxidizer"))
        self.setMinimumWidth(420)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 14)
        layout.setSpacing(12)

        form = Form()
        self.key = form.add(
            tr("Key"), QLineEdit(), tr("Short name used in lists and files, e.g. IPA")
        )
        self.key.setMaxLength(16)
        self.name = form.add(tr("Name"), QLineEdit())
        self.formula = form.add(
            tr("Formula"),
            QLineEdit(),
            tr(
                "One mole of the propellant from C, H, N and O, e.g. C3H8O. Counts may be "
                "fractional, which is how a blend is written."
            ),
        )
        self.enthalpy = form.add(
            tr("Enthalpy"),
            NumberField(0.0, -5000.0, 5000.0, decimals=2, step=1.0, suffix="kJ/mol"),
            tr(
                "Of that mole as loaded, with the elements at 298.15 K as zero: the standard "
                "enthalpy of formation for a liquid stored at room temperature"
            ),
        )
        self.temperature = form.add(
            tr("Stored at"), NumberField(298.15, 1.0, 1000.0, decimals=2, step=5.0, suffix="K")
        )
        layout.addWidget(form)

        self.summary = hint("")
        layout.addWidget(self.summary)
        self.problem = QLabel("")
        self.problem.setObjectName("Error")
        self.problem.setWordWrap(True)
        layout.addWidget(self.problem)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        if existing is not None:
            self.key.setText(existing.key)
            self.name.setText(existing.name)
            self.formula.setText(existing.formula)
            self.enthalpy.set_value_si(existing.molar_enthalpy / 1000.0)
            self.temperature.set_value_si(existing.temperature)
        for field in (self.key, self.formula):
            field.textChanged.connect(self._preview)
        self.enthalpy.changed_si.connect(self._preview)
        self.temperature.changed_si.connect(self._preview)
        self._preview()

    def _read(self) -> Propellant:
        return custom_propellant(
            self.key.text(),
            self.role,
            self.formula.text(),
            self.enthalpy.value_si(),
            self.temperature.value_si(),
            self.name.text(),
        )

    def _preview(self, *_args) -> None:
        try:
            propellant = self._read()
        except ValueError:
            self.summary.setText(
                tr("Molar mass and specific enthalpy appear once the entry is valid.")
            )
            return
        self.summary.setText(
            tr(
                "Molar mass {molar_mass:.3f} g/mol; {enthalpy:,.1f} kJ/kg as loaded.",
                molar_mass=propellant.molar_mass * 1000.0,
                enthalpy=propellant.enthalpy / 1000.0,
            )
        )

    def accept(self) -> None:
        try:
            self.propellant = register_propellant(self._read())
        except ValueError as error:
            self.problem.setText(str(error))
            return
        super().accept()
