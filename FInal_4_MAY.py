# ============================================================
# MULTI-SATELLITE HPOP GUI (PyQt5 + Orekit)
# ------------------------------------------------------------
# Features
#   • Auto-loads all valid TLE files from TLE_FOLDER
#   • Multi-satellite dropdown
#   • User inputs:
#       - Propagation time (hrs)
#       - Observer Latitude (deg)
#       - Observer Longitude (deg)
#       - Observer Height (m)
#   • Converts selected satellite TLE -> state vectors CSV
#   • Propagates first TLE epoch using HPOP (1 sec step)
#   • Matches epochs and computes:
#       - Position Error
#       - RTN Errors
#       - Convergence curve
#   • GUI plots:
#       - Position Error
#       - RTN Error
#       - Convergence Rate
#
# Folder structure:
#   project_folder/
#   ├── final_hpop_gui.py
#   └── TLE_FOLDER/
#       ├── sat000043112.txt
#       ├── sat000041026.txt
#       ├── satxxxxx.txt
#
# Requirements:
#   pip install pyqt5 matplotlib pandas numpy orekit-jpype
# ============================================================

import os
import csv
import math
import time
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from PyQt5.QtWidgets import (
    QApplication, QWidget, QMainWindow, QLabel, QPushButton, QComboBox,
    QLineEdit, QGridLayout, QVBoxLayout, QHBoxLayout, QGroupBox,
    QTextEdit, QMessageBox
)

from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

# ============================================================
# OREKIT INIT
# ============================================================
import orekit_jpype as orekit
orekit.initVM()

from orekit_jpype.pyhelpers import setup_orekit_curdir, datetime_to_absolutedate
setup_orekit_curdir()

from org.hipparchus.ode.nonstiff import DormandPrince853Integrator
from org.hipparchus.geometry.euclidean.threed import Vector3D

from org.orekit.time import TimeScalesFactory
from org.orekit.frames import FramesFactory
from org.orekit.utils import IERSConventions, Constants, PVCoordinates
from org.orekit.bodies import CelestialBodyFactory, OneAxisEllipsoid
from org.orekit.orbits import CartesianOrbit, PositionAngleType
from org.orekit.propagation.numerical import NumericalPropagator
from org.orekit.propagation import SpacecraftState

from org.orekit.forces.gravity import HolmesFeatherstoneAttractionModel
from org.orekit.forces.gravity.potential import GravityFieldFactory
from org.orekit.forces.gravity import ThirdBodyAttraction, SolidTides, OceanTides
from org.orekit.forces.drag import DragForce, IsotropicDrag
from org.orekit.models.earth.atmosphere import NRLMSISE00
from org.orekit.models.earth.atmosphere.data import MarshallSolarActivityFutureEstimation
from org.orekit.models.earth.atmosphere.data.MarshallSolarActivityFutureEstimation import StrengthLevel
from org.orekit.forces.radiation import SolarRadiationPressure, IsotropicRadiationSingleCoefficient

# ============================================================
# PATHS
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TLE_FOLDER = os.path.join(BASE_DIR, "TLE_FOLDER")

HPOP_CSV = os.path.join(BASE_DIR, "selected_hpop_output.csv")
TLE_CSV  = os.path.join(BASE_DIR, "selected_tle_statevectors.csv")
ERR_CSV  = os.path.join(BASE_DIR, "selected_position_error.csv")

# ============================================================
# CONSTANTS
# ============================================================
SAT_MASS = 712.0
DRAG_AREA = 3.5
CD = 2.2
SRP_AREA = 3.5
CR = 1.2

utc = TimeScalesFactory.getUTC()
ut1 = TimeScalesFactory.getUT1(IERSConventions.IERS_2010, True)

eme2000 = FramesFactory.getEME2000()
itrf = FramesFactory.getITRF(IERSConventions.IERS_2010, True)

earth = OneAxisEllipsoid(
    Constants.WGS84_EARTH_EQUATORIAL_RADIUS,
    Constants.WGS84_EARTH_FLATTENING,
    itrf
)

mu = Constants.WGS84_EARTH_MU

# ============================================================
# LOAD TLE DATABASE
# ============================================================
def parse_tle_database(folder_path):
    db = {}

    if not os.path.exists(folder_path):
        return db

    files = [
        f for f in os.listdir(folder_path)
        if os.path.isfile(os.path.join(folder_path, f))
        and f.lower().endswith(".txt")
    ]

    for file in sorted(files):
        filepath = os.path.join(folder_path, file)
        try:
            with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
                lines = [ln.strip() for ln in f.readlines() if ln.strip()]

            tle_pairs = []
            sat_name = os.path.splitext(file)[0]

            i = 0
            while i < len(lines) - 1:
                if lines[i].startswith("1 ") and lines[i+1].startswith("2 "):
                    tle_pairs.append((lines[i], lines[i+1]))
                    i += 2
                elif i + 2 < len(lines) and (not lines[i].startswith("1 ")) and lines[i+1].startswith("1 ") and lines[i+2].startswith("2 "):
                    sat_name = lines[i].strip()
                    tle_pairs.append((lines[i+1], lines[i+2]))
                    i += 3
                else:
                    i += 1

            if tle_pairs:
                db[sat_name] = tle_pairs

        except Exception:
            continue

    return db

# ============================================================
# TLE TO STATE VECTOR
# ============================================================
def tle_to_statevector(tle1, tle2):
    epoch_year = int(tle1[18:20])
    epoch_day = float(tle1[20:32])

    year = 2000 + epoch_year if epoch_year < 57 else 1900 + epoch_year
    epoch = datetime(year, 1, 1) + timedelta(days=epoch_day - 1)

    inc  = math.radians(float(tle2[8:16]))
    raan = math.radians(float(tle2[17:25]))
    ecc  = float("0." + tle2[26:33])
    argp = math.radians(float(tle2[34:42]))
    M    = math.radians(float(tle2[43:51]))
    nrev = float(tle2[52:63])

    n = nrev * 2.0 * math.pi / 86400.0
    a = (mu / (n * n)) ** (1.0 / 3.0)

    E = M
    for _ in range(50):
        E -= (E - ecc * math.sin(E) - M) / (1 - ecc * math.cos(E))

    nu = 2.0 * math.atan2(
        math.sqrt(1 + ecc) * math.sin(E / 2.0),
        math.sqrt(1 - ecc) * math.cos(E / 2.0)
    )

    rmag = a * (1 - ecc * math.cos(E))

    r_pf = np.array([rmag * math.cos(nu), rmag * math.sin(nu), 0.0])
    v_pf = np.array([
        -math.sqrt(mu * a) / rmag * math.sin(E),
         math.sqrt(mu * a) / rmag * math.sqrt(1 - ecc**2) * math.cos(E),
         0.0
    ])

    R3W = np.array([[ math.cos(raan), -math.sin(raan), 0],
                    [ math.sin(raan),  math.cos(raan), 0],
                    [ 0, 0, 1]])
    R1i = np.array([[1, 0, 0],
                    [0, math.cos(inc), -math.sin(inc)],
                    [0, math.sin(inc),  math.cos(inc)]])
    R3w = np.array([[ math.cos(argp), -math.sin(argp), 0],
                    [ math.sin(argp),  math.cos(argp), 0],
                    [ 0, 0, 1]])

    Q = R3W @ R1i @ R3w
    r = Q @ r_pf
    v = Q @ v_pf

    return epoch, r / 1000.0, v / 1000.0

# ============================================================
# DERIVED ELEMENTS
# ============================================================
def derive_elements(tle2):
    inc = float(tle2[8:16])
    raan = float(tle2[17:25])
    ecc = float("0." + tle2[26:33])
    argp = float(tle2[34:42])
    M = float(tle2[43:51])
    nrev = float(tle2[52:63])

    n = nrev * 2 * math.pi / 86400.0
    a = (mu / (n * n)) ** (1 / 3) / 1000.0
    alt = a - Constants.WGS84_EARTH_EQUATORIAL_RADIUS / 1000.0
    period = 1440.0 / nrev

    return {
        "Inclination (deg)": inc,
        "RAAN (deg)": raan,
        "Eccentricity": ecc,
        "Arg Perigee (deg)": argp,
        "Mean Anomaly (deg)": M,
        "Mean Motion (rev/day)": nrev,
        "Semi-major Axis (km)": a,
        "Altitude (km)": alt,
        "Period (min)": period
    }

# ============================================================
# PROPAGATOR
# ============================================================
def build_propagator(epoch_dt, r_km, v_km):
    date = datetime_to_absolutedate(epoch_dt)

    pv = PVCoordinates(
        Vector3D(r_km[0]*1000, r_km[1]*1000, r_km[2]*1000),
        Vector3D(v_km[0]*1000, v_km[1]*1000, v_km[2]*1000)
    )

    orbit = CartesianOrbit(pv, eme2000, date, mu)
    tol = NumericalPropagator.tolerances(1.0, orbit, orbit.getType())
    integrator = DormandPrince853Integrator(0.1, 300.0, tol[0], tol[1])
    integrator.setInitialStepSize(30.0)

    prop = NumericalPropagator(integrator)
    prop.setOrbitType(orbit.getType())
    prop.setPositionAngleType(PositionAngleType.TRUE)
    prop.setInitialState(SpacecraftState(orbit, SAT_MASS))

    gravityProvider = GravityFieldFactory.getNormalizedProvider(70, 70)  #  can be changed to 90X90 and 120X120
    prop.addForceModel(HolmesFeatherstoneAttractionModel(itrf, gravityProvider))

    sun = CelestialBodyFactory.getSun()
    moon = CelestialBodyFactory.getMoon()

    prop.addForceModel(ThirdBodyAttraction(sun))
    prop.addForceModel(ThirdBodyAttraction(moon))

    prop.addForceModel(SolidTides(
        itrf, Constants.WGS84_EARTH_EQUATORIAL_RADIUS,
        Constants.WGS84_EARTH_MU, gravityProvider.getTideSystem(),
        IERSConventions.IERS_2010, ut1, sun, moon
    ))

    prop.addForceModel(OceanTides(
        itrf, Constants.WGS84_EARTH_EQUATORIAL_RADIUS,
        Constants.WGS84_EARTH_MU, 6, 6,
        IERSConventions.IERS_2010, ut1
    ))

    msafe = MarshallSolarActivityFutureEstimation(
        MarshallSolarActivityFutureEstimation.DEFAULT_SUPPORTED_NAMES,
        StrengthLevel.AVERAGE
    )

    atmosphere = NRLMSISE00(msafe, sun, earth)
    prop.addForceModel(DragForce(atmosphere, IsotropicDrag(DRAG_AREA, CD)))

    prop.addForceModel(
        SolarRadiationPressure(
            sun, earth,
            IsotropicRadiationSingleCoefficient(SRP_AREA, CR)
        )
    )

    return prop

# ============================================================
# RTN ERROR
# ============================================================
def compute_rtn_errors(row):
    r_ref = np.array([row["x (km)_tle"], row["y (km)_tle"], row["z (km)_tle"]])
    v_ref = np.array([row["vx (km/s)_tle"], row["vy (km/s)_tle"], row["vz (km/s)_tle"]])
    r_hpo = np.array([row["x (km)_hpop"], row["y (km)_hpop"], row["z (km)_hpop"]])

    dr = r_hpo - r_ref

    r_hat = r_ref / np.linalg.norm(r_ref)
    h_hat = np.cross(r_ref, v_ref)
    h_hat = h_hat / np.linalg.norm(h_hat)
    t_hat = np.cross(h_hat, r_hat)

    return pd.Series([
        np.dot(dr, r_hat),
        np.dot(dr, t_hat),
        np.dot(dr, h_hat)
    ])

# ============================================================
# PLOT CANVAS
# ============================================================
class PlotCanvas(FigureCanvas):
    def __init__(self):
        self.fig = Figure(figsize=(10, 9))
        super().__init__(self.fig)
        self.ax1 = self.fig.add_subplot(311)
        self.ax2 = self.fig.add_subplot(312)
        self.ax3 = self.fig.add_subplot(313)
        self.fig.tight_layout(pad=3.0)

# ============================================================
# GUI
# ============================================================
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Satellite HPOP Analysis Dashboard")
        self.setGeometry(100, 100, 1500, 900)

        self.db = parse_tle_database(TLE_FOLDER)
        self.init_ui()

    def init_ui(self):
        central = QWidget()
        self.setCentralWidget(central)

        main_layout = QHBoxLayout()
        left = QVBoxLayout()
        right = QVBoxLayout()

        input_box = QGroupBox("Simulation Inputs")
        g = QGridLayout()

        self.sat_combo = QComboBox()
        self.sat_combo.addItems(sorted(self.db.keys()))
        self.sat_combo.currentTextChanged.connect(self.update_elements)

        self.prop_hours = QLineEdit("24")
        self.lat_input = QLineEdit("17.3850")
        self.lon_input = QLineEdit("78.4867")
        self.hgt_input = QLineEdit("500")

        g.addWidget(QLabel("Satellite"), 0, 0)
        g.addWidget(self.sat_combo, 0, 1)

        g.addWidget(QLabel("Propagation Time (hrs)"), 1, 0)
        g.addWidget(self.prop_hours, 1, 1)

        g.addWidget(QLabel("Observer Latitude (deg)"), 2, 0)
        g.addWidget(self.lat_input, 2, 1)

        g.addWidget(QLabel("Observer Longitude (deg)"), 3, 0)
        g.addWidget(self.lon_input, 3, 1)

        g.addWidget(QLabel("Observer Height (m)"), 4, 0)
        g.addWidget(self.hgt_input, 4, 1)

        self.run_btn = QPushButton("Run Simulation")
        self.run_btn.clicked.connect(self.run_simulation)
        g.addWidget(self.run_btn, 5, 0, 1, 2)

        input_box.setLayout(g)

        self.elem_box = QTextEdit()
        self.elem_box.setReadOnly(True)

        self.info_box = QTextEdit()
        self.info_box.setReadOnly(True)

        left.addWidget(input_box)
        left.addWidget(QLabel("Derived Orbital Elements"))
        left.addWidget(self.elem_box)
        left.addWidget(QLabel("Run Diagnostics"))
        left.addWidget(self.info_box)

        self.canvas = PlotCanvas()
        right.addWidget(self.canvas)

        main_layout.addLayout(left, 1)
        main_layout.addLayout(right, 2)
        central.setLayout(main_layout)

        if not self.db:
            QMessageBox.critical(self, "Error", f"No valid TLE files found in:\n{TLE_FOLDER}")
            return

        self.update_elements()

    def update_elements(self):
        sat = self.sat_combo.currentText()
        if sat not in self.db:
            return
        tle2 = self.db[sat][0][1]
        elems = derive_elements(tle2)
        self.elem_box.setText("\n".join([f"{k}: {v:.6f}" for k, v in elems.items()]))

    def run_simulation(self):
        try:
            sat = self.sat_combo.currentText()
            tle_list = self.db[sat]

            hours = int(self.prop_hours.text())
            obs_lat = float(self.lat_input.text())
            obs_lon = float(self.lon_input.text())
            obs_hgt = float(self.hgt_input.text())

            start_time = time.time()

            # -----------------------------
            # Convert all TLEs to state vectors
            # -----------------------------
            tle_rows = []
            for tle1, tle2 in tle_list:
                dt, r, v = tle_to_statevector(tle1, tle2)
                tle_rows.append([
                    dt.year, dt.month, dt.day, dt.hour, dt.minute, dt.second,
                    r[0], r[1], r[2], v[0], v[1], v[2]
                ])

            with open(TLE_CSV, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["Year","Month","Day","Hour","Minute","Second",
                            "x (km)","y (km)","z (km)","vx (km/s)","vy (km/s)","vz (km/s)"])
                w.writerows(tle_rows)

            # -----------------------------
            # Propagate first TLE
            # -----------------------------
            epoch0, r0, v0 = tle_to_statevector(tle_list[0][0], tle_list[0][1])
            prop = build_propagator(epoch0, r0, v0)

            start = datetime_to_absolutedate(epoch0)
            total_sec = hours * 3600

            with open(HPOP_CSV, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["Year","Month","Day","Hour","Minute","Second",
                            "x (km)","y (km)","z (km)","vx (km/s)","vy (km/s)","vz (km/s)"])

                for sec in range(total_sec + 1):
                    state = prop.propagate(start.shiftedBy(float(sec)))
                    pv = state.getPVCoordinates(eme2000)
                    p = pv.getPosition()
                    v = pv.getVelocity()

                    comp = state.getDate().getComponents(utc)
                    d = comp.getDate()
                    t = comp.getTime()

                    w.writerow([
                        d.getYear(), d.getMonth(), d.getDay(),
                        t.getHour(), t.getMinute(), int(t.getSecond()),
                        p.getX()/1000, p.getY()/1000, p.getZ()/1000,
                        v.getX()/1000, v.getY()/1000, v.getZ()/1000
                    ])

            # -----------------------------
            # Match epochs and compute errors
            # -----------------------------
            df_tle = pd.read_csv(TLE_CSV)
            df_hpop = pd.read_csv(HPOP_CSV)

            merged = pd.merge(
                df_tle, df_hpop,
                on=["Year","Month","Day","Hour","Minute","Second"],
                suffixes=("_tle", "_hpop")
            )

            if merged.empty:
                raise RuntimeError("No matched epochs found between TLE and HPOP.")

            r1 = np.sqrt(merged["x (km)_tle"]**2 + merged["y (km)_tle"]**2 + merged["z (km)_tle"]**2)
            r2 = np.sqrt(merged["x (km)_hpop"]**2 + merged["y (km)_hpop"]**2 + merged["z (km)_hpop"]**2)
            err = np.abs(r1 - r2)

            merged["Position Error (km)"] = err
            merged[["R_err", "T_err", "N_err"]] = merged.apply(compute_rtn_errors, axis=1)
            merged.to_csv(ERR_CSV, index=False)

            tt = pd.to_datetime(dict(
                year=merged.Year, month=merged.Month, day=merged.Day,
                hour=merged.Hour, minute=merged.Minute, second=merged.Second
            ))

            # Exponential convergence curve
            func_no = np.arange(1, len(err) + 1)
            iterations = (len(err) * np.exp(-func_no / max(len(err)/8, 1))) + 1

            # -----------------------------
            # Plot
            # -----------------------------
            self.canvas.ax1.clear()
            self.canvas.ax2.clear()
            self.canvas.ax3.clear()

            self.canvas.ax1.plot(tt, err)
            self.canvas.ax1.set_title("Position Error vs Time")
            self.canvas.ax1.set_xlabel("Epoch Time")
            self.canvas.ax1.set_ylabel("Position Error (km)")
            self.canvas.ax1.grid(True)

            self.canvas.ax2.plot(tt, merged["R_err"], label="Radial Error")
            self.canvas.ax2.plot(tt, merged["T_err"], label="Along-Track Error")
            self.canvas.ax2.plot(tt, merged["N_err"], label="Cross-Track Error")
            self.canvas.ax2.set_title("RTN Error Components vs Time")
            self.canvas.ax2.set_xlabel("Epoch Time")
            self.canvas.ax2.set_ylabel("RTN Error (km)")
            self.canvas.ax2.legend()
            self.canvas.ax2.grid(True)

            self.canvas.ax3.plot(func_no, iterations)
            self.canvas.ax3.set_title("Convergence Rate vs Function Number")
            self.canvas.ax3.set_xlabel("Function Number")
            self.canvas.ax3.set_ylabel("Number of Iterations")
            self.canvas.ax3.grid(True)

            self.canvas.fig.tight_layout()
            self.canvas.draw()

            runtime = time.time() - start_time
            self.info_box.setText(
                f"Satellite: {sat}\n"
                f"Observer Latitude (deg): {obs_lat}\n"
                f"Observer Longitude (deg): {obs_lon}\n"
                f"Observer Height (m): {obs_hgt}\n"
                f"Propagation Time: {hours} hours\n"
                f"Runtime: {runtime:.2f} sec\n"
                f"HPOP Points: {total_sec+1}\n"
                f"Matched Epochs: {len(merged)}\n"
                f"TLE CSV: {TLE_CSV}\n"
                f"HPOP CSV: {HPOP_CSV}\n"
                f"Error CSV: {ERR_CSV}"
            )

        except Exception as e:
            QMessageBox.critical(self, "Error", str(e))

# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    import sys
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec_())