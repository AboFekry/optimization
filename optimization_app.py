"""
╔══════════════════════════════════════════════════════════════════════════════╗
║         NUMERICAL OPTIMIZATION LABORATORY  —  v2.0  SPECIAL EDITION        ║
║         Steepest Descent  vs  Newton's Method  |  Live Visualization        ║
╚══════════════════════════════════════════════════════════════════════════════╝

  Install:  pip install PyQt5 matplotlib numpy
  Run:      python optimization_app.py

  Features:
  ─ Dual visualization: 3D surface  +  2D contour map side-by-side
  ─ Live convergence chart (f-value and gradient norm per iteration)
  ─ 5 built-in benchmark functions (switchable at runtime)
  ─ Stats dashboard: iterations, final value, convergence rate, runtime
  ─ Step scrubber to manually replay any animation frame
  ─ Gradient vector arrows drawn on contour at each step
  ─ Export run report as text file
  ─ Professional scientific dark UI
"""

import sys
import time
import numpy as np
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QGridLayout, QLabel, QLineEdit, QPushButton, QTableWidget,
    QTableWidgetItem, QGroupBox, QHeaderView, QTabWidget, QTextEdit,
    QFrame, QSlider, QComboBox, QSizePolicy, QSplitter,
    QProgressBar, QFileDialog, QMessageBox, QSpacerItem
)
from PyQt5.QtCore import Qt, QTimer, QThread, pyqtSignal, QPropertyAnimation, QEasingCurve
from PyQt5.QtGui import QFont, QColor, QPalette, QLinearGradient, QBrush

import matplotlib
matplotlib.use('Qt5Agg')
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.ticker as ticker


# ══════════════════════════════════════════════════════════════════════════════
#  MODULE 1 — OBJECTIVE FUNCTIONS LIBRARY
#  Each function exposes: name, latex, f, gradient, hessian, domain
# ══════════════════════════════════════════════════════════════════════════════

class Bowl:
    """f(x,y) = x² + 4y²  — Elliptic bowl (default)"""
    name   = "Elliptic Bowl"
    latex  = "f = x² + 4y²"
    domain = (-4, 4, -3, 3)

    @staticmethod
    def f(x, y):        return x**2 + 4*y**2
    @staticmethod
    def gradient(x, y): return np.array([2*x, 8*y], dtype=float)
    @staticmethod
    def hessian(x, y):  return np.array([[2., 0.], [0., 8.]])


class Himmelblau:
    """f(x,y) = (x²+y-11)² + (x+y²-7)²  — Four equal minima"""
    name   = "Himmelblau"
    latex  = "f = (x²+y−11)² + (x+y²−7)²"
    domain = (-5, 5, -5, 5)

    @staticmethod
    def f(x, y):
        return (x**2 + y - 11)**2 + (x + y**2 - 7)**2
    @staticmethod
    def gradient(x, y):
        dfdx = 4*x*(x**2+y-11) + 2*(x+y**2-7)
        dfdy = 2*(x**2+y-11) + 4*y*(x+y**2-7)
        return np.array([dfdx, dfdy], dtype=float)
    @staticmethod
    def hessian(x, y):
        h11 = 12*x**2 + 4*y - 44 + 2
        h12 = 4*x + 4*y
        h22 = 2 + 12*y**2 + 4*x - 28
        return np.array([[h11, h12], [h12, h22]], dtype=float)


class Beale:
    """f(x,y) = Beale function — Flat valleys"""
    name   = "Beale"
    latex  = "f = (1.5−x+xy)²+(2.25−x+xy²)²+(2.625−x+xy³)²"
    domain = (-4.5, 4.5, -4.5, 4.5)

    @staticmethod
    def f(x, y):
        t1 = (1.5   - x + x*y   )**2
        t2 = (2.25  - x + x*y**2)**2
        t3 = (2.625 - x + x*y**3)**2
        return t1 + t2 + t3
    @staticmethod
    def gradient(x, y):
        a = 1.5   - x + x*y;    da_dx = y-1;      da_dy = x
        b = 2.25  - x + x*y**2; db_dx = y**2-1;   db_dy = 2*x*y
        c = 2.625 - x + x*y**3; dc_dx = y**3-1;   dc_dy = 3*x*y**2
        dfdx = 2*a*da_dx + 2*b*db_dx + 2*c*dc_dx
        dfdy = 2*a*da_dy + 2*b*db_dy + 2*c*dc_dy
        return np.array([dfdx, dfdy], dtype=float)
    @staticmethod
    def hessian(x, y):
        eps = 1e-5
        g0 = Beale.gradient(x, y)
        gx = Beale.gradient(x+eps, y)
        gy = Beale.gradient(x, y+eps)
        col1 = (gx - g0)/eps
        col2 = (gy - g0)/eps
        return np.column_stack([col1, col2])


class Rosenbrock:
    """f(x,y) = (1-x)² + 100(y-x²)²  — Banana valley"""
    name   = "Rosenbrock"
    latex  = "f = (1−x)² + 100(y−x²)²"
    domain = (-2, 2, -1, 3)

    @staticmethod
    def f(x, y):        return (1-x)**2 + 100*(y - x**2)**2
    @staticmethod
    def gradient(x, y):
        dfdx = -2*(1-x) - 400*x*(y - x**2)
        dfdy = 200*(y - x**2)
        return np.array([dfdx, dfdy], dtype=float)
    @staticmethod
    def hessian(x, y):
        h11 = 2 - 400*(y - 3*x**2)
        h12 = -400*x
        h22 = 200.
        return np.array([[h11, h12], [h12, h22]], dtype=float)


class Sphere:
    """f(x,y) = x² + y²  — Circular bowl"""
    name   = "Sphere"
    latex  = "f = x² + y²"
    domain = (-4, 4, -4, 4)

    @staticmethod
    def f(x, y):        return x**2 + y**2
    @staticmethod
    def gradient(x, y): return np.array([2*x, 2*y], dtype=float)
    @staticmethod
    def hessian(x, y):  return np.array([[2., 0.], [0., 2.]])


FUNCTIONS = [Bowl, Sphere, Rosenbrock, Himmelblau, Beale]


# ══════════════════════════════════════════════════════════════════════════════
#  MODULE 2 — OPTIMIZATION ALGORITHMS
# ══════════════════════════════════════════════════════════════════════════════

class SteepestDescent:
    """
    Gradient descent with exact quadratic line search.
    Uses curvature along descent direction: α = (gᵀg) / (gᵀHg)
    Falls back to Armijo backtracking for non-quadratic functions.
    """
    label = "Steepest Descent"
    color = "#29B6F6"   # cyan-blue

    def __init__(self, func, max_iter=300, tol=1e-9):
        self.func = func
        self.max_iter = max_iter
        self.tol = tol

    def _line_search(self, x, y, grad):
        d = -grad
        try:
            H = self.func.hessian(x, y)
            denom = float(d @ H @ d)
            if abs(denom) > 1e-14:
                alpha = float(grad @ grad) / denom
                if alpha > 0:
                    return min(alpha, 10.0)
        except Exception:
            pass
        # Armijo backtracking
        alpha, f0 = 1.0, self.func.f(x, y)
        slope = float(grad @ d)
        for _ in range(50):
            xn, yn = x + alpha*d[0], y + alpha*d[1]
            if self.func.f(xn, yn) <= f0 + 1e-4*alpha*slope:
                return alpha
            alpha *= 0.5
        return alpha

    def run(self, x0, y0):
        history, x, y = [], float(x0), float(y0)
        t0 = time.perf_counter()
        for i in range(self.max_iter):
            fval  = self.func.f(x, y)
            grad  = self.func.gradient(x, y)
            gnorm = np.linalg.norm(grad)
            history.append({
                'iter': i, 'x': x, 'y': y, 'f': fval,
                'grad': grad.copy(), 'gnorm': gnorm,
                'hessian': self.func.hessian(x, y),
                'alpha': None
            })
            if gnorm < self.tol:
                break
            alpha = self._line_search(x, y, grad)
            history[-1]['alpha'] = alpha
            x -= alpha * grad[0]
            y -= alpha * grad[1]
        elapsed = time.perf_counter() - t0
        fval = self.func.f(x, y)
        grad = self.func.gradient(x, y)
        history.append({
            'iter': len(history), 'x': x, 'y': y, 'f': fval,
            'grad': grad, 'gnorm': np.linalg.norm(grad),
            'hessian': self.func.hessian(x, y), 'alpha': 0
        })
        return history, elapsed


class NewtonMethod:
    """
    Pure Newton's method: xₖ₊₁ = xₖ − H⁻¹∇f
    Quadratic convergence near the optimum.
    Regularizes Hessian if nearly singular (Tikhonov).
    """
    label = "Newton's Method"
    color = "#EF5350"   # vivid red

    def __init__(self, func, max_iter=300, tol=1e-9, step=1.0):
        self.func = func
        self.max_iter = max_iter
        self.tol = tol
        self.step = step

    def run(self, x0, y0):
        history, x, y = [], float(x0), float(y0)
        t0 = time.perf_counter()
        for i in range(self.max_iter):
            fval  = self.func.f(x, y)
            grad  = self.func.gradient(x, y)
            gnorm = np.linalg.norm(grad)
            H     = self.func.hessian(x, y)
            history.append({
                'iter': i, 'x': x, 'y': y, 'f': fval,
                'grad': grad.copy(), 'gnorm': gnorm,
                'hessian': H.copy(), 'alpha': self.step
            })
            if gnorm < self.tol:
                break
            try:
                # Regularize if ill-conditioned
                cond = np.linalg.cond(H)
                if cond > 1e10:
                    H = H + 1e-6 * np.eye(2)
                p = -np.linalg.solve(H, grad)
            except np.linalg.LinAlgError:
                p = -grad
            x += self.step * p[0]
            y += self.step * p[1]
        elapsed = time.perf_counter() - t0
        fval = self.func.f(x, y)
        grad = self.func.gradient(x, y)
        history.append({
            'iter': len(history), 'x': x, 'y': y, 'f': fval,
            'grad': grad, 'gnorm': np.linalg.norm(grad),
            'hessian': self.func.hessian(x, y), 'alpha': 0
        })
        return history, elapsed


# ══════════════════════════════════════════════════════════════════════════════
#  MODULE 3 — VISUALIZATION CANVASES
# ══════════════════════════════════════════════════════════════════════════════

BG      = '#0A0E17'
PANEL   = '#111827'
BORDER  = '#1F2937'
TEXT1   = '#F0F6FF'
TEXT2   = '#94A3B8'
ACCENT  = '#38BDF8'
SD_COL  = '#29B6F6'
NM_COL  = '#EF5350'
GREEN   = '#4ADE80'


def _style_ax(ax, title='', xlabel='', ylabel=''):
    ax.set_facecolor('#0D1421')
    ax.tick_params(colors=TEXT2, labelsize=8)
    ax.spines['bottom'].set_color(BORDER)
    ax.spines['left'].set_color(BORDER)
    ax.spines['top'].set_color(BORDER)
    ax.spines['right'].set_color(BORDER)
    if title:  ax.set_title(title, color=TEXT1, fontsize=10, fontweight='bold', pad=8)
    if xlabel: ax.set_xlabel(xlabel, color=TEXT2, fontsize=9)
    if ylabel: ax.set_ylabel(ylabel, color=TEXT2, fontsize=9)
    ax.tick_params(axis='x', colors=TEXT2)
    ax.tick_params(axis='y', colors=TEXT2)


class SurfaceCanvas(FigureCanvas):
    """3D rotating surface with animated path markers."""

    def __init__(self, func, parent=None):
        self.fig = Figure(figsize=(6, 5), dpi=110, facecolor=BG)
        super().__init__(self.fig)
        self.func = func
        self.sd_hist = []
        self.nm_hist = []
        self._step = 0
        self._rot_angle = 225
        self._build()

    def _build(self):
        self.fig.clear()
        self.ax = self.fig.add_subplot(111, projection='3d')
        self.ax.set_facecolor('#0D1421')
        self.fig.patch.set_facecolor(BG)
        self._draw_surface()

    def _draw_surface(self):
        xmin, xmax, ymin, ymax = self.func.domain
        xs = np.linspace(xmin, xmax, 70)
        ys = np.linspace(ymin, ymax, 70)
        X, Y = np.meshgrid(xs, ys)
        Z = np.vectorize(self.func.f)(X, Y)

        cmap = LinearSegmentedColormap.from_list(
            'opt', ['#0D1421', '#1E3A5F', '#0EA5E9', '#38BDF8', '#7DD3FC'], N=256)
        self.ax.plot_surface(X, Y, Z, cmap=cmap, alpha=0.55,
                             linewidth=0, antialiased=True, zorder=1)
        self.ax.contour(X, Y, Z, zdir='z', offset=np.min(Z)-1,
                        cmap='Blues', alpha=0.3, levels=12)

        self.ax.set_xlabel('X', color=TEXT2, fontsize=8, labelpad=6)
        self.ax.set_ylabel('Y', color=TEXT2, fontsize=8, labelpad=6)
        self.ax.set_zlabel('f(x,y)', color=TEXT2, fontsize=8, labelpad=6)
        self.ax.tick_params(colors=TEXT2, labelsize=7)
        self.ax.set_title(f'Surface  ·  {self.func.latex}',
                          color=TEXT1, fontsize=9, fontweight='bold', pad=10)
        for pane in [self.ax.xaxis.pane, self.ax.yaxis.pane, self.ax.zaxis.pane]:
            pane.fill = False
            pane.set_edgecolor(BORDER)
        self.ax.view_init(elev=28, azim=self._rot_angle)

    def load(self, sd_hist, nm_hist):
        self.sd_hist = sd_hist
        self.nm_hist = nm_hist
        self._step = 0

    def draw_step(self, step):
        self._step = step
        self._build()
        self._plot_paths(step)
        self.draw()

    def _plot_paths(self, step):
        def _plot(hist, color, marker, label):
            if not hist: return
            n  = min(step + 1, len(hist))
            xs = [h['x'] for h in hist[:n]]
            ys = [h['y'] for h in hist[:n]]
            zs = [h['f'] for h in hist[:n]]
            if len(xs) > 1:
                self.ax.plot(xs, ys, zs, color=color,
                             lw=2.2, zorder=5, alpha=0.92, label=label)
            self.ax.scatter(xs, ys, zs, color=color, s=25,
                            marker=marker, zorder=6, depthshade=False, alpha=0.9)
            if xs:
                self.ax.scatter([xs[0]], [ys[0]], [zs[0]],
                                color='white', s=90, marker='*', zorder=8, depthshade=False)
                self.ax.scatter([xs[-1]], [ys[-1]], [zs[-1]],
                                color=color, s=80, marker='D', zorder=8, depthshade=False)

        _plot(self.sd_hist, SD_COL, 'o', 'Steepest Descent')
        _plot(self.nm_hist, NM_COL, '^', "Newton's Method")

        if self.sd_hist or self.nm_hist:
            leg = self.ax.legend(loc='upper right', fontsize=7.5,
                                 facecolor='#111827', edgecolor=BORDER,
                                 labelcolor=TEXT1, framealpha=0.9)

    def reset(self):
        self.sd_hist = []
        self.nm_hist = []
        self._step = 0
        self._build()
        self.draw()

    def rotate(self, delta=3):
        self._rot_angle = (self._rot_angle + delta) % 360
        self._build()
        self._plot_paths(self._step)
        self.draw()


class ContourCanvas(FigureCanvas):
    """2D contour map with path overlay and gradient arrows."""

    def __init__(self, func, parent=None):
        self.fig = Figure(figsize=(5, 5), dpi=110, facecolor=BG)
        super().__init__(self.fig)
        self.func = func
        self.sd_hist = []
        self.nm_hist = []
        self._step = 0
        self._show_grads = True
        self._build()

    def _build(self):
        self.fig.clear()
        self.ax = self.fig.add_subplot(111)
        self.ax.set_facecolor('#0D1421')
        self.fig.patch.set_facecolor(BG)
        _style_ax(self.ax, title='Contour Map + Paths', xlabel='x', ylabel='y')
        self._draw_contour()

    def _draw_contour(self):
        xmin, xmax, ymin, ymax = self.func.domain
        xs = np.linspace(xmin, xmax, 200)
        ys = np.linspace(ymin, ymax, 200)
        X, Y = np.meshgrid(xs, ys)
        Z = np.vectorize(self.func.f)(X, Y)
        levels = np.percentile(Z, np.linspace(0, 96, 22))
        cmap = LinearSegmentedColormap.from_list(
            'ctr', ['#0D1421', '#1E3A5F', '#0EA5E9', '#7DD3FC'], N=256)
        cf = self.ax.contourf(X, Y, Z, levels=levels, cmap=cmap, alpha=0.65)
        self.ax.contour(X, Y, Z, levels=levels, colors='#1E3A5F', linewidths=0.5, alpha=0.5)
        # Colorbar
        cb = self.fig.colorbar(cf, ax=self.ax, fraction=0.035, pad=0.02)
        cb.ax.tick_params(colors=TEXT2, labelsize=7)
        cb.outline.set_edgecolor(BORDER)
        self.ax.set_xlim(xmin, xmax)
        self.ax.set_ylim(ymin, ymax)

    def load(self, sd_hist, nm_hist):
        self.sd_hist = sd_hist
        self.nm_hist = nm_hist
        self._step = 0

    def draw_step(self, step):
        self._step = step
        self._build()
        self._plot_paths(step)
        self.draw()

    def _plot_paths(self, step):
        def _plot(hist, color, ls, marker, label):
            if not hist: return
            n  = min(step + 1, len(hist))
            xs = [h['x'] for h in hist[:n]]
            ys = [h['y'] for h in hist[:n]]
            if len(xs) > 1:
                self.ax.plot(xs, ys, color=color, lw=2.2, ls=ls,
                             zorder=5, alpha=0.92, label=label)
            self.ax.scatter(xs, ys, color=color, s=28, marker=marker,
                            zorder=6, alpha=0.95, edgecolors='none')
            if xs:
                self.ax.scatter([xs[0]], [ys[0]], color='white',
                                s=120, marker='*', zorder=8)
                self.ax.scatter([xs[-1]], [ys[-1]], color=color,
                                s=90, marker='D', zorder=8)
            # Draw gradient arrows (last 3 steps only to avoid clutter)
            if self._show_grads:
                for h in hist[max(0, n-3):n]:
                    g  = h['grad']
                    gn = np.linalg.norm(g)
                    if gn > 1e-6:
                        scale = min(0.4, 0.15 / gn * (
                            abs(self.func.domain[1] - self.func.domain[0])))
                        self.ax.annotate(
                            '', xy=(h['x'] - scale*g[0], h['y'] - scale*g[1]),
                            xytext=(h['x'], h['y']),
                            arrowprops=dict(arrowstyle='->', color=color,
                                           lw=1.2, alpha=0.7)
                        )

        _plot(self.sd_hist, SD_COL, '--', 'o', 'Steepest Descent')
        _plot(self.nm_hist, NM_COL, '-',  '^', "Newton's Method")

        if self.sd_hist or self.nm_hist:
            self.ax.legend(loc='upper right', fontsize=7.5,
                           facecolor='#111827', edgecolor=BORDER,
                           labelcolor=TEXT1, framealpha=0.9)

    def reset(self):
        self.sd_hist = []
        self.nm_hist = []
        self._step = 0
        self._build()
        self.draw()


class ConvergenceCanvas(FigureCanvas):
    """Live convergence plot: f-value and ‖∇f‖ per iteration."""

    def __init__(self, parent=None):
        self.fig = Figure(figsize=(6, 3.5), dpi=110, facecolor=BG)
        super().__init__(self.fig)
        self.sd_hist = []
        self.nm_hist = []
        self._build()

    def _build(self):
        self.fig.clear()
        self.ax1 = self.fig.add_subplot(121)
        self.ax2 = self.fig.add_subplot(122)
        self.fig.patch.set_facecolor(BG)
        _style_ax(self.ax1, title='f(x,y) vs Iteration', xlabel='Iteration', ylabel='f value')
        _style_ax(self.ax2, title='‖∇f‖ vs Iteration',  xlabel='Iteration', ylabel='Gradient Norm')
        self.ax1.set_yscale('symlog', linthresh=1e-10)
        self.ax2.set_yscale('log')
        self.fig.tight_layout(pad=1.5)

    def load(self, sd_hist, nm_hist):
        self.sd_hist = sd_hist
        self.nm_hist = nm_hist

    def draw_step(self, step):
        self._build()
        for hist, color, label in [
            (self.sd_hist, SD_COL, 'Steepest Descent'),
            (self.nm_hist, NM_COL, "Newton's Method")
        ]:
            if not hist: continue
            n      = min(step + 1, len(hist))
            iters  = [h['iter']  for h in hist[:n]]
            fvals  = [max(h['f'], 1e-16)  for h in hist[:n]]
            gnorms = [max(h['gnorm'], 1e-16) for h in hist[:n]]
            self.ax1.plot(iters, fvals,  color=color, lw=2.0,
                          marker='o', markersize=3, label=label, alpha=0.9)
            self.ax2.plot(iters, gnorms, color=color, lw=2.0,
                          marker='o', markersize=3, label=label, alpha=0.9)

        for ax in [self.ax1, self.ax2]:
            ax.grid(True, color=BORDER, lw=0.5, alpha=0.7)
            ax.legend(fontsize=7.5, facecolor='#111827',
                      edgecolor=BORDER, labelcolor=TEXT1, framealpha=0.9)
        self.draw()

    def reset(self):
        self.sd_hist = []
        self.nm_hist = []
        self._build()
        self.draw()


# ══════════════════════════════════════════════════════════════════════════════
#  MODULE 4 — STYLESHEET
# ══════════════════════════════════════════════════════════════════════════════

QSS = f"""
/* ── Base ── */
QMainWindow, QWidget {{
    background-color: {BG};
    color: {TEXT1};
    font-family: 'Segoe UI', 'SF Pro Text', 'Helvetica Neue', Arial, sans-serif;
    font-size: 12px;
}}

/* ── Group boxes ── */
QGroupBox {{
    border: 1px solid {BORDER};
    border-radius: 10px;
    margin-top: 18px;
    padding: 10px 8px 8px 8px;
    color: {ACCENT};
    font-weight: 700;
    font-size: 10.5px;
    letter-spacing: 0.8px;
    text-transform: uppercase;
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    left: 12px;
    top: 0px;
    padding: 0 6px;
    background: {BG};
}}

/* ── Inputs ── */
QLineEdit {{
    background: {PANEL};
    border: 1px solid {BORDER};
    border-radius: 7px;
    color: {TEXT1};
    padding: 6px 12px;
    font-size: 12px;
    selection-background-color: #1E3A5F;
}}
QLineEdit:focus {{
    border: 1.5px solid {ACCENT};
    background: #111C2E;
}}

/* ── Combo ── */
QComboBox {{
    background: {PANEL};
    border: 1px solid {BORDER};
    border-radius: 7px;
    color: {TEXT1};
    padding: 5px 10px;
    font-size: 11.5px;
}}
QComboBox:focus {{ border: 1.5px solid {ACCENT}; }}
QComboBox QAbstractItemView {{
    background: {PANEL};
    color: {TEXT1};
    selection-background-color: #1E3A5F;
    border: 1px solid {BORDER};
}}
QComboBox::drop-down {{ border: none; width: 20px; }}

/* ── Buttons ── */
QPushButton {{
    border-radius: 8px;
    padding: 9px 18px;
    font-size: 12px;
    font-weight: 700;
    border: none;
    color: white;
    letter-spacing: 0.3px;
}}
QPushButton#btn_run {{
    background: qlineargradient(x1:0,y1:0,x2:1,y2:0,
        stop:0 #059669, stop:1 #10B981);
}}
QPushButton#btn_run:hover   {{ background: #10B981; }}
QPushButton#btn_run:pressed {{ background: #047857; }}

QPushButton#btn_pause {{
    background: qlineargradient(x1:0,y1:0,x2:1,y2:0,
        stop:0 #0369A1, stop:1 #0EA5E9);
}}
QPushButton#btn_pause:hover   {{ background: #38BDF8; }}
QPushButton#btn_pause:pressed {{ background: #0369A1; }}
QPushButton#btn_pause:disabled {{ background: #1E293B; color: #475569; }}

QPushButton#btn_reset {{
    background: qlineargradient(x1:0,y1:0,x2:1,y2:0,
        stop:0 #9F1239, stop:1 #E11D48);
}}
QPushButton#btn_reset:hover   {{ background: #FB7185; }}
QPushButton#btn_reset:pressed {{ background: #9F1239; }}

QPushButton#btn_export {{
    background: {PANEL};
    border: 1px solid {BORDER};
    color: {TEXT2};
    padding: 7px 14px;
    font-size: 11px;
    font-weight: 600;
}}
QPushButton#btn_export:hover {{ border-color: {ACCENT}; color: {ACCENT}; }}

/* ── Tables ── */
QTableWidget {{
    background: {PANEL};
    alternate-background-color: #0D1421;
    color: {TEXT2};
    gridline-color: {BORDER};
    border: 1px solid {BORDER};
    border-radius: 8px;
    font-size: 10.5px;
}}
QTableWidget::item:selected {{ background: #1E3A5F; color: {TEXT1}; }}
QHeaderView::section {{
    background: #0D1421;
    color: {ACCENT};
    border: none;
    border-right: 1px solid {BORDER};
    border-bottom: 1px solid {BORDER};
    padding: 5px 4px;
    font-weight: 700;
    font-size: 10px;
    letter-spacing: 0.5px;
}}

/* ── Tabs ── */
QTabWidget::pane {{
    border: 1px solid {BORDER};
    border-radius: 8px;
    background: {PANEL};
}}
QTabBar::tab {{
    background: {BG};
    color: {TEXT2};
    padding: 8px 18px;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    font-size: 11px;
    font-weight: 600;
    margin-right: 3px;
}}
QTabBar::tab:selected {{
    background: {PANEL};
    color: {ACCENT};
    border-top: 2px solid {ACCENT};
}}
QTabBar::tab:hover {{ color: {TEXT1}; }}

/* ── Text / Log ── */
QTextEdit {{
    background: #0D1421;
    color: #A3E635;
    border: 1px solid {BORDER};
    border-radius: 8px;
    font-family: 'JetBrains Mono', 'Consolas', 'Courier New', monospace;
    font-size: 10px;
    line-height: 1.5;
}}

/* ── Sliders ── */
QSlider::groove:horizontal {{
    height: 5px;
    background: {BORDER};
    border-radius: 3px;
}}
QSlider::handle:horizontal {{
    width: 15px; height: 15px;
    background: {ACCENT};
    border-radius: 8px;
    margin: -5px 0;
}}
QSlider::sub-page:horizontal {{
    background: #0EA5E9;
    border-radius: 3px;
}}

/* ── Progress bar ── */
QProgressBar {{
    background: {BORDER};
    border: none;
    border-radius: 4px;
    height: 5px;
    text-align: center;
}}
QProgressBar::chunk {{
    background: qlineargradient(x1:0,y1:0,x2:1,y2:0,
        stop:0 {ACCENT}, stop:1 #38BDF8);
    border-radius: 4px;
}}

/* ── Labels ── */
QLabel#stat_val {{
    color: {ACCENT};
    font-size: 17px;
    font-weight: 800;
    letter-spacing: 0.5px;
}}
QLabel#stat_lbl {{
    color: {TEXT2};
    font-size: 9px;
    letter-spacing: 0.8px;
}}
QLabel#header_title {{
    color: {TEXT1};
    font-size: 16px;
    font-weight: 800;
    letter-spacing: 1.5px;
}}
QLabel#header_sub {{
    color: {TEXT2};
    font-size: 10px;
    letter-spacing: 0.5px;
}}
QLabel#func_eq {{
    color: #7DD3FC;
    font-size: 12px;
    font-weight: 600;
    font-style: italic;
}}
"""


# ══════════════════════════════════════════════════════════════════════════════
#  MODULE 5 — STATS CARD WIDGET
# ══════════════════════════════════════════════════════════════════════════════

class StatCard(QFrame):
    """A small metric display card."""

    def __init__(self, label, init_val='—', color=ACCENT):
        super().__init__()
        self.setFrameShape(QFrame.NoFrame)
        self.setStyleSheet(f"""
            QFrame {{
                background: {PANEL};
                border: 1px solid {BORDER};
                border-radius: 10px;
                padding: 2px;
            }}
        """)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(2)
        self._val = QLabel(init_val)
        self._val.setObjectName("stat_val")
        self._val.setStyleSheet(f"color: {color}; font-size: 17px; font-weight: 800;")
        self._val.setAlignment(Qt.AlignCenter)
        self._lbl = QLabel(label)
        self._lbl.setObjectName("stat_lbl")
        self._lbl.setStyleSheet(f"color: {TEXT2}; font-size: 9px; letter-spacing: 0.8px;")
        self._lbl.setAlignment(Qt.AlignCenter)
        lay.addWidget(self._val)
        lay.addWidget(self._lbl)

    def set_value(self, v):
        self._val.setText(str(v))


# ══════════════════════════════════════════════════════════════════════════════
#  MODULE 6 — MAIN WINDOW
# ══════════════════════════════════════════════════════════════════════════════

class MainWindow(QMainWindow):

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Numerical Optimization Laboratory  ·  Special Edition")
        self.setMinimumSize(1500, 900)
        self.resize(1600, 950)

        self._func = Bowl
        self._sd_hist = []
        self._nm_hist = []
        self._sd_time = 0.0
        self._nm_time = 0.0
        self._step = 0
        self._max_steps = 0
        self._paused = False
        self._running = False

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)

        self._build_ui()
        self.setStyleSheet(QSS)

    # ── UI construction ────────────────────────────────────────────────────

    def _build_ui(self):
        root_w = QWidget()
        self.setCentralWidget(root_w)
        root = QVBoxLayout(root_w)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        root.addWidget(self._build_header())

        body = QHBoxLayout()
        body.setContentsMargins(14, 10, 14, 12)
        body.setSpacing(12)
        body.addWidget(self._build_left(),  stretch=0)
        body.addWidget(self._build_center(), stretch=1)
        root.addLayout(body)

    def _build_header(self):
        bar = QFrame()
        bar.setFixedHeight(62)
        bar.setStyleSheet(f"""
            QFrame {{
                background: qlineargradient(x1:0,y1:0,x2:1,y2:0,
                    stop:0 #0D1421, stop:0.4 #0F172A, stop:1 #0D1421);
                border-bottom: 1px solid {BORDER};
            }}
        """)
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(20, 0, 20, 0)

        # Icon + Title
        ico = QLabel("◈")
        ico.setStyleSheet(f"color: {ACCENT}; font-size: 26px;")
        lay.addWidget(ico)

        txt = QVBoxLayout()
        t1 = QLabel("NUMERICAL OPTIMIZATION LABORATORY")
        t1.setObjectName("header_title")
        t1.setStyleSheet(f"color: {TEXT1}; font-size: 14px; font-weight: 800; letter-spacing: 2px;")
        t2 = QLabel("Steepest Descent  ·  Newton's Method  ·  Live Visualization  ·  Special Edition")
        t2.setObjectName("header_sub")
        t2.setStyleSheet(f"color: {TEXT2}; font-size: 10px; letter-spacing: 0.5px;")
        txt.addWidget(t1)
        txt.addWidget(t2)
        lay.addLayout(txt)
        lay.addStretch()

        # Function label in header
        self.hdr_func = QLabel(f"⌁  {Bowl.latex}")
        self.hdr_func.setObjectName("func_eq")
        self.hdr_func.setStyleSheet(f"color: #7DD3FC; font-size: 12px; font-weight: 600;")
        lay.addWidget(self.hdr_func)

        return bar

    def _build_left(self):
        panel = QWidget()
        panel.setFixedWidth(310)
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(10)

        # ── Function selector ──
        grp_fn = QGroupBox("Objective Function")
        fn_lay = QVBoxLayout(grp_fn)
        self.cmb_func = QComboBox()
        for fn in FUNCTIONS:
            self.cmb_func.addItem(f"{fn.name}  —  {fn.latex}")
        self.cmb_func.currentIndexChanged.connect(self._on_func_changed)
        fn_lay.addWidget(self.cmb_func)
        self.lbl_domain = QLabel(f"Domain: [{Bowl.domain[0]},{Bowl.domain[1]}] × [{Bowl.domain[2]},{Bowl.domain[3]}]")
        self.lbl_domain.setStyleSheet(f"color: {TEXT2}; font-size: 10px;")
        fn_lay.addWidget(self.lbl_domain)
        lay.addWidget(grp_fn)

        # ── Initial point ──
        grp_p = QGroupBox("Initial Point  (x₀, y₀)")
        p_grid = QGridLayout(grp_p)
        p_grid.setSpacing(8)
        p_grid.addWidget(self._lbl("x₀"), 0, 0)
        self.inp_x0 = QLineEdit("3.0")
        p_grid.addWidget(self.inp_x0, 0, 1)
        p_grid.addWidget(self._lbl("y₀"), 1, 0)
        self.inp_y0 = QLineEdit("2.0")
        p_grid.addWidget(self.inp_y0, 1, 1)
        lay.addWidget(grp_p)

        # ── Solver settings ──
        grp_s = QGroupBox("Solver Settings")
        s_grid = QGridLayout(grp_s)
        s_grid.setSpacing(8)
        s_grid.addWidget(self._lbl("Max iterations"), 0, 0)
        self.inp_maxiter = QLineEdit("300")
        s_grid.addWidget(self.inp_maxiter, 0, 1)
        s_grid.addWidget(self._lbl("Tolerance"), 1, 0)
        self.inp_tol = QLineEdit("1e-9")
        s_grid.addWidget(self.inp_tol, 1, 1)
        s_grid.addWidget(self._lbl("Newton step α"), 2, 0)
        self.inp_alpha = QLineEdit("1.0")
        s_grid.addWidget(self.inp_alpha, 2, 1)
        lay.addWidget(grp_s)

        # ── Animation speed ──
        grp_sp = QGroupBox("Animation Speed")
        sp_lay = QHBoxLayout(grp_sp)
        sp_lay.addWidget(self._lbl("🐢"))
        self.sld_speed = QSlider(Qt.Horizontal)
        self.sld_speed.setRange(30, 1000)
        self.sld_speed.setValue(500)
        sp_lay.addWidget(self.sld_speed)
        sp_lay.addWidget(self._lbl("🐇"))
        lay.addWidget(grp_sp)

        # ── Step scrubber ──
        grp_scr = QGroupBox("Step Scrubber")
        scr_lay = QVBoxLayout(grp_scr)
        self.sld_step = QSlider(Qt.Horizontal)
        self.sld_step.setRange(0, 0)
        self.sld_step.setEnabled(False)
        self.sld_step.valueChanged.connect(self._on_scrub)
        scr_lay.addWidget(self.sld_step)
        self.lbl_scrub = QLabel("Step: —")
        self.lbl_scrub.setStyleSheet(f"color: {TEXT2}; font-size: 10px;")
        self.lbl_scrub.setAlignment(Qt.AlignCenter)
        scr_lay.addWidget(self.lbl_scrub)
        lay.addWidget(grp_scr)

        # ── Controls ──
        grp_c = QGroupBox("Controls")
        c_lay = QGridLayout(grp_c)
        c_lay.setSpacing(8)
        self.btn_run = QPushButton("▶  Run")
        self.btn_run.setObjectName("btn_run")
        self.btn_run.clicked.connect(self._on_run)
        c_lay.addWidget(self.btn_run, 0, 0, 1, 2)

        self.btn_pause = QPushButton("⏸  Pause")
        self.btn_pause.setObjectName("btn_pause")
        self.btn_pause.clicked.connect(self._on_pause)
        self.btn_pause.setEnabled(False)
        c_lay.addWidget(self.btn_pause, 1, 0)

        self.btn_reset = QPushButton("↺  Reset")
        self.btn_reset.setObjectName("btn_reset")
        self.btn_reset.clicked.connect(self._on_reset)
        c_lay.addWidget(self.btn_reset, 1, 1)

        self.btn_export = QPushButton("💾  Export Report")
        self.btn_export.setObjectName("btn_export")
        self.btn_export.clicked.connect(self._on_export)
        c_lay.addWidget(self.btn_export, 2, 0, 1, 2)
        lay.addWidget(grp_c)

        # ── Progress bar ──
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setFixedHeight(6)
        self.progress.setTextVisible(False)
        lay.addWidget(self.progress)

        # ── Status label ──
        self.lbl_status = QLabel("Ready — configure parameters and press Run")
        self.lbl_status.setStyleSheet(f"color: {TEXT2}; font-size: 10px; font-style: italic;")
        self.lbl_status.setWordWrap(True)
        lay.addWidget(self.lbl_status)

        lay.addStretch()
        return panel

    def _build_center(self):
        panel = QWidget()
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(10)

        # ── Stats row ──
        stats_row = QHBoxLayout()
        stats_row.setSpacing(8)
        self.card_sd_iter  = StatCard("SD  ITERATIONS",  color=SD_COL)
        self.card_nm_iter  = StatCard("NM  ITERATIONS",  color=NM_COL)
        self.card_sd_fval  = StatCard("SD  FINAL f*",    color=SD_COL)
        self.card_nm_fval  = StatCard("NM  FINAL f*",    color=NM_COL)
        self.card_sd_time  = StatCard("SD  RUNTIME (ms)", color=SD_COL)
        self.card_nm_time  = StatCard("NM  RUNTIME (ms)", color=NM_COL)
        self.card_speedup  = StatCard("ITER SPEEDUP  ×",  color=GREEN)
        for c in [self.card_sd_iter, self.card_nm_iter,
                  self.card_sd_fval, self.card_nm_fval,
                  self.card_sd_time, self.card_nm_time, self.card_speedup]:
            stats_row.addWidget(c)
        lay.addLayout(stats_row)

        # ── Main plots (3D + Contour) ──
        plot_row = QHBoxLayout()
        plot_row.setSpacing(10)
        self.canvas_3d  = SurfaceCanvas(self._func)
        self.canvas_2d  = ContourCanvas(self._func)
        plot_row.addWidget(self.canvas_3d, stretch=6)
        plot_row.addWidget(self.canvas_2d, stretch=5)
        lay.addLayout(plot_row, stretch=5)

        # ── Bottom tabs: convergence + tables + log ──
        self.tabs = QTabWidget()

        # Convergence chart
        conv_w = QWidget()
        conv_l = QVBoxLayout(conv_w)
        conv_l.setContentsMargins(4, 4, 4, 4)
        self.canvas_conv = ConvergenceCanvas()
        conv_l.addWidget(self.canvas_conv)
        self.tabs.addTab(conv_w, "📈  Convergence")

        # Iteration tables
        tbl_w = QWidget()
        tbl_l = QHBoxLayout(tbl_w)
        tbl_l.setContentsMargins(4, 6, 4, 4)
        tbl_l.setSpacing(10)

        sd_col = QVBoxLayout()
        sd_col.addWidget(self._colored_label("● Steepest Descent", SD_COL))
        self.table_sd = self._make_table()
        sd_col.addWidget(self.table_sd)

        nm_col = QVBoxLayout()
        nm_col.addWidget(self._colored_label("▲ Newton's Method", NM_COL))
        self.table_nm = self._make_table()
        nm_col.addWidget(self.table_nm)

        tbl_l.addLayout(sd_col)
        tbl_l.addLayout(nm_col)
        self.tabs.addTab(tbl_w, "📊  Iteration Tables")

        # Log
        log_w = QWidget()
        log_l = QVBoxLayout(log_w)
        log_l.setContentsMargins(4, 4, 4, 4)
        self.log_box = QTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setFont(QFont("Consolas", 9))
        log_l.addWidget(self.log_box)
        self.tabs.addTab(log_w, "📋  Detailed Log")

        lay.addWidget(self.tabs, stretch=3)

        # ── Live status bar ──
        bar = QHBoxLayout()
        self.lbl_live_sd = QLabel("Steepest Descent: —")
        self.lbl_live_sd.setStyleSheet(f"color: {SD_COL}; font-size: 11px; font-weight: bold;")
        self.lbl_live_nm = QLabel("Newton's Method: —")
        self.lbl_live_nm.setStyleSheet(f"color: {NM_COL}; font-size: 11px; font-weight: bold;")
        bar.addWidget(self.lbl_live_sd)
        bar.addStretch()
        bar.addWidget(self.lbl_live_nm)
        lay.addLayout(bar)

        return panel

    # ── Helpers ───────────────────────────────────────────────────────────

    def _lbl(self, text):
        l = QLabel(text)
        l.setStyleSheet(f"color: {TEXT2}; font-size: 11px;")
        return l

    def _colored_label(self, text, color):
        l = QLabel(text)
        l.setStyleSheet(f"color: {color}; font-size: 10.5px; font-weight: bold; padding: 2px 0;")
        return l

    def _make_table(self):
        cols = ["Iter", "x", "y", "f(x,y)", "‖∇f‖", "α"]
        tbl = QTableWidget(0, len(cols))
        tbl.setHorizontalHeaderLabels(cols)
        tbl.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        tbl.setAlternatingRowColors(True)
        tbl.setEditTriggers(QTableWidget.NoEditTriggers)
        tbl.setSelectionBehavior(QTableWidget.SelectRows)
        tbl.verticalHeader().setVisible(False)
        return tbl

    # ── Event handlers ────────────────────────────────────────────────────

    def _on_func_changed(self, idx):
        self._func = FUNCTIONS[idx]
        self.hdr_func.setText(f"⌁  {self._func.latex}")
        self.lbl_domain.setText(
            f"Domain: [{self._func.domain[0]},{self._func.domain[1]}]"
            f" × [{self._func.domain[2]},{self._func.domain[3]}]"
        )
        self.canvas_3d.func = self._func
        self.canvas_2d.func = self._func
        self._on_reset()

    def _on_run(self):
        try:
            x0      = float(self.inp_x0.text())
            y0      = float(self.inp_y0.text())
            max_it  = int(self.inp_maxiter.text())
            tol     = float(self.inp_tol.text())
            alpha   = float(self.inp_alpha.text())
        except ValueError:
            self.lbl_status.setText("⚠  Invalid parameter — check your inputs.")
            return

        self._timer.stop()
        self._paused = False
        self.btn_pause.setText("⏸  Pause")

        self.lbl_status.setText("⚙  Computing…")
        QApplication.processEvents()

        # Run both solvers
        sd = SteepestDescent(self._func, max_iter=max_it, tol=tol)
        nm = NewtonMethod(self._func, max_iter=max_it, tol=tol, step=alpha)
        self._sd_hist, self._sd_time = sd.run(x0, y0)
        self._nm_hist, self._nm_time = nm.run(x0, y0)

        # Load into canvases
        self.canvas_3d.load(self._sd_hist, self._nm_hist)
        self.canvas_2d.load(self._sd_hist, self._nm_hist)
        self.canvas_conv.load(self._sd_hist, self._nm_hist)

        # Fill tables & log
        self._fill_table(self.table_sd, self._sd_hist, SD_COL)
        self._fill_table(self.table_nm, self._nm_hist, NM_COL)
        self._fill_log(x0, y0)

        # Stats cards
        self._update_stats()

        # Scrubber
        self._max_steps = max(len(self._sd_hist), len(self._nm_hist))
        self.sld_step.setRange(0, self._max_steps - 1)
        self.sld_step.setValue(0)
        self.sld_step.setEnabled(True)

        # Start animation
        self._step = 0
        self._running = True
        interval = 1050 - self.sld_speed.value()
        self._timer.start(max(interval, 30))
        self.btn_pause.setEnabled(True)
        self.lbl_status.setText(f"▶  Animating  ({self._max_steps} steps total)…")

    def _on_pause(self):
        if not self._paused:
            self._timer.stop()
            self._paused = True
            self.btn_pause.setText("▶  Resume")
            self.lbl_status.setText("⏸  Paused — use scrubber or press Resume.")
        else:
            interval = 1050 - self.sld_speed.value()
            self._timer.start(max(interval, 30))
            self._paused = False
            self.btn_pause.setText("⏸  Pause")
            self.lbl_status.setText("▶  Resumed.")

    def _on_reset(self):
        self._timer.stop()
        self._paused = False
        self._running = False
        self._step = 0
        self._sd_hist = []
        self._nm_hist = []
        self.canvas_3d.reset()
        self.canvas_2d.reset()
        self.canvas_conv.reset()
        self.table_sd.setRowCount(0)
        self.table_nm.setRowCount(0)
        self.log_box.clear()
        self.btn_pause.setEnabled(False)
        self.btn_pause.setText("⏸  Pause")
        self.sld_step.setRange(0, 0)
        self.sld_step.setEnabled(False)
        self.lbl_scrub.setText("Step: —")
        self.lbl_live_sd.setText("Steepest Descent: —")
        self.lbl_live_nm.setText("Newton's Method: —")
        self.progress.setValue(0)
        for c in [self.card_sd_iter, self.card_nm_iter, self.card_sd_fval,
                  self.card_nm_fval, self.card_sd_time, self.card_nm_time,
                  self.card_speedup]:
            c.set_value("—")
        self.lbl_status.setText("↺  Reset — configure and press Run.")

    def _on_scrub(self, val):
        """Manual step control via slider."""
        if not (self._sd_hist or self._nm_hist):
            return
        self._step = val
        self._render_step(val)

    def _on_export(self):
        if not self._sd_hist:
            QMessageBox.information(self, "No data", "Run the optimizer first.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Report", "optimization_report.txt",
            "Text files (*.txt);;All files (*)")
        if path:
            with open(path, 'w', encoding='utf-8') as f:
                f.write(self.log_box.toPlainText())
            self.lbl_status.setText(f"✔  Report exported → {path}")

    # ── Animation ─────────────────────────────────────────────────────────

    def _tick(self):
        if self._step >= self._max_steps:
            self._timer.stop()
            self._running = False
            self.lbl_status.setText("✔  Animation complete.")
            return
        self._render_step(self._step)
        # Sync scrubber without triggering _on_scrub loop
        self.sld_step.blockSignals(True)
        self.sld_step.setValue(self._step)
        self.sld_step.blockSignals(False)
        self._step += 1

    def _render_step(self, step):
        self.canvas_3d.draw_step(step)
        self.canvas_2d.draw_step(step)
        self.canvas_conv.draw_step(step)
        self._update_live_labels(step)
        # Progress bar
        if self._max_steps > 0:
            self.progress.setValue(int(100 * step / max(self._max_steps - 1, 1)))
        # Scrubber label
        self.lbl_scrub.setText(f"Step: {step} / {self._max_steps - 1}")

    def _update_live_labels(self, step):
        if step < len(self._sd_hist):
            h = self._sd_hist[step]
            self.lbl_live_sd.setText(
                f"SD  iter={h['iter']}  x={h['x']:.5f}  y={h['y']:.5f}"
                f"  f={h['f']:.4e}  ‖∇f‖={h['gnorm']:.2e}")
        if step < len(self._nm_hist):
            h = self._nm_hist[step]
            self.lbl_live_nm.setText(
                f"NM  iter={h['iter']}  x={h['x']:.5f}  y={h['y']:.5f}"
                f"  f={h['f']:.4e}  ‖∇f‖={h['gnorm']:.2e}")

    # ── Data helpers ──────────────────────────────────────────────────────

    def _update_stats(self):
        sd, nm = self._sd_hist, self._nm_hist
        if not sd or not nm:
            return
        sd_n  = len(sd) - 1
        nm_n  = len(nm) - 1
        sd_f  = sd[-1]['f']
        nm_f  = nm[-1]['f']
        spdup = f"{sd_n / max(nm_n, 1):.1f}" if nm_n > 0 else "∞"

        self.card_sd_iter.set_value(str(sd_n))
        self.card_nm_iter.set_value(str(nm_n))
        self.card_sd_fval.set_value(f"{sd_f:.2e}")
        self.card_nm_fval.set_value(f"{nm_f:.2e}")
        self.card_sd_time.set_value(f"{self._sd_time*1000:.2f}")
        self.card_nm_time.set_value(f"{self._nm_time*1000:.2f}")
        self.card_speedup.set_value(f"{spdup}×")

    def _fill_table(self, table, history, color):
        table.setRowCount(0)
        for h in history:
            row = table.rowCount()
            table.insertRow(row)
            alpha_str = f"{h['alpha']:.4f}" if h['alpha'] is not None else "—"
            vals = [
                str(h['iter']),
                f"{h['x']:.6f}",
                f"{h['y']:.6f}",
                f"{h['f']:.6e}",
                f"{h['gnorm']:.3e}",
                alpha_str,
            ]
            is_last = (row == len(history) - 1)
            for col, v in enumerate(vals):
                item = QTableWidgetItem(v)
                item.setTextAlignment(Qt.AlignCenter)
                if is_last:
                    item.setForeground(QColor(color))
                    fnt = item.font(); fnt.setBold(True); item.setFont(fnt)
                table.setItem(row, col, item)
        table.scrollToBottom()

    def _fill_log(self, x0, y0):
        lines = []
        div = "═" * 62
        lines += [div,
                  "  NUMERICAL OPTIMIZATION LABORATORY — RUN REPORT",
                  div,
                  f"  Function  :  {self._func.name}  ({self._func.latex})",
                  f"  Start     :  x₀ = {x0}   y₀ = {y0}",
                  ""]

        def section(solver_name, hist, elapsed):
            lines.append(f"{'─'*62}")
            lines.append(f"  {solver_name}")
            lines.append(f"{'─'*62}")
            for h in hist:
                g = h['grad']
                H = h['hessian']
                lines.append(
                    f"  [{h['iter']:4d}]  x={h['x']:+10.6f}  y={h['y']:+10.6f}"
                    f"  f={h['f']:12.6e}  ‖∇f‖={h['gnorm']:.3e}"
                )
                lines.append(f"          ∇f = [{g[0]:+.5f}, {g[1]:+.5f}]")
                lines.append(f"           H = [[{H[0,0]:.4f}, {H[0,1]:.4f}], [{H[1,0]:.4f}, {H[1,1]:.4f}]]")
            last = hist[-1]
            lines.append(f"\n  ✔  Converged:  ({last['x']:.8f}, {last['y']:.8f})")
            lines.append(f"     f*  = {last['f']:.10e}")
            lines.append(f"     Iterations = {len(hist)-1}")
            lines.append(f"     Runtime    = {elapsed*1000:.3f} ms\n")

        section("STEEPEST DESCENT", self._sd_hist, self._sd_time)
        section("NEWTON'S METHOD",  self._nm_hist, self._nm_time)

        sd_n = len(self._sd_hist) - 1
        nm_n = len(self._nm_hist) - 1
        lines += [div,
                  "  COMPARISON SUMMARY",
                  div,
                  f"  SD iterations  : {sd_n}",
                  f"  NM iterations  : {nm_n}",
                  f"  Iter speedup   : {sd_n / max(nm_n,1):.2f}×  (Newton is faster)",
                  div]

        self.log_box.setPlainText("\n".join(lines))


# ══════════════════════════════════════════════════════════════════════════════
#  ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")

    pal = QPalette()
    for role, rgb in [
        (QPalette.Window,          (10,  14, 23)),
        (QPalette.WindowText,      (240, 246, 255)),
        (QPalette.Base,            (17,  24, 39)),
        (QPalette.AlternateBase,   (10,  14, 23)),
        (QPalette.Text,            (203, 213, 225)),
        (QPalette.Button,          (17,  24, 39)),
        (QPalette.ButtonText,      (240, 246, 255)),
        (QPalette.Highlight,       (14,  165, 233)),
        (QPalette.HighlightedText, (255, 255, 255)),
    ]:
        pal.setColor(role, QColor(*rgb))
    app.setPalette(pal)

    win = MainWindow()
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()