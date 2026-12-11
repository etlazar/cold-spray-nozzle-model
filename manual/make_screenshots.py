"""Take screenshots of the desktop app for the user manual.

Opens MainWindow off screen, runs a solve with the default inputs, waits for
it to finish and saves window grabs to manual/latex/figures/:
    app_main.png      (first plot tab, as the app opens)
    app_velocity.png  (after switching to the Velocity tab)

Usage:
    python manual/make_screenshots.py
"""
import os
import sys
import time
from pathlib import Path

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
# The offscreen platform has no font database of its own; without this every
# widget label renders as empty boxes
if sys.platform == 'win32':
    os.environ.setdefault('QT_QPA_FONTDIR',
                          os.path.join(os.environ.get('WINDIR', r'C:\Windows'), 'Fonts'))

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import app  # noqa: E402
from PySide6.QtGui import QFont, QFontDatabase  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

OUT = Path(__file__).resolve().parent / 'latex' / 'figures'


def _log_box(kind):
    # A modal message box would block forever off screen; print it instead
    def show(parent, title, text, *args, **kwargs):
        print(f'[{kind}] {title}: {text}')
    return show


def set_ui_font(qapp):
    """Use the normal Windows UI font; the offscreen default family is unreliable."""
    fontdir = os.environ.get('QT_QPA_FONTDIR')
    if not fontdir:
        return
    for fname in ('segoeui.ttf', 'arial.ttf'):
        path = os.path.join(fontdir, fname)
        if os.path.exists(path):
            fid = QFontDatabase.addApplicationFont(path)
            families = QFontDatabase.applicationFontFamilies(fid)
            if families:
                qapp.setFont(QFont(families[0], 9))
                return


def settle(qapp, seconds=0.5):
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        qapp.processEvents()
        time.sleep(0.02)


def grab(win, qapp, name):
    for tab in win.plot_tabs.values():
        tab.canvas.draw()
    settle(qapp)
    pix = win.grab()
    path = OUT / name
    if not pix.save(str(path)):
        raise RuntimeError(f'could not save {path}')
    print(f'saved {name} ({pix.width()}x{pix.height()})')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    app.QMessageBox.warning = _log_box('warning')
    app.QMessageBox.critical = _log_box('error')

    qapp = QApplication(sys.argv)
    set_ui_font(qapp)
    win = app.MainWindow()
    win.show()
    settle(qapp)

    print('Running solve with defaults...')
    t0 = time.perf_counter()
    win.run()
    while win.last is None or (win.thread is not None and win.thread.isRunning()):
        qapp.processEvents()
        time.sleep(0.05)
        if not win.run_btn.isEnabled():
            continue
        if win.last is None:      # run button re-enabled without results: failed
            raise RuntimeError(f'solve failed: {win.status.text()}')
    print(f'Solve finished in {time.perf_counter() - t0:.0f} s')
    settle(qapp, 1.0)

    win.tabs.setCurrentWidget(win.plot_tabs['Nozzle'])
    grab(win, qapp, 'app_main.png')

    win.tabs.setCurrentWidget(win.plot_tabs['Velocity'])
    grab(win, qapp, 'app_velocity.png')

    win.close()


if __name__ == '__main__':
    main()
